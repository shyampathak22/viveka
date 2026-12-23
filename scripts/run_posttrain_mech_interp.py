"""Paired mechanistic probes at the locked Phase 3 frozen-control operating point.

PYTHONPATH=src:. python scripts/run_posttrain_mech_interp.py --device cuda:0

`viveka` and `viveka_fixed` both denote the frozen self-Fisher control;
`viveka_mu0` disables its gate. No LR or checkpoint is selected on test data.
"""

import argparse
import copy
import json
import math
import os
import sys
import time
from contextlib import ExitStack
from pathlib import Path

os.environ.setdefault("MALLOC_ARENA_MAX", "2")

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoModelForCausalLM, AutoTokenizer

from viveka import mech_interp as mi
from viveka.metrics import summarize_seeds
from viveka.sweeps import build_optimizer
from viveka.trainer import _result, _shuffled_batches, evaluate_generation_task, train_sft_stage
from viveka.viveka import _ieee

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import run_mu0_ablation as phase3


ARCH_REPOS = phase3.controls.ARCH_REPOS
_trim_ram = phase3.controls._trim_ram
METHODS = ("adamw", "soap", "viveka", "muon", "viveka_fixed", "viveka_mu0")
QUARTILES = ("Q1", "Q2", "Q3", "Q4")
LR_CONFIG = "results/phase2b_posttrain_sweeps/{arch}/lr_config_{arch}.json"
MAX_SEQ_LEN = 384


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arch", choices=ARCH_REPOS, default="smollm2-360m")
    p.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS[:3]))
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out-dir", type=Path, default=Path("results/mech_interp"))
    p.add_argument("--top-k", type=int, default=16)
    p.add_argument("--eval-batches", type=int, default=16,
                   help="Microbatches per probe set; task examples split evenly between the two tests")
    p.add_argument("--steps", type=int, default=150)
    args = p.parse_args(argv)
    if min(args.top_k, args.eval_batches, args.steps) < 1 or min(args.seeds) < 0:
        p.error("positive top-k, eval-batches and steps, and nonnegative seeds required")
    if len(set(args.methods)) != len(args.methods) or len(set(args.seeds)) != len(args.seeds):
        p.error("duplicate methods or seeds would break pairing")
    return args


def _examples(tokenizer, bs, eval_batches):
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    train, tasks, tests, _, anchors = phase3._examples(tokenizer, MAX_SEQ_LEN, bs, pad)
    # Slice before unpadding: even one microbatch must contain both tasks.
    n = eval_batches * bs // 2
    task = [{k: v[:n - j * bs] for k, v in batch.items()}
            for batches in tests.values() for j, batch in enumerate(batches) if j * bs < n]
    return train, tasks, pad, mi._rows(anchors[:eval_batches]), mi._rows(task)


def _prompts(rows, *, task=False):
    """Batch identical lengths across microbatches; never feed gold answers to feature probes."""
    by_length = {}
    for x, y in rows:
        for ids, labels in zip(x, y, strict=True):
            prompt = ids[labels == -100] if task else ids
            by_length.setdefault(len(prompt), []).append(prompt)
    return [torch.stack(group) for group in by_length.values()]


def _components(model):
    for i, block in enumerate(mi._backbone(model).layers):
        yield i, "attn", mi._attn(block)
        yield i, "mlp", block.mlp


@torch.no_grad()
def _base_bases(model, prompts, top_k):
    """One frozen forward for all seeds. Cache only each projection's top right singular vectors."""
    ids = pad_sequence([row for batch in prompts for row in batch], batch_first=True)
    live = torch.cat([torch.full((len(batch),), batch.size(1)) for batch in prompts])
    valid = (torch.arange(ids.size(1)) < live[:, None]).to(mi._device(model))
    bases = {}
    previous = basis = None

    def capture(key, x):
        nonlocal previous, basis
        if x is not previous:  # q/k/v and gate/up can share the very same input.
            previous = x
            a = x[valid].double()
            # Diagonalize the smaller uncentered Gram. For a wide matrix
            # convert its left singular vectors to right ones via X' U / s.
            eig, vec = torch.linalg.eigh(mi._gram(a))
            eig = eig[-top_k:]
            keep = eig > max(a.shape) * torch.finfo(a.dtype).eps * eig[-1]
            basis = vec[:, -top_k:][:, keep]
            if len(a) <= a.size(1):
                basis = (a.T @ basis) / eig[keep].sqrt()
            basis = basis.contiguous().cpu()
        bases[key] = basis

    with ExitStack() as hooks:
        for i, kind, component in _components(model):
            for name, mod in component.named_modules():
                if isinstance(mod, nn.Linear):
                    key = (i, kind, name + ".weight")
                    hooks.enter_context(mod.register_forward_pre_hook(
                        lambda m, args, k=key: capture(k, args[0])))
        mi._features(model, ids)
    return bases


def _delta_stats(layer, kind, base, adapted, bases):
    """Same direct-sum PR and energy weighting as layer_component_knockout."""
    total, energy, fourth, projected = torch.zeros(4, dtype=torch.double, device=mi._device(adapted))
    for name, p in adapted.named_parameters():
        delta = p.double() - base.get_parameter(name).double()
        e = delta.square().sum()
        total += e
        if p.ndim == 2:
            energy += e
            fourth += mi._gram(delta).square().sum()
            projected += (delta @ bases[layer, kind, name].to(p.device)).square().sum()
    return dict(delta_l2=math.sqrt(float(total)),
                delta_effective_rank=float(energy.square() / fourth) if fourth else 0.,
                subspace_overlap_top_k=min(1., float(projected / energy)) if energy else 0.)


def _buckets(rows, budget):
    """Only right padding, invisible to earlier causal positions. Bound the full-vocab workspace."""
    ordered = sorted([(x, y) for xs, ys in rows for x, y in zip(xs, ys, strict=True)],
                     key=lambda pair: len(pair[0]), reverse=True)
    start = 0
    while start < len(ordered):
        count = max(1, budget // len(ordered[start][0]))
        xs, ys = zip(*ordered[start:start + count], strict=True)
        yield pad_sequence(xs, batch_first=True)[:, :-1], pad_sequence(ys, batch_first=True, padding_value=-100)[:, 1:]
        start += count


def _intervention_scores(base, model, rows, swaps, *, kl):
    """Replay only the affected suffix, using the actual HF block arguments (RoPE, masks, etc.).

    Return the intact score followed by the single-component reversions. Project
    only scored tokens; keep the full-vocabulary reference on device for one bucket.
    """
    net, device = mi._backbone(model), mi._device(model)
    norm = net.norm if hasattr(net, "norm") else net.final_layer_norm
    head = model.get_output_embeddings()
    totals = torch.zeros(1 + len(swaps), device=device, dtype=torch.double)
    count = 0
    budget = min(3072, 96_000_000 // model.config.vocab_size) if kl else 3072
    for ids, labels in _buckets(rows, budget):
        live = labels.ne(-100)
        targets = labels[live].to(device)
        index = live.flatten().nonzero().flatten().to(device)
        count += len(targets)
        ids = ids.to(device)

        def select(h):
            return h.flatten(0, 1).index_select(0, index)

        if kl:
            h0 = mi._forward(mi._backbone(base), ids).last_hidden_state
            logq = base.get_output_embeddings()(select(h0)).double().log_softmax(-1)
            q = logq.exp()

        def score(h):
            logp = head(h).double().log_softmax(-1)
            if kl:
                return logp.sub_(logq).mul_(q).sum().neg()
            return nn.functional.nll_loss(logp, targets, reduction="sum")

        calls = []
        with ExitStack() as hooks:
            for block in net.layers:
                hooks.enter_context(block.register_forward_pre_hook(
                    lambda m, args, kwargs: calls.append((args, kwargs)), with_kwargs=True))
            intact = mi._forward(net, ids).last_hidden_state
        totals[0] += score(select(intact))
        for j, (i, _, src, dst) in enumerate(swaps, 1):
            args, kwargs = calls[i]
            with mi._revert(src, dst):
                h = mi._residual(net.layers[i](*args, **kwargs))
            for k in range(i + 1, len(calls)):
                args, kwargs = calls[k]
                h = mi._residual(net.layers[k](h, *args[1:], **kwargs))
            totals[j] += score(norm(select(h)))
    if not count:
        raise ValueError("no scored next tokens in probe set")
    return (totals / count).tolist()


@torch.no_grad()
def _knockout(base, model, base_rows, task_rows, bases, top_k):
    """Batched attn/MLP specialisation of mech_interp.layer_component_knockout."""
    swaps = [(i, kind, src, dst) for (i, kind, src), (_, _, dst) in
             zip(_components(base), _components(model), strict=True)]
    task_loss, *losses = _intervention_scores(base, model, task_rows, swaps, kl=False)
    base_kl, *kls = _intervention_scores(base, model, base_rows, swaps, kl=True)
    records = [
        dict(layer=i, component=kind, task_loss_increase=loss - task_loss,
             base_kl_reduction=base_kl - kl, **_delta_stats(i, kind, src, dst, bases))
        for (i, kind, src, dst), loss, kl in zip(swaps, losses, kls, strict=True)
    ]
    return dict(task_loss=task_loss, base_kl=base_kl, top_k=top_k, knockouts=records)


def _circuit_geometry(model, prompts):
    """LAMBADA post-block peak/RMS and head/query-weighted sink mass, excluding query zero."""
    blocks = mi._backbone(model).layers
    accum = [mi._DomainLayer() for _ in blocks]
    with mi._eval(model, attention=True), ExitStack() as hooks:
        for block, acc in zip(blocks, accum, strict=True):
            hooks.enter_context(block.register_forward_hook(
                lambda m, args, out, a=acc: a.add_hidden(mi._residual(out), 1)))
        for ids in prompts:
            mi._features(model, ids, lambda i, w: accum[i].add_attention(w))
    ratios, sinks = [], []
    for a in accum:
        rms = math.sqrt(a.energy / (a.n_tokens * a.pooled[0].size(1)))
        ratios.append(a.peak / rms if rms else 0.)
        sinks.append(a.sink / a.queries)
    return dict(outlier_ratio=ratios, position0_mass=sinks)


def _induction(base, model, tokenizer, seed, before, after):
    excluded = set(tokenizer.all_special_ids)
    excluded.update(range(len(tokenizer), base.config.vocab_size))
    heads = mi.induction_head_score(base, model, seed=seed, bos_id=tokenizer.bos_token_id, special_ids=excluded)

    def change(x, y):
        return dict(base=x, adapted=y, delta=y - x)

    layers = []
    for i, (left, right) in enumerate(zip(heads["base"], heads["adapted"], strict=True)):
        row = dict(layer=i, induction_head_score=change(float(np.mean(left)), float(np.mean(right))))
        for k in before:
            row[k] = change(before[k][i], after[k][i])
        layers.append(row)
    means = {k: {s: float(np.mean([row[k][s] for row in layers])) for s in layers[0][k]}
             for k in layers[0] if k != "layer"}
    return dict(heads=heads, layers=layers, **means)


def _cooption(layers):
    # Within-layer quartiles are defined by base E|a|. Pool *energy* before
    # normalizing: a nearly motionless layer should not get an equal vote.
    result = dict(layers=layers)
    for domain in ("base", "task"):
        energy = np.array([row[domain]["shift_energy"] for row in layers])
        shares = np.array([row[domain]["fractions"] for row in layers])
        pooled = energy @ shares / energy.sum() if energy.sum() else np.zeros(4)
        result[domain] = dict(zip(QUARTILES, pooled.tolist(), strict=True))
    return result


def _fit(base, cfg, train, bs, pad, device):
    model = copy.deepcopy(base).to(device).requires_grad_(True)
    model.gradient_checkpointing_enable()
    opt = build_optimizer(cfg["base_opt"], model, lr=cfg["lr"], weight_decay=0., mup=False, **cfg["opt_kwargs"])
    rng = np.random.default_rng(cfg["seed"])
    # The separate Phase 3 tail/step diagnostics observe updates only.
    stage = train_sft_stage(model, opt, _shuffled_batches(train, bs, pad, rng), steps=cfg["steps"],
                            grad_accum=16 // bs, warmup_frac=.05, bf16=True, device=device,
                            seed=cfg["seed"], track_weight_l2=False)
    del opt
    model.zero_grad(set_to_none=True)
    model.gradient_checkpointing_disable()
    return model.eval(), stage


def _run(cfg, device, tokenizer, base, examples, bases, before):
    start = time.perf_counter()
    train, tasks, pad, anchor_rows, task_rows = examples
    model, stage = _fit(base, cfg, train, cfg["batch_size"], pad, device)
    _trim_ram()
    scores = {name: evaluate_generation_task(model, tokenizer, task.test, task.score_fn, device=device,
                                             max_new_tokens=16, batch_size=16)["score"]
              for name, task in tasks.items()}
    anchors, prompts = _prompts(anchor_rows), _prompts(task_rows, task=True)
    base.to(device)
    try:
        with _ieee(device):
            knockout = _knockout(base, model, anchor_rows, task_rows, bases, cfg["top_k"])
            sim = mi.dual_prompt_cka(base, model, anchors, prompts)
            if None in sim["base"] or None in sim["task"]:
                raise ValueError("undefined CKA: zero self-HSIC in held-out residuals")
            cka = [dict(layer=i, base_cka=b, task_cka=t, base_minus_task_cka=b - t)
                   for i, (b, t) in enumerate(zip(sim["base"], sim["task"], strict=True))]
            cooption = _cooption(mi.mlp_neuron_cooption(base, model, anchors, prompts))
            induction = _induction(base, model, tokenizer, cfg["seed"], before, _circuit_geometry(model, anchors))
    finally:
        base.cpu()
    return dict(**cfg, device=str(device), task_acc=.5 * sum(scores.values()),
                fomc_acc=scores["fomc"], comp_acc=scores["comp"],
                n_base=sum(map(len, anchors)), n_task=sum(map(len, prompts)),
                train_wall_s=stage["train_wall_time_s"], refresh_count=stage["refresh_count"],
                wall_s=time.perf_counter() - start, knockout=knockout, cka=cka, cooption=cooption, induction=induction)


def _summary(runs, methods, seeds):
    """Pair by seed *before* estimating uncertainty, including for within-run differences."""
    lookup = {(r["method"], r["seed"]): r for r in runs}
    if set(lookup) != {(m, s) for m in methods for s in seeds} or len(runs) != len(lookup):
        raise ValueError("expected exactly one run for each matched method and seed")

    def stats(read):
        values = {m: np.array([read(lookup[m, s]) for s in seeds]) for m in methods}
        for v in ("viveka", "viveka_fixed"):
            if v in methods:
                for m in ("adamw", "soap", "muon", "viveka_mu0"):
                    if m in methods:
                        values[f"{v}_minus_{m}"] = values[v] - values[m]
        return {name: summarize_seeds(sample) for name, sample in values.items()}

    def curve(read):
        data = {key: read(run) for key, run in lookup.items()}
        if len({len(rows) for rows in data.values()}) != 1:
            raise ValueError("inconsistent depth across matched runs")

        def get(run):
            return data[run["method"], run["seed"]]

        rows = []
        for i, row in enumerate(get(runs[0])):
            item = {}
            for k, v in row.items():
                if k in ("layer", "component"):
                    if any(other[i][k] != v for other in data.values()):
                        raise ValueError("inconsistent layer/component order")
                    item[k] = v
                elif isinstance(v, dict):
                    item[k] = {key: stats(lambda r: get(r)[i][k][key]) for key in v}
                else:
                    item[k] = stats(lambda r: get(r)[i][k])
            rows.append(item)
        return rows

    def quartiles(run):
        return [dict(layer=row["layer"], **{d: dict(zip(QUARTILES, row[d]["fractions"], strict=True))
                                          for d in ("base", "task")}) for row in run["cooption"]["layers"]]

    summary = {k: stats(lambda r: r[k]) for k in ("task_acc", "fomc_acc", "comp_acc")}
    summary.update({k: stats(lambda r: r["knockout"][k]) for k in ("task_loss", "base_kl")})
    summary["knockout"] = curve(lambda r: r["knockout"]["knockouts"])
    summary["cka"] = curve(lambda r: r["cka"])
    summary["cooption"] = {d: {q: stats(lambda r: r["cooption"][d][q]) for q in QUARTILES}
                           for d in ("base", "task")}
    summary["cooption"]["layers"] = curve(quartiles)
    summary["induction"] = {k: {s: stats(lambda r: r["induction"][k][s]) for s in ("base", "adapted", "delta")}
                            for k in ("induction_head_score", "outlier_ratio", "position0_mass")}
    summary["induction"]["layers"] = curve(lambda r: r["induction"]["layers"])
    return summary


def main(argv=None):
    args = parse_args(argv)
    arch, device = args.arch, torch.device(args.device)
    bs = 2 if arch == "qwen3-0.6b" else 4
    lrs = json.loads(Path(LR_CONFIG.format(arch=arch)).read_text())
    runs, pending = [], []
    for method in args.methods:
        opt = "viveka" if method.startswith("viveka") else method
        for seed in args.seeds:
            kw = {}
            if opt == "viveka":
                kw = phase3.optimizer_kwargs(arch, seed)
                if method != "viveka_mu0":
                    kw["mu"] = 10.
            elif opt == "soap":
                kw = dict(park_basis_on_cpu=bs == 2)
            cfg = dict(schema=1, arch=arch, method=method, seed=seed, base_opt=opt, opt_kwargs=kw,
                       lr=float(lrs[opt]), steps=args.steps, batch_size=bs, max_seq_len=MAX_SEQ_LEN,
                       eval_batches=args.eval_batches, top_k=args.top_k, task_split="test", anchor_split_role="eval")
            path = args.out_dir / f"posttrain_{arch}_{method}_s{seed}.json"
            if path.is_file():
                record = json.loads(path.read_text())
                if (all(record.get(k) == v for k, v in cfg.items())
                        and all(record.get(k) for k in ("knockout", "cka", "cooption", "induction"))):
                    print(f"[SKIP cached] {path.stem}", flush=True)
                    runs.append(record)
                    continue
            pending.append((cfg, path))

    if pending:
        torch.set_float32_matmul_precision("high")
        tokenizer = AutoTokenizer.from_pretrained(ARCH_REPOS[arch])
        examples = _examples(tokenizer, bs, args.eval_batches)
        base = AutoModelForCausalLM.from_pretrained(ARCH_REPOS[arch], dtype=torch.float32).eval()
        anchors = _prompts(examples[3])
        base.to(device)
        try:
            with _ieee(device):
                bases = _base_bases(base, anchors, args.top_k)
                before = _circuit_geometry(base, anchors)
        finally:
            base.cpu()
        _trim_ram()
        for cfg, path in pending:
            print(f"[START] {path.stem} lr={cfg['lr']}", flush=True)
            rec = _run(cfg, device, tokenizer, base, examples, bases, before)
            runs.append(_result(rec, path))
            _trim_ram()
            print(f"[DONE {rec['wall_s']:.1f}s] {path.stem} task_acc={rec['task_acc']:.4f} "
                  f"base_kl={rec['knockout']['base_kl']:.6g}", flush=True)
        del base, bases
        _trim_ram()

    summary = dict(arch=arch, methods=args.methods, seeds=args.seeds, steps=args.steps, top_k=args.top_k,
                   n_base=runs[0]["n_base"], n_task=runs[0]["n_task"],
                   eval_batches=args.eval_batches, lrs={r["method"]: r["lr"] for r in runs},
                   protocol=dict(ci=f"Two-sided 95% Student-t over seeds, df={len(args.seeds) - 1}; "
                                    "paired differences; unadjusted",
                                 training="Phase 3 frozen self-Fisher, locked Phase 2b LRs, all weights trainable",
                                 task_acc="Mean greedy accuracy over full FOMC and comp_arith tests",
                                 knockout="Answer NLL increase and LAMBADA forward KL reduction, nats/token",
                                 cka="Debiased token CKA; LAMBADA vs task prompts without gold answers",
                                 cooption="Base E|a| quartiles within layer; pooled squared shift energy",
                                 induction="Mean across heads; sink and peak/RMS on LAMBADA; delta = adapted - base"),
                   **_summary(runs, args.methods, args.seeds))
    path = args.out_dir / f"summary_posttrain_{arch}.json"
    _result(summary, path)
    print(f"Saved {path}", flush=True)


if __name__ == "__main__":
    main()
