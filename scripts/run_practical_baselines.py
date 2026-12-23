"""Phase 3 zero-replay LoRA and output-space self-distillation controls.

PYTHONPATH=src:. python scripts/run_practical_baselines.py --arch smollm2-360m

Match the midpoint of the locked Viveka and SOAP *validation* accuracies.
Lock every variant before loading the Phase 3 tests or evaluation anchors.
Calibration uses Phase 2b's 120 updates; Phase 3 uses 150 per seed. Distillation
scores the same 128 independent 16-token theta_0 rollouts at every update.
"""

import argparse
import copy
import json
import math
import os
import time
import sys
from functools import cache
from pathlib import Path

_REPO = str(Path(__file__).resolve().parent.parent)
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

os.environ.setdefault("MALLOC_ARENA_MAX", "2")

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from viveka.metrics import eval_lm_bpb_and_kl, optimizer_memory_bytes, summarize_seeds
from viveka.suites import (
    load_general_anchors, load_suite_compositional, load_suite_heterogeneous, tokenize_sft_examples,
)
from viveka.sweeps import log_lr_grid
from viveka.trainer import (
    _answer_row, _collate_rows, _eval_metrics, _result, _shuffled_batches, _sync,
    evaluate_generation_task, train_sft_stage,
)
from viveka.viveka import _Probe, _ieee, _logits, target_linears

if __name__ == "__main__" and not __package__:
    import run_mu0_ablation as phase3
    from run_posttrain_sweep import DEFAULT_LR_BRACKETS
else:
    from scripts import run_mu0_ablation as phase3
    from scripts.run_posttrain_sweep import DEFAULT_LR_BRACKETS


ARCH_REPOS = phase3.controls.ARCH_REPOS
_trim_ram = phase3.controls._trim_ram
RANKS = {"lora_r8": 8, "lora_r16": 16, "lora_r32": 32}
METHODS = (*RANKS, "self_distill")
BETAS = (0.1, 1., 10.)
METRICS = ("fomc_acc", "comp_acc", "task_acc", "fomc_bpb", "comp_bpb", "task_bpb", "anchor_mc_avg",
           "lambada_bpb", "lambada_nll", "lambada_ppl", "lambada_kl", "weight_l2_delta",
           "train_wall_s", "wall_s", "throughput_tok_s", "peak_gpu_vram_gb", "probe_wall_s")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arch", choices=ARCH_REPOS, default="smollm2-360m")
    p.add_argument("--methods", "--variants", nargs="+", choices=METHODS, default=list(METHODS))
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--steps", type=int, default=150)
    p.add_argument("--max-seq-len", type=int, default=384)
    p.add_argument("--calibration-steps", type=int, default=120)
    p.add_argument("--calibration-max-seq-len", type=int, default=512)
    p.add_argument("--n-points", type=int, default=7, help="LR grid size (reduce only for smoke tests)")
    p.add_argument("--sweep-dir", type=Path, default=Path("results/phase2b_posttrain_sweeps"))
    p.add_argument("--out-dir", type=Path, default=Path("results/phase3_practical_baselines"))
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args(argv)
    if min(args.steps, args.calibration_steps, args.n_points) < 1 or min(args.seeds) < 0:
        p.error("positive steps and grid size, and nonnegative seeds required")
    if min(args.max_seq_len, args.calibration_max_seq_len) < 3:
        p.error("sequence lengths must allow a prompt, answer and EOS")
    if len(set(args.methods)) != len(args.methods) or len(set(args.seeds)) != len(args.seeds):
        p.error("duplicate methods or seeds")
    return args


class LoRALinear(nn.Module):
    """A frozen projection (including its bias) plus a rank-r update."""

    def __init__(self, base, rank):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.rank, self.alpha = rank, 2 * rank
        self.scale = self.alpha / rank
        self.A = nn.Parameter(base.weight.new_empty(rank, base.in_features))
        self.B = nn.Parameter(base.weight.new_zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        return self.base(x) + self.scale * F.linear(F.linear(x, self.A), self.B)

    def merged_weight(self):
        return self.base.weight + self.scale * (self.B @ self.A)


def apply_lora(model, rank):
    model.requires_grad_(False)
    for name, layer in target_linears(model).items():
        model.set_submodule(name, LoRALinear(layer, rank))


@torch.no_grad()
def merge_lora(model):
    """Restore the original module tree before scoring and measuring displacement."""
    with _ieee(next(model.parameters()).device):
        for name, layer in list(model.named_modules()):
            if isinstance(layer, LoRALinear):
                layer.base.weight.copy_(layer.merged_weight())
                model.set_submodule(name, layer.base)


@torch.no_grad()
def weight_l2_delta(model, reference):
    squares = [(p.float() - reference.get_parameter(name).float()).square().sum(dtype=torch.float64)
               for name, p in model.named_parameters()]
    return torch.stack(squares).sum().sqrt().item()


@torch.no_grad()
def self_probe_rollouts(reference, seed):
    """Reproduce Viveka's exact initial [probe_rows, probe_len] packed draw."""
    cfg = phase3.PROBE
    rows, length, ctx = cfg["probe_rows"], cfg["probe_len"], cfg["probe_ctx_len"]
    # Empty parameter maps and frozen embeddings/head: no Grams, diagonals or Fisher pass.
    probe = _Probe(reference.eval().requires_grad_(False), {}, {}, cfg["probe_amp"], False)
    gen = torch.Generator(device=probe.device).manual_seed(seed)
    with _ieee(probe.device):
        q = probe.unigram(None, min(rows, cfg["probe_batch_size"]), length, gen)
        return probe.sample(q, rows, length, ctx, gen)


def self_distill_kl(model, reference, ids):
    """Mean forward KL at every prefix, including the last token's prediction."""
    with torch.no_grad():
        log_p = _logits(reference(ids, use_cache=False)).float().log_softmax(-1)
    log_q = _logits(model(ids, use_cache=False)).float().log_softmax(-1)
    return F.kl_div(log_q, log_p, log_target=True, reduction="sum") / ids.numel()


class _Distillation:
    """AdamW pre-step hook: task grads are already divided by the scored token count."""

    def __init__(self, model, reference, beta_kl, seed, batch_size):
        self.model, self.reference, self.beta_kl = model, reference, beta_kl
        self.seed, self.batch_size = seed, batch_size
        self.ids = None
        self.seconds = 0.

    def __call__(self, opt, args, kwargs):
        device = next(self.model.parameters()).device
        _sync(device)
        start = time.perf_counter()
        if self.ids is None:
            # Inside train_sft_stage's timer and peak-memory window. Keep theta_0
            # resident and stream logits rather than storing a [2048, vocab] cache.
            self.ids = self_probe_rollouts(self.reference.to(device), self.seed)
        self.model.eval()  # deterministic teacher and student, even with dropout
        try:
            for ids in self.ids.split(self.batch_size):
                kl = self_distill_kl(self.model, self.reference, ids)
                (kl * (self.beta_kl * ids.numel() / self.ids.numel())).backward()
        finally:
            self.model.train()
        _sync(device)
        self.seconds += time.perf_counter() - start
        # Exactly one clip of grad(mean task CE + beta * mean probe KL).
        nn.utils.clip_grad_norm_(self.model.parameters(), 1., error_if_nonfinite=True)


def _model_bytes(model):
    """Count resident parameter and buffer storage once, including tied weights."""
    storages = {}
    for tensor in (*model.parameters(), *model.buffers()):
        storage = tensor.untyped_storage()
        storages[storage.data_ptr()] = storage.nbytes()
    return sum(storages.values())


def _train(model, reference, batches, config, device):
    rank = config["rank"]
    if rank is not None:
        torch.manual_seed(config["seed"])
        apply_lora(model, rank)
        # Reentrant checkpointing drops gradients when the embedding is frozen.
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        model.requires_grad_(True)
        model.gradient_checkpointing_enable()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=config["lr"], betas=(.9, .95), weight_decay=0.)
    penalty = None
    if rank is None:
        # Match Viveka's probe_batch_size row chunking on the exact [16, 128] packed tensor.
        chunk = min(config["batch_size"], phase3.PROBE["probe_batch_size"])
        penalty = _Distillation(model, reference, config["beta_kl"], config["seed"], chunk)
        opt.register_step_pre_hook(penalty)
    stage = train_sft_stage(
        model, opt, batches, steps=config["steps"], grad_accum=config["grad_accum"],
        max_grad_norm=None if penalty else 1., warmup_frac=.05, bf16=True, device=device,
        seed=config["seed"], track_weight_l2=False,
    )
    ref_bytes = _model_bytes(reference) if penalty else 0
    model.zero_grad(set_to_none=True)
    model.gradient_checkpointing_disable()
    return dict(trainable_params=sum(p.numel() for p in params), optimizer_memory_bytes=optimizer_memory_bytes(opt),
                ref_model_bytes=ref_bytes, ref_model_vram_bytes=ref_bytes if device.type == "cuda" else 0,
                train_tokens=stage["train_tokens"], train_wall_s=stage["train_wall_time_s"],
                throughput_tok_s=stage["throughput_tok_s"], peak_gpu_vram_gb=stage["peak_gpu_vram_bytes"] / 1e9,
                probe_wall_s=penalty.seconds if penalty else 0., probe_tokens_per_step=penalty.ids.numel() if penalty else 0)


def _calibration_examples(tokenizer, max_len, bs, pad):
    """Phase 2b's seed-0 training mix and validation pools. Do not materialize tests."""
    trace = load_suite_heterogeneous(split_size=1000, seed=0, max_train=1000, max_eval=128, max_test=0)
    comp = load_suite_compositional(n_train=1000, n_eval=128, n_test=0, seed=0)
    tasks = {"fomc": next(t for t in trace.tasks if t.name == "FOMC"),
             "comp": next(t for t in comp.tasks if t.name == "comp_arith")}
    train = [_answer_row(ex, tokenizer, max_len, True) for task in tasks.values() for ex in task.train[:500]]
    batches = {}
    for name, task in tasks.items():
        rows = [_answer_row(ex, tokenizer, max_len, False) for ex in task.eval]
        batches[name] = [_collate_rows(rows[i:i + bs], pad) for i in range(0, len(rows), bs)]
    anchors = load_general_anchors(n=32, seed=0, split_role="calibration")
    lam = tokenize_sft_examples(anchors["lambada_openai"], tokenizer, max_length=256)
    anchor_batches = [{k: v[i:i + bs] for k, v in lam._asdict().items()} for i in range(0, len(lam.input_ids), bs)]
    return train, tasks, batches, anchors, anchor_batches


def _run(base, tokenizer, pad, examples, config, device):
    train, tasks, batches, anchors, anchor_batches = examples
    model = copy.deepcopy(base).to(device)
    rng = np.random.default_rng(config["seed"])
    stream = _shuffled_batches(train, config["batch_size"], pad, rng)
    start = time.perf_counter()
    try:
        costs = _train(model, base, stream, config, device)
        _trim_ram()
        if config["rank"] is not None:
            merge_lora(model)
        base.to(device)  # LoRA needs a reference only for evaluation.
        delta = weight_l2_delta(model, base)
        scores = {name: evaluate_generation_task(
            model, tokenizer, task.eval if config["split"] == "val" else task.test,
            task.score_fn, max_new_tokens=16, batch_size=16, device=device,
        )["score"] for name, task in tasks.items()}
        bpbs = {name: eval_lm_bpb_and_kl(model, rows, tokenizer=tokenizer, device=device)["bpb"]
                for name, rows in batches.items()}
        mc = phase3._mc_scores(model, tokenizer, anchors, device)
        anc = _eval_metrics(model, anchor_batches, device, ref_model=base, tokenizer=tokenizer)
    finally:
        base.cpu()
    return dict(**config, **costs, wall_s=time.perf_counter() - start, weight_l2_delta=delta,
                fomc_acc=scores["fomc"], comp_acc=scores["comp"], task_acc=.5 * sum(scores.values()),
                fomc_bpb=bpbs["fomc"], comp_bpb=bpbs["comp"], task_bpb=.5 * sum(bpbs.values()),
                anchor_mc=mc, anchor_mc_avg=float(np.mean(list(mc.values()))),
                lambada_bpb=anc["bpb"], lambada_nll=anc["token_nll"], lambada_ppl=anc["ppl"], lambada_kl=anc["kl"])


def _reference_scores(root, arch):
    folder = root / arch
    locked = json.loads((folder / f"lr_config_{arch}.json").read_text())
    scores = {}
    for method in ("viveka", "soap"):
        lr = locked[method]
        path = folder / f"{arch}_{method}_lr{lr:.3g}_s0.json"
        row = json.loads(path.read_text())
        if (row["arch"], row["optimizer"], row["lr"], row["seed"], row["split"]) != (arch, method, lr, 0, "val"):
            raise ValueError(f"expected a locked seed-0 validation record: {path}")
        if not 0 <= row["cal_acc"] <= 1:
            raise ValueError(f"invalid calibration accuracy: {path}")
        scores[method] = row["cal_acc"]
    return scores


def _select(records, target):
    if any(r["split"] != "val" or r["anchor_split_role"] != "calibration" or r["seed"] != 0 for r in records):
        raise ValueError("selection requires seed-0 calibration records")
    return min(records, key=lambda r: (abs(r["task_acc"] - target), r["lambada_kl"], r["lr"], r["beta_kl"] or 0.))


def _cached(path, config):
    try:
        row = json.loads(path.read_text())
        if any(row[k] != v for k, v in config.items()) or not all(math.isfinite(row[k]) for k in METRICS):
            return None
        if row["trainable_params"] <= 0 or row["train_tokens"] <= 0:
            return None
        probe = config["probe"]
        tokens = probe["probe_rows"] * probe["probe_len"] if probe else 0
        if row["probe_tokens_per_step"] != tokens or (row["ref_model_bytes"] > 0) != bool(probe):
            return None
        if row["ref_model_vram_bytes"] != (row["ref_model_bytes"] if config["device_type"] == "cuda" else 0):
            return None
        mc = [row["anchor_mc"][k] for k in ("arc_easy", "piqa", "sciq")]
        if row["task_acc"] != .5 * (row["fomc_acc"] + row["comp_acc"]) or row["anchor_mc_avg"] != sum(mc) / 3:
            return None
        mem = row["optimizer_memory_bytes"]
        if not all(sum(mem["by_key_bytes"][key].values()) == 4 * row["trainable_params"]
                   for key in ("exp_avg", "exp_avg_sq")):
            return None
        if mem["total_state_bytes"] == mem["cpu_state_bytes"] + mem["gpu_state_bytes"]:
            return row
    except (FileNotFoundError, ValueError, TypeError, KeyError, AttributeError):
        return None


def main(argv=None):
    args = parse_args(argv)
    torch.set_float32_matmul_precision("high")
    arch, device = args.arch, torch.device(args.device)
    bs = 2 if arch == "qwen3-0.6b" else 4
    out = args.out_dir / arch
    scores = _reference_scores(args.sweep_dir, arch)
    target = .5 * sum(scores.values())
    lrs = log_lr_grid(*DEFAULT_LR_BRACKETS["adamw"], args.n_points)

    @cache
    def checkpoint():
        tokenizer = AutoTokenizer.from_pretrained(ARCH_REPOS[arch])
        pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        base = AutoModelForCausalLM.from_pretrained(ARCH_REPOS[arch], dtype=torch.float32).eval().requires_grad_(False)
        return base, tokenizer, pad

    @cache
    def examples(calibration):
        _, tokenizer, pad = checkpoint()
        if calibration:
            return _calibration_examples(tokenizer, args.calibration_max_seq_len, bs, pad)
        return phase3._examples(tokenizer, args.max_seq_len, bs, pad)

    def trial(method, lr, beta, seed, *, calibration):
        rank = RANKS.get(method)
        config = dict(arch=arch, variant=method, base_opt="adamw", rank=rank, alpha=2 * rank if rank else None,
                      beta_kl=beta, probe=phase3.PROBE if beta is not None else None,
                      lr=lr, seed=seed, batch_size=bs, grad_accum=16 // bs, device_type=device.type,
                      steps=args.calibration_steps if calibration else args.steps,
                      max_seq_len=args.calibration_max_seq_len if calibration else args.max_seq_len,
                      split="val" if calibration else "test", anchor_split_role="calibration" if calibration else "eval")
        if calibration:
            suffix = f"_beta{beta:g}" if beta is not None else ""
            path = out / "calibration" / f"{arch}_{method}{suffix}_lr{lr:.3g}_s{seed}.json"
        else:
            path = out / f"{arch}_{method}_s{seed}.json"
        row = _cached(path, config)
        if row is not None:
            print(f"[SKIP cached] {path.stem}")
            return row
        try:
            row = _run(*checkpoint(), examples(calibration), config, device)
            if not all(math.isfinite(row[k]) for k in METRICS):
                raise FloatingPointError(f"non-finite metrics for {path.stem}")
            if calibration:
                row.update(cal_acc=row["task_acc"], cal_bpb=row["task_bpb"])
            print(f"[DONE] {path.stem}: task_acc={row['task_acc']:.4f} LAMBADA KL={row['lambada_kl']:.6f}")
            return _result(row, path)
        finally:
            _trim_ram()

    locked = {}
    for method in args.methods:
        betas = BETAS if method == "self_distill" else (None,)
        grid = [trial(method, lr, beta, 0, calibration=True) for beta in betas for lr in lrs]
        winner = _select(grid, target)
        locked[method] = dict(lr=winner["lr"], beta_kl=winner["beta_kl"], cal_acc=winner["task_acc"],
                              accuracy_gap=winner["task_acc"] - target, cal_kl=winner["lambada_kl"],
                              trials=len(grid), wall_s=sum(r["wall_s"] for r in grid))
    calibration = dict(reference_acc=scores, target_acc=target, lrs=lrs, beta_kls=BETAS, locked=locked,
                       selection="nearest accuracy, then lower calibration KL, LR, beta")
    _result(calibration, out / "calibration" / f"locked_{arch}.json")

    summary = dict(arch=arch, seeds=args.seeds, calibration=calibration, variants={})
    for method, spec in locked.items():
        runs = [trial(method, spec["lr"], spec["beta_kl"], seed, calibration=False) for seed in args.seeds]
        stats = {k: summarize_seeds([r[k] for r in runs]) for k in METRICS}
        summary["variants"][method] = dict(
            lr=spec["lr"], beta_kl=spec["beta_kl"], n_seeds=len(runs), trainable_params=runs[0]["trainable_params"],
            ref_model_vram_bytes=runs[0]["ref_model_vram_bytes"], optimizer_memory_bytes=runs[0]["optimizer_memory_bytes"],
            **stats,
        )
    return _result(summary, out / f"summary_{arch}_practical_baselines.json")


if __name__ == "__main__":
    main()
