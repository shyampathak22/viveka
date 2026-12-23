"""Option B2: zero-shot μP transfer, compared at equal tokens, FLOPs and time.

PYTHONPATH=src:. python scripts/run_option_b2_flop_scaling.py --device cuda:0

Use the audit's four-domain stream and score all five validation shards. Sample
at the first complete update crossing each fifth, masking only the final tail.
The FLOP model counts scored targets, Fisher probes and the specified matrix
operations; it is an estimate, not a hardware instruction counter.
"""

import argparse
import fcntl
import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault("MALLOC_ARENA_MAX", "2")

import torch
from torch.utils.data import DataLoader

if __package__:
    from . import run_pretrain_audit as audit
    from .run_phase2_pareto import final_metrics
else:
    import run_pretrain_audit as audit
    from run_phase2_pareto import final_metrics
from viveka.data_mix import DOMAIN_MIX_SPEC, SingleDomainTokenDataset
from viveka.metrics import optimizer_memory_bytes, summarize_seeds
from viveka.model_mup import ModernTransformer, MuPConfig, count_params
from viveka.sweeps import make_cosine_scheduler, match_learning_frontier
from viveka.trainer import _Updates, _eval_metrics, _result, _sync


BUDGETS = {"scale_50m": 100_000_000, "scale_150m": 150_000_000, "scale_350m": 150_000_000}
MICROBATCH = {"scale_50m": 8, "scale_150m": 4, "scale_350m": 2}
OPTIMIZERS = ("adamw", "muon", "soap", "viveka")
MEMORY = ("gpu_state_bytes", "cpu_state_bytes", "total_state_bytes")


def _common_args(p, optimizers, seeds):
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--data-dir", type=Path, default=Path("data/pretrain_mix_1200m"))
    p.add_argument("--lr-lock", type=Path, default=Path("results/phase5_pretrain_audit") / audit.LOCK)
    p.add_argument("--optimizers", nargs="+", choices=optimizers, default=list(optimizers))
    p.add_argument("--seeds", nargs="+", type=int, default=seeds)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--grad-accum", type=int, help="default: 64 sequences per update")
    p.add_argument("--viveka-v-floor", type=float, default=.1)
    p.add_argument("--viveka-scale-mode", choices=("median", "mean"), default="median")
    p.add_argument("--viveka-mu", type=float, default=.002)
    p.add_argument("--viveka-rtol", type=float, default=.15)


def _validate(p, args):
    if args.seq_len < 2 or any(x is not None and x < 1 for x in (args.batch_size, args.grad_accum)):
        p.error("need sequence length >= 2 and positive batch size and accumulation")
    if args.grad_accum is None and args.batch_size and 64 % args.batch_size:
        p.error("batch size must divide 64 unless --grad-accum is explicit")
    if len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
        p.error("seeds must be distinct and nonnegative")
    if not (0 <= args.viveka_mu < math.inf and 0 <= args.viveka_v_floor < math.inf
            and 0 < args.viveka_rtol < math.inf):
        p.error("invalid Viveka gate, floor or refresh tolerance")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    _common_args(p, (*OPTIMIZERS, "viveka_mu0"), [0, 1, 2])
    p.add_argument("--presets", nargs="+", choices=BUDGETS, default=list(BUDGETS))
    p.add_argument("--tokens", type=int, help="override the budget for every selected preset")
    p.add_argument("--out-dir", type=Path, default=Path("results/option_b2_flop_scaling"))
    args = p.parse_args(argv)
    _validate(p, args)
    if args.tokens is not None and args.tokens < 1:
        p.error("token budget must be positive")
    return args


def _locked_rates(args):
    rates = json.loads(args.lr_lock.read_text())
    for condition in args.optimizers:
        name = condition.split("_")[0]
        spec = rates[name]
        h, a = spec["hidden_lr"], spec["aux_lr"]
        if h not in audit.HIDDEN_LRS[name] or a not in audit.AUX_LRS or not math.isclose(
                spec["aux_lr_ratio"], a / h):
            raise ValueError(f"invalid clean LR pair for {name} in {args.lr_lock}")
    return rates


def _config(args, preset, seed, condition, tokens, pair):
    # Keep the audit's μP groups, independent shrinkage and probe dimensions.
    opts = argparse.Namespace(**vars(args))
    opts.batch_size = args.batch_size or MICROBATCH[preset]
    opts.scale_tokens = tokens
    opts.sequences_per_domain = getattr(args, "sequences_per_domain", None)
    cfg = audit._config(opts, preset, seed, condition, pair["hidden_lr"], pair["aux_lr"])
    large = preset == "scale_350m"
    cfg["model"]["gradient_checkpointing"] = large
    extra = cfg["opt_kwargs"]
    if cfg["optimizer"] == "viveka":
        extra.update(mu=0. if condition == "viveka_mu0" else args.viveka_mu,
                     scale_mode=args.viveka_scale_mode, v_floor=args.viveka_v_floor,
                     refresh_geo_tol=args.viveka_rtol)
    if cfg["optimizer"] in ("viveka", "soap"):
        extra["park_basis_on_cpu"] = large
    return cfg


def _validation(args):
    return {d: SingleDomainTokenDataset(args.data_dir, d, args.seq_len, split="val")
            for d in DOMAIN_MIX_SPEC}


def _evaluate(model, val, batch_size, device, ref_model):
    # Same byte accounting and bounded full-vocabulary KL as run_pretrain_loop.
    # Use a private loader generator so evaluation cannot alter future probes.
    domains = {}
    generator = torch.Generator()
    for name, dataset in val.items():
        batches = DataLoader(dataset, batch_size=batch_size, generator=generator)
        metrics = _eval_metrics(model, batches, device, ref_model=ref_model)
        size = dataset.meta["total_utf8_bytes"]
        if size <= 0 or dataset.meta["total_tokens"] != metrics["total_tokens"]:
            raise ValueError(f"{name}: byte metadata does not cover scored validation tokens")
        metrics.update(total_utf8_bytes=size, bpb=metrics["total_nats"] / (math.log(2) * size))
        if not math.isfinite(metrics["bpb"]) or (ref_model is not None and not math.isfinite(metrics["kl"])):
            raise FloatingPointError(f"{name}: nonfinite validation result")
        domains[name] = metrics
    nats = sum(m["total_nats"] for m in domains.values())
    nll = nats / sum(m["total_tokens"] for m in domains.values())
    bpb = nats / (math.log(2) * sum(m["total_utf8_bytes"] for m in domains.values()))
    return dict(per_domain=domains, per_domain_bpb={d: m["bpb"] for d, m in domains.items()},
                overall_bpb=bpb, token_nll=nll, ppl=math.exp(nll) if nll < 709 else None)


def _flops(opt, name, n, step, tokens):
    refreshes = getattr(opt, "n_refreshes", 0)
    group = opt.param_groups[0]
    probe_tokens = refreshes * group.get("probe_rows", 0) * group.get("probe_len", 0)
    shapes = [p.shape for p in opt.matrices.values()]
    qr_steps = refreshes
    if name == "soap":
        # SOAP forms its first basis at step 1, then on multiples of precond_freq.
        freq = group["precond_freq"]
        qr_steps = step // freq + int(step > 0 and freq > 1)
    qr = qr_steps * sum(4 * (m**3 + k**3) for m, k in shapes)
    ns = step * 5 * sum(2 * m * k * min(m, k) for m, k in shapes) if name == "muon" else 0
    train, probe = 6 * n * tokens, 6 * n * probe_tokens
    overhead = probe + qr + ns
    return dict(n_refreshes=refreshes, n_qr_steps=qr_steps, probe_tokens=probe_tokens,
                forward_backward_flops=train, probe_flops=probe, qr_flops=qr, ns_flops=ns,
                optimizer_flops=overhead, total_flops=train + overhead,
                estimated_train_flops=train + probe)


def _fit(model, opt, cfg, train, val, due, *, path, ref_model=None):
    """One continuous schedule. Time only updates, including loader and probes."""
    device = next(model.parameters()).device
    torch.manual_seed(cfg["seed"])
    loader = DataLoader(train, batch_size=cfg["batch_size"],
                        generator=torch.Generator().manual_seed(cfg["seed"]))
    steps = max(due)
    scheduler = make_cosine_scheduler(opt, steps, max(1, steps // 10))
    update = _Updates(model, opt, device, cfg["bf16"])
    n = count_params(model)["non_embedding"]
    history = []
    seconds = train_nats = 0.
    tokens = 0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    def checkpoint(step):
        row = _evaluate(model, val, cfg["batch_size"], device, ref_model)
        if ref_model is not None:
            row.update(final_metrics(row, "bio"))
        peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
        norm = max(float(m.weight.detach().abs().max()) for m in model.modules()
                   if isinstance(m, torch.nn.RMSNorm))
        row.update(step=step, target_tokens=due[step], train_tokens=tokens, wall_s=seconds,
                   max_norm_weight=norm, optimizer_memory_bytes=optimizer_memory_bytes(opt),
                   peak_gpu_vram_bytes=peak, peak_gpu_vram_gb=peak / 1e9,
                   **_flops(opt, cfg["optimizer"], n, step, tokens))
        history.append(row)
        # Publish progress outside the timer. Only a completed record is resumable.
        _result(dict(status="running", config=cfg, history=history, n_non_embed_params=n), path)
        print(f"  step={step} tokens={tokens:,} wall_s={seconds:.2f} bpb={row['overall_bpb']:.6f} "
              f"refreshes={row['n_refreshes']}", flush=True)

    if 0 in due:
        checkpoint(0)
    _sync(device)
    start = time.perf_counter()
    batches = iter(loader)
    for step in range(1, steps + 1):
        nats, count, _ = update.step(batches, cfg["grad_accum"], 1.)
        tokens += count
        train_nats += nats
        scheduler.step()
        if step in due:
            _sync(device)
            seconds += time.perf_counter() - start
            checkpoint(step)
            _sync(device)
            start = time.perf_counter()
    if tokens != cfg["tokens"] or not math.isfinite(train_nats):
        raise ValueError("incorrect scored target count or nonfinite training loss")
    opt.zero_grad(set_to_none=True)
    final = history[-1]
    return dict(final, history=history, config=cfg, status="complete", n_non_embed_params=n,
                train_token_nll=train_nats / tokens, throughput_tok_s=tokens / seconds,
                refresh_count=final["n_refreshes"], probe_wall_time_s=update.probe_seconds)


def _cached(path, cfg):
    try:
        rec = json.loads(path.read_text())
        if rec["config"] != cfg:
            raise ValueError(f"settings differ from {path}; choose a separate --out-dir")
        if (rec["status"] == "complete" and rec["train_tokens"] == cfg["tokens"]
                and rec["history"][-1]["train_tokens"] == cfg["tokens"]
                and math.isfinite(rec["overall_bpb"]) and rec["optimizer_memory_bytes"]["total_state_bytes"]):
            print(f"[SKIP cached] {path.stem}", flush=True)
            return rec
    except (FileNotFoundError, json.JSONDecodeError, IndexError, KeyError, TypeError):
        pass
    return None


def _publish_summary(directory, pattern, path, summarize):
    # Filtered jobs can finish concurrently. Serialize scan + atomic publication
    # on the directory itself, so the last worker includes every completed run.
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        records = []
        for file in sorted(directory.glob(pattern)):
            rec = json.loads(file.read_text())
            if rec["status"] == "complete":
                records.append(rec)
        _result(summarize(records), path)
    finally:
        os.close(fd)


def _summarize(rows):
    stats = {k: summarize_seeds([r[k] for r in rows]) for k in (
        "train_tokens", "wall_s", "overall_bpb", "token_nll", "ppl", "max_norm_weight", "n_refreshes",
        "peak_gpu_vram_gb", "forward_backward_flops", "probe_flops", "qr_flops", "ns_flops",
        "optimizer_flops", "total_flops")}
    stats["per_domain_bpb"] = {d: summarize_seeds([r["per_domain_bpb"][d] for r in rows])
                               for d in DOMAIN_MIX_SPEC}
    stats["optimizer_memory_bytes"] = {k: summarize_seeds([r["optimizer_memory_bytes"][k] for r in rows])
                                       for k in MEMORY}
    return stats


def _matched(runs, axis):
    # Pair by seed and use only budgets supported by *every* measured curve.
    seeds = sorted(set.intersection(*(set(group) for group in runs.values())))
    curves = [group[s]["history"] for group in runs.values() for s in seeds]
    if not curves:
        return dict(seeds=[], points=[])
    low, high = max(c[0][axis] for c in curves), min(c[-1][axis] for c in curves)
    points = []
    if low <= high:
        for budget in sorted({low, high, *(low + (high - low) * i / 4 for i in range(1, 4))}):
            scores = {name: summarize_seeds([match_learning_frontier(group[s]["history"], axis,
                                                                      budget, "overall_bpb") for s in seeds])
                      for name, group in runs.items()}
            points.append({axis: budget, "overall_bpb": scores})
    return dict(seeds=seeds, points=points)


def _summary(records):
    runs, conditions = {}, {}
    first = records[0]["config"]
    for rec in records:
        cfg = rec["config"]
        if any(cfg[k] != first[k] for k in ("model", "data_dir", "tokens", "seq_len", "batch_size",
                                              "grad_accum", "bf16", "train_weights")):
            raise ValueError("incompatible scaling runs; use separate output directories")
        runs.setdefault(cfg["condition"], {})[cfg["seed"]] = rec
    for name, group in runs.items():
        rows = list(group.values())
        config = rows[0]["config"]
        if any(r["config"] != dict(config, seed=r["config"]["seed"]) for r in rows):
            raise ValueError(f"settings differ across seeds for {name}")
        history = [_summarize(step) for step in zip(*(r["history"] for r in rows), strict=True)]
        conditions[name] = dict(history[-1], history=history, seeds=sorted(group),
                                hidden_lr=config["hidden_lr"], aux_lr=config["aux_lr"],
                                throughput_tok_s=summarize_seeds([r["throughput_tok_s"] for r in rows]))
    return dict(preset=first["preset"], conditions=conditions, matched_flops=_matched(runs, "total_flops"),
                matched_wall_s=_matched(runs, "wall_s"))


def _run(path, cfg, train, val, device):
    torch.manual_seed(cfg["seed"])
    model = ModernTransformer(MuPConfig(**cfg["model"])).to(device)
    opt, groups = audit._optimizer(model, cfg)
    per_step = cfg["batch_size"] * cfg["grad_accum"] * cfg["seq_len"]
    targets = [math.ceil(i * cfg["tokens"] / 5) for i in range(1, 6)]
    due = {math.ceil(t / per_step): t for t in targets}
    rec = _fit(model, opt, cfg, train, val, due, path=path)
    _result(dict(rec, groups=groups), path)


def main(argv=None):
    args = parse_args(argv)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    rates, val = _locked_rates(args), _validation(args)
    for preset in args.presets:
        directory = args.out_dir / preset
        tokens = args.tokens or BUDGETS[preset]
        for seed in args.seeds:
            train = None
            for condition in args.optimizers:
                cfg = _config(args, preset, seed, condition, tokens, rates[condition.split("_")[0]])
                path = directory / f"{condition}_s{seed}.json"
                if _cached(path, cfg):
                    continue
                if train is None:
                    train = audit._BudgetMix(args.data_dir, seed, args.seq_len, tokens,
                                             cfg["batch_size"] * cfg["grad_accum"])
                print(f"[RUN] {preset}/{path.stem}", flush=True)
                _run(path, cfg, train, val, device)
                if device.type == "cuda":
                    audit._trim_ram()
        _publish_summary(directory, "*_s*.json", args.out_dir / f"summary_{preset}.json", _summary)


if __name__ == "__main__":
    main()
