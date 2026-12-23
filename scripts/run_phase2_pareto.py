"""Sweep Phase 2 peak LRs from common Phase 1 checkpoints.

Match each Viveka endpoint on the same base and seed, interpolating baseline
costs only inside their measured shift-BPB ranges. Keep all raw evaluations.
"""

import argparse
import json
import math
import os
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("MALLOC_ARENA_MAX", "2")

import torch

from viveka.data_mix import DOMAIN_MIX_SPEC, MixedTokenDataset, SingleDomainTokenDataset
from viveka.metrics import optimizer_memory_bytes, summarize_seeds
from viveka.model_mup import LADDER_PRESETS, ModernTransformer
from viveka.sweeps import build_optimizer, match_learning_frontier
from viveka.trainer import _result

if not __package__:
    import run_pretrain_ladder as ladder
else:
    from scripts import run_pretrain_ladder as ladder


LADDER_DIR = Path("results/phase5_pretrain_ladder")
BASELINES = ("adamw", "muon", "soap")
SEQ_LEN = 512
COSTS = ("old_4domain_bpb", "old_4domain_kl", "overall_5domain_bpb")
METRICS = ("shift_bpb", "bio_bpb", *COSTS, "throughput_tok_s", "peak_gpu_vram_bytes",
           "refresh_count", "probe_wall_time_s")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preset", choices=LADDER_PRESETS, default="scale_50m")
    p.add_argument("--base-dir", type=Path, help="Phase 1 checkpoint directory (default: ladder/<preset>)")
    p.add_argument("--out-dir", type=Path, help="Default: ladder/<preset>_p2_pareto")
    p.add_argument("--data-dir", type=Path, default=Path("data/pretrain_mix_250m"))
    p.add_argument("--lr-config", type=Path, default=Path("results/phase2a_mup_sweep/lr_config_mup_proxy25m.json"))
    p.add_argument("--bases", nargs="+", choices=("muon", "viveka"), default=["muon", "viveka"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--shift-domain", choices=DOMAIN_MIX_SPEC, default="bio")
    p.add_argument("--shift-tokens", type=int, default=15_000_000)
    p.add_argument("--baseline-lr-mults", nargs="+", type=float, default=[.01, .03, .1, .3])
    p.add_argument("--viveka-mus", nargs="+", type=float, default=[.3, 1., 3., 10.])
    p.add_argument("--viveka-lr-mults", nargs="+", type=float, default=[.3, 1.])
    p.add_argument("--batch-size", type=int)
    p.add_argument("--grad-accum", type=int)
    p.add_argument("--weight-decay", type=float, default=.1)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--no-interference", dest="interference", action="store_false")
    p.add_argument("--rebuild-missing-bases", action="store_true",
                   help="Reproduce deleted ladder checkpoints under OUT_DIR/bases (extra Phase 1 training)")
    p.add_argument("--base-tokens", type=int, default=100_000_000, help="Only for rebuilding Phase 1")
    args = p.parse_args(argv)
    args.base_dir = args.base_dir or LADDER_DIR / args.preset
    args.out_dir = args.out_dir or LADDER_DIR / f"{args.preset}_p2_pareto"
    if args.batch_size is None:
        args.batch_size = 4 if args.preset in ("scale_350m", "scale_500m") else 8
    if min(args.shift_tokens, args.base_tokens, args.batch_size) < 1:
        p.error("token budgets and batch size must be positive")
    if args.grad_accum is None:
        args.grad_accum = max(1, 64 // args.batch_size)
    if args.grad_accum < 1 or len(set(args.seeds)) != len(args.seeds):
        p.error("need positive grad accumulation and distinct seeds")
    if not all(0 < x < math.inf for x in args.baseline_lr_mults + args.viveka_lr_mults):
        p.error("LR multipliers must be positive and finite")
    if not all(0 <= x < math.inf for x in args.viveka_mus):
        p.error("mu must be nonnegative and finite")
    return args


def sweep_grid(args, lr_config):
    """Key by both LR multiplier and μ so adding seeds/grid points is resumable."""
    grid = {}
    for name in (*BASELINES, "viveka"):
        spec = lr_config[name]
        if not isinstance(spec, dict):
            spec = {"lr": spec}
        mults = args.viveka_lr_mults if name == "viveka" else args.baseline_lr_mults
        for mu in args.viveka_mus if name == "viveka" else [None]:
            for mult in mults:
                key = name + (f"_mu{mu:g}" if mu is not None else "") + f"_lr{mult:g}"
                if key in grid:
                    raise ValueError(f"duplicate sweep key: {key}")
                grid[key] = dict(optimizer=name, mu=mu, lr_mult=mult, lr=mult * float(spec["lr"]),
                                 aux_lr_ratio=float(spec.get("aux_lr_ratio", 1.)))
    return grid


def final_metrics(final, shift_domain):
    domains = final["per_domain"]
    old = [domains[d] for d in DOMAIN_MIX_SPEC if d != shift_domain]
    return dict(shift_bpb=domains[shift_domain]["bpb"], bio_bpb=domains["bio"]["bpb"],
                old_4domain_bpb=sum(d["bpb"] for d in old) / len(old),
                old_4domain_kl=sum(d["kl"] for d in old) / len(old),
                overall_5domain_bpb=final["overall_bpb"])


def cached_run(path, config):
    try:
        rec = json.loads(path.read_text())
        if rec["config"] != config or not all(math.isfinite(rec[k]) for k in (*METRICS, "train_token_nll")):
            return None
        final = rec["history"][-1]
        if final["step"] != config["steps"] or final["train_tokens"] != rec["train_tokens"]:
            return None
        if config["interference"] and "final_phase2" not in rec["cross_domain_interference"]:
            return None
        if any(rec[k] != v for k, v in final_metrics(final, config["shift_domain"]).items()):
            return None
        mem = rec["optimizer_memory_bytes"]
        if mem["by_key_bytes"] and mem["total_state_bytes"] == mem["cpu_state_bytes"] + mem["gpu_state_bytes"]:
            return rec
    except (FileNotFoundError, ValueError, KeyError, IndexError, TypeError):
        return None


def matched_costs(targets, baseline_runs):
    """Paired costs at each seed's *own* Viveka shift BPB; never extrapolate."""
    pairs, outside = [], []
    for target in targets:
        seed, x = target["config"]["seed"], target["shift_bpb"]
        curve = [r for r in baseline_runs if r["config"]["seed"] == seed]
        xs = [r["shift_bpb"] for r in curve]
        if not xs or not min(xs) <= x <= max(xs):
            outside.append(seed)
            continue
        costs = {k: match_learning_frontier(curve, "shift_bpb", x, k) for k in COSTS}
        pairs.append(dict(seed=seed, shift_bpb=x, interpolated=x not in xs, baseline=costs,
                          viveka={k: target[k] for k in COSTS}))
    return dict(n_seeds=len(pairs), outside_range_seeds=outside, pairs=pairs,
                baseline_minus_viveka={
                    k: summarize_seeds([p["baseline"][k] - p["viveka"][k] for p in pairs])
                    for k in COSTS
                } if pairs else None)


def _optimizer(model, name, lr, aux_ratio, weight_decay, *, mu=None, v_floor=.5):
    extra = {}
    if name == "viveka":
        extra = dict(mu=mu, v_floor=v_floor, scale_mode="mean", probe_amp="bf16",
                     probe_rows=8, probe_len=128, probe_ctx_len=16, probe_batch_size=4,
                     tau_mem=.05, refresh_geo_tol=.05)
    return build_optimizer(name, model, lr=lr, aux_lr_ratio=aux_ratio, weight_decay=weight_decay,
                           mup=True, **extra)


def _base_config(args, base, seed, spec):
    return dict(preset=args.preset, optimizer=base, seed=seed, lr_spec=spec, data_dir=str(args.data_dir),
                shift_domain=args.shift_domain, base_tokens=args.base_tokens, weight_decay=args.weight_decay,
                batch_size=args.batch_size, grad_accum=args.grad_accum)


def _rebuild_base(path, args, cfg, base, spec, train_kwargs, val_ds):
    """The ladder unlinks its temporary checkpoints. Keep rebuilds separate from historical results."""
    seed = train_kwargs["seed"]
    config = _base_config(args, base, seed, spec)
    if not isinstance(spec, dict):
        spec = {"lr": spec}
    steps = max(1, args.base_tokens // (SEQ_LEN * args.batch_size * args.grad_accum))
    print(f"[REBUILD P1] {base} seed={seed} steps={steps} -> {path}")
    weights = {d: s["weight"] for d, s in DOMAIN_MIX_SPEC.items() if d != args.shift_domain}
    train_ds = MixedTokenDataset(args.data_dir, seq_len=SEQ_LEN, seed=seed, weights=weights)
    torch.manual_seed(seed)
    model = ModernTransformer(cfg).to(train_kwargs["device"])
    opt = _optimizer(model, base, float(spec["lr"]), float(spec.get("aux_lr_ratio", 1.)),
                     args.weight_decay, mu=.05, v_floor=float(spec.get("v_floor_phase1", .1)))
    if base == "viveka" and spec.get("ungated_aux_phase1"):
        for group in opt.param_groups:
            if group["kind"] != "hidden_2d":
                group["mu"] = 0.
    rec = ladder._run_phase(model, opt, train_ds, val_ds, phase=1, total_steps=steps,
                            eval_every=max(1, steps // 5), warmup_steps=max(10, steps // 10), **train_kwargs)
    rec.update(optimizer_memory_bytes=optimizer_memory_bytes(opt), config=config)
    _result(rec, path.with_suffix(".json"))
    tmp = path.with_suffix(".tmp")
    torch.save(model.state_dict(), tmp)
    tmp.replace(path)


def _run_shift(path, cfg, config, checkpoint, train_kwargs, shift_ds, val_ds):
    sd = torch.load(checkpoint, map_location="cpu", weights_only=True)
    ref_model = ModernTransformer(cfg)
    ref_model.load_state_dict(sd)
    ref_model.to(train_kwargs["device"]).eval().requires_grad_(False)
    model = ModernTransformer(cfg)
    model.load_state_dict(sd)
    model.to(train_kwargs["device"])
    del sd
    opt = _optimizer(model, config["optimizer"], config["lr"], config["aux_lr_ratio"],
                     config["weight_decay"], mu=config["mu"])
    steps = config["steps"]
    rec = ladder._run_phase(model, opt, shift_ds, val_ds, phase=2, total_steps=steps,
                            eval_every=max(1, steps // 3), warmup_steps=max(5, steps // 10),
                            ref_model=ref_model, **train_kwargs)
    rec.update(config=config, optimizer_memory_bytes=optimizer_memory_bytes(opt),
               **final_metrics(rec["history"][-1], config["shift_domain"]))
    return _result(rec, path)


def main(argv=None):
    args = parse_args(argv)
    torch.set_float32_matmul_precision("high")
    cfg = replace(LADDER_PRESETS[args.preset], gradient_checkpointing=args.preset in ("scale_350m", "scale_500m"))
    lr_config = json.loads(args.lr_config.read_text())
    grid = sweep_grid(args, lr_config)
    steps = max(1, args.shift_tokens // (SEQ_LEN * args.batch_size * args.grad_accum))
    meta = args.base_dir / f"summary_{args.preset}.json"
    if meta.exists() and json.loads(meta.read_text())["shift_domain"] != args.shift_domain:
        raise ValueError(f"requested shift domain does not match the held-out domain in {meta}")
    val_ds = {d: SingleDomainTokenDataset(args.data_dir, d, seq_len=SEQ_LEN, split="val") for d in DOMAIN_MIX_SPEC}
    shift_ds = SingleDomainTokenDataset(args.data_dir, args.shift_domain, seq_len=SEQ_LEN, split="train")
    interference = None
    if args.interference:
        train = {d: SingleDomainTokenDataset(args.data_dir, d, seq_len=SEQ_LEN) for d in DOMAIN_MIX_SPEC}
        interference = ladder._fixed_domain_batches(val_ds), ladder._fixed_domain_batches(train)
    summary = dict(preset=args.preset, shift_domain=args.shift_domain, seeds=args.seeds,
                   phase2_from_base={}, matched_at_shift_bpb={})
    for base in args.bases:
        runs = {key: [] for key in grid}
        for seed in args.seeds:
            filename = f"{args.preset}_p1_{base}_s{seed}_ckpt.pt"
            checkpoint = args.base_dir / filename
            rebuilt = args.out_dir / "bases" / filename
            if not checkpoint.exists() and (args.rebuild_missing_bases or rebuilt.exists()):
                checkpoint = rebuilt
                if rebuilt.exists():
                    saved = json.loads(rebuilt.with_suffix(".json").read_text())
                    if saved["config"] != _base_config(args, base, seed, lr_config[base]):
                        raise ValueError(f"Phase 1 settings differ from {rebuilt}; use a separate --out-dir")
            train_kwargs = dict(batch_size=args.batch_size, grad_accum=args.grad_accum, bf16=True,
                                compile_model=False, device=torch.device(args.device), seed=seed,
                                interference_batches=interference, result_path=None)
            for key, settings in grid.items():
                path = args.out_dir / f"{args.preset}_p2_from_{base}_by_{key}_s{seed}.json"
                config = dict(**settings, preset=args.preset, base=base, seed=seed, checkpoint=str(checkpoint),
                              data_dir=str(args.data_dir), shift_domain=args.shift_domain, shift_tokens=args.shift_tokens,
                              steps=steps, weight_decay=args.weight_decay, batch_size=args.batch_size,
                              grad_accum=args.grad_accum, interference=args.interference)
                rec = cached_run(path, config)
                if rec is None:
                    if not checkpoint.is_file():
                        if not args.rebuild_missing_bases:
                            raise FileNotFoundError(f"{checkpoint}: restore it or pass --rebuild-missing-bases")
                        _rebuild_base(checkpoint, args, cfg, base, lr_config[base], train_kwargs, val_ds)
                        ladder._trim_ram()
                    rec = _run_shift(path, cfg, config, checkpoint, train_kwargs, shift_ds, val_ds)
                    ladder._trim_ram()
                    print(f"[DONE] {path.stem}: shift_bpb={rec['shift_bpb']:.5f} old_kl={rec['old_4domain_kl']:.5f}")
                else:
                    print(f"[SKIP cached] {path.stem}")
                runs[key].append(rec)

        points, matches = {}, {}
        curves = {name: [r for key, group in runs.items() if grid[key]["optimizer"] == name for r in group]
                  for name in BASELINES}
        for key, records in runs.items():
            metrics = {k: summarize_seeds([r[k] for r in records]) for k in METRICS}
            memory = {k: summarize_seeds([r["optimizer_memory_bytes"][k] for r in records])
                      for k in ("gpu_state_bytes", "cpu_state_bytes", "total_state_bytes")}
            points[key] = dict(**grid[key], n_seeds=len(records), **metrics,
                               optimizer_memory_bytes=memory,
                               retained_bpb=metrics["old_4domain_bpb"], retained_kl=metrics["old_4domain_kl"])
            if grid[key]["optimizer"] == "viveka":
                matches[key] = {name: matched_costs(records, curve) for name, curve in curves.items()}
        summary["phase2_from_base"][base] = points
        summary["matched_at_shift_bpb"][base] = matches
    path = args.out_dir / f"summary_{args.preset}_p2_pareto.json"
    _result(summary, path)
    print(f"Saved Pareto summary -> {path}")


if __name__ == "__main__":
    main()
