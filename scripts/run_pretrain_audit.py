"""Calibrate hidden/auxiliary peak LRs on four domains, then transfer to 50M.

MALLOC_ARENA_MAX=2 PYTHONPATH=src:. python scripts/run_pretrain_audit.py --stage all --device cuda:0

Bio is excluded from training and LR selection. Only the final 50M evaluation
and reversible interference branches see Bio. Use a separate output directory
for a different calibration protocol.
"""

import argparse
import json
import math
import os
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("MALLOC_ARENA_MAX", "2")

import numpy as np
import torch

from viveka.data_mix import DOMAIN_MIX_SPEC, MixedTokenDataset, SingleDomainTokenDataset
from viveka.mech_interp import analyze_domain_representations
from viveka.metrics import optimizer_memory_bytes, summarize_seeds
from viveka.model_mup import LADDER_PRESETS, ModernTransformer
from viveka.sweeps import build_optimizer
from viveka.theory_probes import measure_cross_domain_interference
from viveka.trainer import _result, run_pretrain_loop

if not __package__:
    from run_mech_interp import _validation
    from run_pretrain_ladder import _fixed_domain_batches, _trim_ram
else:
    from scripts.run_mech_interp import _validation
    from scripts.run_pretrain_ladder import _fixed_domain_batches, _trim_ram


BASE_WEIGHTS = {d: spec["weight"] for d, spec in DOMAIN_MIX_SPEC.items() if d != "bio"}
AUX_LRS = (.001, .003, .01)
HIDDEN_LRS = {name: (.001, .003, .01, .03) for name in ("adamw", "muon", "soap", "viveka")}
HIDDEN_LRS["muon"] = (.01, .03, .1)
CONDITIONS = ("adamw", "muon", "soap", "viveka_mu0", "viveka_vf0", "viveka_full")
LOCK = "lr_config_clean_proxy25m.json"
REP_METRICS = ("outlier_ratio", "position0_mass", "sequence_pr", "selectivity", "probe_accuracy")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=("proxy", "scale50m", "all"), default="all")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--data-dir", type=Path, default=Path("data/pretrain_mix_250m"))
    p.add_argument("--out-dir", type=Path, default=Path("results/phase5_pretrain_audit"))
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2], help="50M only; proxy always uses seed 0")
    p.add_argument("--proxy-tokens", type=int, default=20_000_000)
    p.add_argument("--scale-tokens", type=int, default=100_000_000)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--batch-size", type=int, help="default: 16 on proxy, 8 on 50M")
    p.add_argument("--grad-accum", type=int, help="default: 64 sequences per update")
    p.add_argument("--sequences-per-domain", type=int, default=20, help="full validation windows for ridge probes")
    args = p.parse_args(argv)
    if min(args.proxy_tokens, args.scale_tokens, args.seq_len) < 1 or any(
            x is not None and x < 1 for x in (args.batch_size, args.grad_accum)):
        p.error("token budgets, sequence length, batch size and accumulation must be positive")
    if args.sequences_per_domain < 5 or args.seq_len < 2:
        p.error("need at least five sequences per domain and two tokens per sequence")
    if len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
        p.error("seeds must be distinct and nonnegative")
    return args


class _BudgetMix(torch.utils.data.Dataset):
    """Shuffle whole windows, then mask the tail of the final accumulated update."""

    def __init__(self, data_dir, seed, seq_len, tokens, rows_per_step):
        self.mix = MixedTokenDataset(data_dir, seq_len=seq_len, seed=seed, weights=BASE_WEIGHTS)
        full = np.array([len(ds.tokens) // seq_len for ds in self.mix.datasets])
        indices = np.flatnonzero(self.mix.offsets < full[self.mix.domain_ids])
        n = math.ceil(tokens / seq_len)
        if len(indices) < n:
            raise ValueError("training shards do not contain enough complete four-domain windows")
        self.indices = indices[:n]
        self.tokens, self.seq_len = tokens, seq_len
        self.steps = math.ceil(n / rows_per_step)
        self.rows = self.steps * rows_per_step

    def __len__(self):
        return self.rows

    def __getitem__(self, i):
        if not 0 <= i < self.rows:
            raise IndexError(i)
        row = self.mix[self.indices[min(i, len(self.indices) - 1)]]
        # Position zero is context. Entirely masked rows keep the final update
        # from wrapping around to the beginning of the dataset during accumulation.
        end = 1 + max(0, self.tokens - i * self.seq_len)
        if end <= self.seq_len:
            row["attention_mask"][end:] = False
            row["labels"][end:] = -100
        return row


def _config(args, preset, seed, condition, hidden_lr, aux_lr):
    proxy = preset == "proxy_25m"
    bs = args.batch_size or (16 if proxy else 8)
    ga = args.grad_accum or max(1, 64 // bs)
    name = condition.split("_")[0]
    bf16 = torch.device(args.device).type == "cuda"
    extra = {}
    if name == "viveka":
        extra = dict(mu=0. if condition == "viveka_mu0" else .05,
                     v_floor=0. if condition == "viveka_vf0" else .1,
                     transport_v=True, refresh_geo_tol=.15, tau_mem=.05, scale_mode="mean",
                     probe_amp="bf16" if bf16 else "fp32", probe_rows=8, probe_batch_size=4,
                     probe_len=min(128, args.seq_len), probe_ctx_len=min(16, args.seq_len))
    return dict(preset=preset, model=asdict(LADDER_PRESETS[preset]), condition=condition, optimizer=name,
                seed=seed, hidden_lr=hidden_lr, aux_lr=aux_lr, aux_lr_ratio=aux_lr / hidden_lr,
                weight_decay=.1, independent_wd=True, ungated_aux=name == "viveka", opt_kwargs=extra,
                tokens=args.proxy_tokens if proxy else args.scale_tokens, batch_size=bs, grad_accum=ga,
                bf16=bf16, seq_len=args.seq_len, data_dir=str(args.data_dir.resolve()),
                train_weights=BASE_WEIGHTS, sequences_per_domain=None if proxy else args.sequences_per_domain)


def _optimizer(model, cfg):
    # build_optimizer(mup=True) uses mup_param_groups(independent_wd=True).
    opt = build_optimizer(cfg["optimizer"], model, lr=cfg["hidden_lr"], aux_lr_ratio=cfg["aux_lr_ratio"],
                          weight_decay=cfg["weight_decay"], mup=True, **cfg["opt_kwargs"])
    groups = {}
    for g in opt.param_groups:
        kind = g["kind"]
        hidden = kind == "hidden_2d"
        if not hidden and cfg["ungated_aux"]:
            g["mu"] = 0.
        shrink = g["lr"] * g["weight_decay"]
        expected = 0. if kind == "norm" else cfg["weight_decay"] * (cfg["hidden_lr"] if hidden else cfg["aux_lr"])
        if not 0 <= shrink < 1 or not math.isclose(shrink, expected):
            raise ValueError(f"{kind}: unexpected peak lr * weight_decay = {shrink}")
        if not hidden and not math.isclose(g["lr"], cfg["aux_lr"]):
            raise ValueError(f"{kind}: unexpected auxiliary LR")
        groups[kind] = dict(lr=g["lr"], weight_decay=g["weight_decay"], lr_times_wd=shrink, mu=g.get("mu"))
    return opt, groups


def _diagnostics(model, opt, batches, device, bf16):
    eval_batches, step_batches, rep_batches, indices = batches
    interference = measure_cross_domain_interference(model, opt, eval_batches, step_batches,
                                                      device=device, bf16=bf16)
    # Each directed cell already uses the +/- step second difference. Keep
    # both directions, and also report the symmetric domain-pair matrix.
    cells, domains = interference["matrix"], interference["domains"]
    interference["I_definition"] = "mean of second_order_sym in both directions, in domains order (nats/token)"
    interference["I"] = [[.5 * (cells[a][b]["second_order_sym"] + cells[b][a]["second_order_sym"])
                          for b in domains] for a in domains]
    analysis = analyze_domain_representations(model, rep_batches, held_out="bio", return_neurons=False)
    analysis["window_indices"] = indices
    analysis["layer_mean"] = {
        scope: {key: math.fsum(row[scope][key] for row in analysis["layers"]) / len(analysis["layers"])
                for key in REP_METRICS} for scope in ("trained", "all")
    }
    return dict(cross_domain_interference=interference, mech_interp=analysis)


def _train(path, cfg, train, val, batches, device):
    torch.manual_seed(cfg["seed"])
    model = ModernTransformer(LADDER_PRESETS[cfg["preset"]]).to(device)
    opt, groups = _optimizer(model, cfg)
    try:
        rec = run_pretrain_loop(model, opt, train, val, total_steps=train.steps, eval_every=train.steps,
                                batch_size=cfg["batch_size"], grad_accum=cfg["grad_accum"],
                                warmup_steps=max(1, train.steps // 10), bf16=cfg["bf16"],
                                device=device, seed=cfg["seed"])
        final = rec["history"][-1]
        if rec["train_tokens"] != cfg["tokens"]:
            raise ValueError("scored training targets differ from the requested budget")
        if final["overall_bpb"] is None or rec["train_token_nll"] is None:
            raise FloatingPointError("nonfinite training or validation loss")
    except (RuntimeError, FloatingPointError) as exc:
        # Don't silently drop a candidate on OOM, a data error or a programming error.
        if not isinstance(exc, FloatingPointError) and "non-finite" not in str(exc):
            raise
        return _result(dict(config=cfg, groups=groups, status="diverged", error=str(exc)), path)

    opt.zero_grad(set_to_none=True)
    norms = {name: float(m.weight.detach().abs().max()) for name, m in model.named_modules()
             if isinstance(m, torch.nn.RMSNorm)}
    rec.update(config=cfg, groups=groups, status="complete", overall_bpb=final["overall_bpb"],
               per_domain_bpb={d: v["bpb"] for d, v in final["per_domain"].items()},
               optimizer_memory_bytes=optimizer_memory_bytes(opt), max_norm_weight=max(norms.values()),
               norm_max_abs=norms)
    if batches is not None:
        rec.update(_diagnostics(model, opt, batches, device, cfg["bf16"]))
        checkpoint = path.with_suffix(".pt")
        tmp = path.with_suffix(".pt.tmp")
        torch.save(model.state_dict(), tmp)
        tmp.replace(checkpoint)
        rec["checkpoint"] = checkpoint.name
    return _result(rec, path)


def _cached(path, cfg):
    try:
        rec = json.loads(path.read_text())
        if rec["config"] != cfg:
            raise ValueError(f"settings differ from {path}; choose a separate --out-dir")
        if rec["status"] == "diverged" and rec["error"]:
            return rec
        if rec["status"] != "complete" or rec["train_tokens"] != cfg["tokens"]:
            return None
        if not all(math.isfinite(rec[k]) for k in ("overall_bpb", "train_token_nll", "throughput_tok_s",
                                                    "refresh_count", "max_norm_weight")):
            return None
        domains = DOMAIN_MIX_SPEC if cfg["preset"] == "scale_50m" else BASE_WEIGHTS
        if not all(math.isfinite(rec["per_domain_bpb"][d]) for d in domains):
            return None
        if not rec["optimizer_memory_bytes"]["total_state_bytes"]:
            return None
        if cfg["preset"] == "scale_50m":
            if not path.with_suffix(".pt").is_file() or len(rec["mech_interp"]["layers"]) != cfg["model"]["n_layers"]:
                return None
            if not all(math.isfinite(rec["mech_interp"]["layer_mean"]["trained"][k]) for k in REP_METRICS):
                return None
            matrix = rec["cross_domain_interference"]["I"]
            if len(matrix) != len(domains) or any(
                    len(row) != len(domains) or not all(map(math.isfinite, row)) for row in matrix):
                return None
        return rec
    except (FileNotFoundError, json.JSONDecodeError, KeyError, TypeError):
        return None


def _run(args, cfg, train, val, batches=None):
    name = cfg["condition"]
    if batches is None:
        name += f"_h{cfg['hidden_lr']:g}_a{cfg['aux_lr']:g}"
    path = args.out_dir / cfg["preset"] / f"{name}_s{cfg['seed']}.json"
    rec = _cached(path, cfg)
    if rec is not None:
        print(f"[SKIP cached] {path.stem}", flush=True)
        return rec
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[RUN] {path.stem} hidden={cfg['hidden_lr']:g} aux={cfg['aux_lr']:g} steps={train.steps}", flush=True)
    try:
        rec = _train(path, cfg, train, val, batches, torch.device(args.device))
    finally:
        _trim_ram()
    if rec["status"] == "complete":
        print(f"[DONE] {path.stem}: bpb={rec['overall_bpb']:.6f} tok/s={rec['throughput_tok_s']:.0f} "
              f"refreshes={rec['refresh_count']} max_norm={rec['max_norm_weight']:.4f}", flush=True)
    else:
        print(f"[DIVERGED] {path.stem}: {rec['error']}", flush=True)
    return rec


def _proxy(args):
    val = {d: SingleDomainTokenDataset(args.data_dir, d, args.seq_len, split="val") for d in BASE_WEIGHTS}
    train = None
    locked, sweep = {}, {}
    for name, grid in HIDDEN_LRS.items():
        sweep[name] = []
        for h in grid:
            for a in AUX_LRS:
                cfg = _config(args, "proxy_25m", 0, name, h, a)
                if train is None:
                    train = _BudgetMix(args.data_dir, 0, args.seq_len, cfg["tokens"],
                                       cfg["batch_size"] * cfg["grad_accum"])
                rec = _run(args, cfg, train, val)
                sweep[name].append(dict(hidden_lr=h, aux_lr=a, aux_lr_ratio=a/h, status=rec["status"],
                                        val_bpb=rec.get("overall_bpb"), error=rec.get("error")))
        valid = [r for r in sweep[name] if r["status"] == "complete"]
        if not valid:
            raise RuntimeError(f"no finite proxy result for {name}")
        best = min(valid, key=lambda r: (r["val_bpb"], r["hidden_lr"], r["aux_lr"]))
        locked[name] = dict(lr=best["hidden_lr"], hidden_lr=best["hidden_lr"], aux_lr=best["aux_lr"],
                            aux_lr_ratio=best["aux_lr_ratio"], val_bpb=best["val_bpb"])
    _result(sweep, args.out_dir / "summary_proxy_25m.json")
    lock = args.out_dir / LOCK
    if lock.exists() and json.loads(lock.read_text()) != locked:
        raise ValueError(f"refusing to change locked rates in {lock}; choose a separate --out-dir")
    _result(locked, lock)
    print(f"Locked proxy rates: {lock}", flush=True)


def _scale(args):
    lock = args.out_dir / LOCK
    if not lock.exists():
        raise FileNotFoundError(f"run --stage proxy first to produce {lock}")
    rates = json.loads(lock.read_text())
    for name, grid in HIDDEN_LRS.items():
        spec = rates[name]
        if spec["hidden_lr"] not in grid or spec["aux_lr"] not in AUX_LRS or not math.isclose(
                spec["aux_lr_ratio"], spec["aux_lr"] / spec["hidden_lr"]):
            raise ValueError(f"invalid clean LR pair for {name} in {lock}")
    val = {d: SingleDomainTokenDataset(args.data_dir, d, args.seq_len, split="val") for d in DOMAIN_MIX_SPEC}
    domain_train = {d: SingleDomainTokenDataset(args.data_dir, d, args.seq_len) for d in DOMAIN_MIX_SPEC}
    rep_args = argparse.Namespace(**vars(args))
    rep_args.batch_size = args.batch_size or 4
    batches = (_fixed_domain_batches(val), _fixed_domain_batches(domain_train), *_validation(rep_args))
    runs = {name: [] for name in CONDITIONS}
    for seed in args.seeds:
        train = None
        for condition in CONDITIONS:
            pair = rates[condition.split("_")[0]]
            cfg = _config(args, "scale_50m", seed, condition, pair["hidden_lr"], pair["aux_lr"])
            if train is None:
                train = _BudgetMix(args.data_dir, seed, args.seq_len, cfg["tokens"],
                                   cfg["batch_size"] * cfg["grad_accum"])
            runs[condition].append(_run(args, cfg, train, val, batches))

    summary = {}
    for name, records in runs.items():
        failed = [r["config"]["seed"] for r in records if r["status"] != "complete"]
        if failed:
            summary[name] = dict(diverged_seeds=failed)
            continue
        metrics = {k: summarize_seeds([r[k] for r in records])
                   for k in ("overall_bpb", "throughput_tok_s", "refresh_count", "max_norm_weight")}
        metrics["per_domain_bpb"] = {d: summarize_seeds([r["per_domain_bpb"][d] for r in records]) for d in val}
        metrics["optimizer_memory_bytes"] = summarize_seeds(
            [r["optimizer_memory_bytes"]["total_state_bytes"] for r in records])
        metrics["mean_offdiag_second_order_sym"] = summarize_seeds(
            [r["cross_domain_interference"]["summary"]["mean_offdiag_second_order_sym"] for r in records])
        metrics["mech_interp"] = {k: summarize_seeds([r["mech_interp"]["layer_mean"]["trained"][k]
                                                      for r in records]) for k in REP_METRICS}
        summary[name] = metrics
    _result(dict(seeds=args.seeds, rates=rates, conditions=summary), args.out_dir / "summary_scale_50m.json")
    if any("diverged_seeds" in row for row in summary.values()):
        raise RuntimeError("incomplete comparison: see diverged_seeds in summary_scale_50m.json")


def main(argv=None):
    args = parse_args(argv)
    if torch.device(args.device).type == "cuda":
        torch.set_float32_matmul_precision("high")
    if args.stage in ("proxy", "all"):
        _proxy(args)
    if args.stage in ("scale50m", "all"):
        _scale(args)


if __name__ == "__main__":
    main()
