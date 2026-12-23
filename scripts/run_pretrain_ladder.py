"""Phase 5A: Zero-shot μP pretraining scaling ladder & continual domain-shift pretraining.

Takes the locked optimal μP LRs tuned on proxy_25m (no per-scale retuning!) and:
  1. Trains ModernTransformer across scales (scale_50m -> scale_150m -> scale_350m / scale_500m)
     on the 5-domain modern mix (or 4-domain base for continual domain shift).
  2. Evaluates per-domain bpb (web, code, math, bio, books), overall bpb, peak VRAM,
     throughput (tok/s), and Viveka refresh telemetry.
  3. Runs continual domain-shift pretraining from saved base checkpoints (e.g. 4-domain base
     -> held-out bio/math/code domain) measuring exact per-domain bpb AND exact full-vocab KL
     across ALL 5 domains!
"""

import argparse
import ctypes
import gc
import json
import math
import time
from pathlib import Path

_LIBC = None
try:
    _LIBC = ctypes.CDLL("libc.so.6")
except OSError:
    pass


def _trim_ram():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if _LIBC is not None:
        _LIBC.malloc_trim(0)

import torch

from viveka.data_mix import DOMAIN_MIX_SPEC, MixedTokenDataset, SingleDomainTokenDataset
from viveka.model_mup import LADDER_PRESETS, ModernTransformer
from viveka.metrics import summarize_seeds
from viveka.sweeps import build_optimizer
from viveka.theory_probes import measure_cross_domain_interference
from viveka.trainer import _result, _sync, run_pretrain_loop


def _fixed_domain_batches(datasets):
    """Four fixed one-sequence, 64-target batches spread across each domain shard."""
    result = {}
    for domain, dataset in datasets.items():
        n = min(4, len(dataset))
        result[domain] = [{k: v[:65].unsqueeze(0) for k, v in dataset[i * len(dataset) // n].items()}
                          for i in range(n)]
    return result


def _run_phase(model, optimizer, train_ds, val_ds, *, phase, interference_batches, result_path, **kwargs):
    if interference_batches is None:
        return run_pretrain_loop(model, optimizer, train_ds, val_ds, result_path=result_path, **kwargs)

    total = kwargs["total_steps"]
    checkpoints = {f"final_phase{phase}": total}
    if phase == 1:
        checkpoints.update(early_phase1=math.ceil(total / 10), mid_phase1=math.ceil(total / 2))
    due = set(checkpoints.values())
    measurements = {}
    step, measuring, probe_seconds = 0, False, 0.

    def after_update(opt, _args, _kwargs):
        nonlocal step, measuring, probe_seconds
        if measuring:  # counterfactual optimizer steps also dispatch this hook
            return
        step += 1
        if step not in due:
            return
        measuring = True
        _sync(kwargs["device"])
        start = time.perf_counter()
        try:
            matrix = measure_cross_domain_interference(model, opt, *interference_batches,
                                                       device=kwargs["device"], bf16=kwargs["bf16"])
            measurements[step] = dict(step=step, **matrix)
        finally:
            _sync(kwargs["device"])
            probe_seconds += time.perf_counter() - start
            measuring = False

    # Post-step, before scheduler.step(): measure with the LR that just trained the model.
    with optimizer.register_step_post_hook(after_update):
        res = run_pretrain_loop(model, optimizer, train_ds, val_ds, **kwargs)
    seconds = res["train_tokens"] / res["throughput_tok_s"]
    res["throughput_tok_s"] = res["train_tokens"] / (seconds - probe_seconds)
    res["interference_wall_time_s"] = probe_seconds
    res["cross_domain_interference"] = {label: measurements[s] for label, s in checkpoints.items()}
    return _result(res, result_path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("data/pretrain_mix_250m"))
    p.add_argument("--lr-config", type=Path, required=True,
                   help="JSON from proxy_25m μP sweep: {'adamw': {'lr': ..., 'aux_lr_ratio': ...}, ...}")
    p.add_argument("--preset", type=str, required=True, choices=list(LADDER_PRESETS))
    p.add_argument("--optimizers", nargs="+", default=["adamw", "muon", "soap", "viveka"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--base-tokens", type=int, default=100_000_000, help="Phase-1 base pretraining tokens")
    p.add_argument("--shift-domain", type=str, default="bio", choices=list(DOMAIN_MIX_SPEC),
                   help="Held-out domain for Phase-2 continual domain-shift pretraining (excluded from Phase-1 base)")
    p.add_argument("--shift-tokens", type=int, default=15_000_000, help="Phase-2 continual shift tokens (0 to skip)")
    p.add_argument("--shift-viveka-mus", nargs="+", type=float, default=[1.0, 3.0, 10.0])
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--grad-accum", type=int, default=None)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--viveka-pretrain-mu", type=float, default=0.05)
    p.add_argument("--compile", action="store_true")
    flag = p.add_mutually_exclusive_group()
    flag.add_argument("--measure-interference", dest="interference", action="store_true")
    flag.add_argument("--no-interference", dest="interference", action="store_false")
    p.set_defaults(interference=True)
    ckpt_flag = p.add_mutually_exclusive_group()
    ckpt_flag.add_argument("--keep-checkpoints", dest="keep_checkpoints", action="store_true")
    ckpt_flag.add_argument("--delete-checkpoints", dest="keep_checkpoints", action="store_false")
    p.set_defaults(keep_checkpoints=True)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--out-dir", type=Path, default=Path("results/phase5_pretrain_ladder"))
    args = p.parse_args()

    torch.set_float32_matmul_precision("high")
    device = torch.device(args.device)
    base_cfg = LADDER_PRESETS[args.preset]
    use_gc = args.preset in ("scale_350m", "scale_500m")
    cfg = type(base_cfg)(**{**base_cfg.__dict__, "gradient_checkpointing": use_gc})

    seq_len = 512
    bs = args.batch_size or (4 if use_gc else 8)
    ga = args.grad_accum or max(1, 64 // bs)  # fixed 32,768 tokens/step across all scales!
    tok_per_step = bs * ga * seq_len
    base_steps = max(1, args.base_tokens // tok_per_step)
    shift_steps = max(1, args.shift_tokens // tok_per_step) if args.shift_tokens > 0 else 0

    lr_cfg = json.loads(args.lr_config.read_text())
    out_dir = args.out_dir / args.preset
    out_dir.mkdir(parents=True, exist_ok=True)

    # Phase 1: 4-domain base mix (holding out shift_domain cleanly!) if shift_tokens > 0, else full 5-domain mix.
    if args.shift_tokens > 0:
        base_weights = {d: s["weight"] for d, s in DOMAIN_MIX_SPEC.items() if d != args.shift_domain}
    else:
        base_weights = None
    val_ds = {d: SingleDomainTokenDataset(args.data_dir, d, seq_len=seq_len, split="val") for d in DOMAIN_MIX_SPEC}
    shift_ds = SingleDomainTokenDataset(args.data_dir, args.shift_domain, seq_len=seq_len, split="train") if args.shift_tokens > 0 else None
    interference_batches = None
    if args.interference:
        domain_train = {d: SingleDomainTokenDataset(args.data_dir, d, seq_len=seq_len, split="train")
                        for d in DOMAIN_MIX_SPEC}
        interference_batches = _fixed_domain_batches(val_ds), _fixed_domain_batches(domain_train)

    print(f"Pretrain Ladder {args.preset} (gc={use_gc}, bs={bs}x{ga} = {tok_per_step:,} tok/step): "
          f"base={base_steps} steps ({base_steps*tok_per_step:,} tok), "
          f"shift({args.shift_domain})={shift_steps} steps ({shift_steps*tok_per_step:,} tok)")

    summary = {"preset": args.preset, "shift_domain": args.shift_domain, "phase1": {}, "phase2_from_base": {}}
    for opt_name in args.optimizers:
        spec = lr_cfg[opt_name]
        base_lr = float(spec["lr"] if isinstance(spec, dict) else spec)
        aux_ratio = float(spec.get("aux_lr_ratio", 1.0) if isinstance(spec, dict) else 1.0)

        p1_records = []
        for seed in args.seeds:
            tag = f"{args.preset}_p1_{opt_name}_s{seed}"
            out_path = out_dir / f"{tag}.json"
            ckpt_path = out_dir / f"{tag}_ckpt.pt"
            train_ds = MixedTokenDataset(args.data_dir, seq_len=seq_len, seed=seed, weights=base_weights)

            if out_path.exists() and (args.shift_tokens == 0 or ckpt_path.exists() or opt_name not in ("muon", "viveka")):
                res = json.loads(out_path.read_text())
                if not args.interference or "cross_domain_interference" in res:
                    print(f"  [SKIP P1] {tag}: overall_bpb={res['history'][-1]['overall_bpb']:.4f}")
                    p1_records.append(res)
                    continue

            gc.collect()
            torch.cuda.empty_cache()
            torch.manual_seed(seed)
            model = ModernTransformer(cfg).to(device)
            extra = {}
            if opt_name == "viveka":
                vf = float(spec.get("v_floor_phase1", 0.1) if isinstance(spec, dict) else 0.1)
                extra = dict(mu=args.viveka_pretrain_mu, v_floor=vf, scale_mode="mean",
                             probe_amp="bf16", probe_rows=8, probe_len=128, probe_ctx_len=16,
                             probe_batch_size=4, tau_mem=0.05, refresh_geo_tol=0.05)
            opt = build_optimizer(opt_name, model, lr=base_lr, aux_lr_ratio=aux_ratio,
                                  weight_decay=args.weight_decay, mup=True, **extra)
            if opt_name == "viveka" and isinstance(spec, dict) and spec.get("ungated_aux_phase1", False):
                for g in opt.param_groups:
                    if g.get("kind") != "hidden_2d":
                        g["mu"] = 0.0
            t0 = time.perf_counter()
            res = _run_phase(
                model, opt, train_ds, val_ds, phase=1, interference_batches=interference_batches,
                total_steps=base_steps, batch_size=bs, grad_accum=ga,
                eval_every=max(1, base_steps // 5), warmup_steps=max(10, base_steps // 10),
                bf16=True, compile_model=args.compile, device=device, seed=seed,
                result_path=out_path,
            )
            dt = time.perf_counter() - t0
            final = res["history"][-1]
            print(f"  [DONE P1 {dt:6.1f}s] {tag}: overall_bpb={final['overall_bpb']:.4f} "
                  f"(tok/s={res['throughput_tok_s']:.0f}, vram={res['peak_gpu_vram_bytes']/1e9:.2f}GB)")
            p1_records.append(res)
            # Keep only the dual-base checkpoints (muon & viveka) temporarily for Phase 2 continual shift!
            if args.shift_tokens > 0 and opt_name in ("muon", "viveka"):
                torch.save(model.state_dict(), ckpt_path)
            del model, opt
            _trim_ram()

        summary["phase1"][opt_name] = dict(
            lr=base_lr, aux_lr_ratio=aux_ratio, n_seeds=len(p1_records),
            overall_bpb=summarize_seeds([r["history"][-1]["overall_bpb"] for r in p1_records]),
            per_domain_bpb={
                d: summarize_seeds([r["history"][-1]["per_domain"][d]["bpb"] for r in p1_records])
                for d in DOMAIN_MIX_SPEC
            },
        )

    # Phase 2: Dual-Base Continual Domain-Shift Pretraining (from both Muon base & Viveka base!)
    if args.shift_tokens > 0:
        for base_opt in ("muon", "viveka"):
            if base_opt not in args.optimizers:
                continue
            summary["phase2_from_base"][base_opt] = {}
            p2_methods = [("adamw", None), ("muon", None), ("soap", None)] + [
                ("viveka", mu) for mu in args.shift_viveka_mus
            ]
            for p2_opt, mu_val in p2_methods:
                key = f"{p2_opt}_mu{mu_val:g}" if mu_val is not None else p2_opt
                spec = lr_cfg[p2_opt]
                # Phase-2 continual LR uses 0.3x pretrain peak LR (same factor for all optimizers)
                p2_lr = 0.3 * float(spec["lr"] if isinstance(spec, dict) else spec)
                aux_ratio = float(spec.get("aux_lr_ratio", 1.0) if isinstance(spec, dict) else 1.0)
                p2_recs = []
                for seed in args.seeds:
                    ckpt_path = out_dir / f"{args.preset}_p1_{base_opt}_s{seed}_ckpt.pt"
                    if not ckpt_path.exists():
                        continue
                    tag = f"{args.preset}_p2_from_{base_opt}_by_{key}_s{seed}"
                    out_path = out_dir / f"{tag}.json"
                    if out_path.exists():
                        res = json.loads(out_path.read_text())
                        if not args.interference or "cross_domain_interference" in res:
                            p2_recs.append(res)
                            continue

                    gc.collect()
                    torch.cuda.empty_cache()
                    sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
                    ref_model = ModernTransformer(cfg)
                    ref_model.load_state_dict(sd)
                    ref_model.to(device).eval().requires_grad_(False)
                    model = ModernTransformer(cfg)
                    model.load_state_dict(sd)
                    model.to(device)
                    extra = {}
                    if p2_opt == "viveka":
                        extra = dict(mu=mu_val, v_floor=0.5, scale_mode="mean",
                                     probe_amp="bf16", probe_rows=8, probe_len=128, probe_ctx_len=16,
                                     probe_batch_size=4, tau_mem=0.05, refresh_geo_tol=0.05)
                    opt = build_optimizer(p2_opt, model, lr=p2_lr, aux_lr_ratio=aux_ratio,
                                          weight_decay=args.weight_decay, mup=True, **extra)
                    t0 = time.perf_counter()
                    res = _run_phase(
                        model, opt, shift_ds, val_ds, phase=2, interference_batches=interference_batches,
                        total_steps=shift_steps, batch_size=bs, grad_accum=ga,
                        eval_every=max(1, shift_steps // 3), warmup_steps=max(5, shift_steps // 10),
                        bf16=True, compile_model=False, device=device, ref_model=ref_model,
                        seed=seed, result_path=out_path,
                    )
                    dt = time.perf_counter() - t0
                    final = res["history"][-1]
                    base_doms = [d for d in DOMAIN_MIX_SPEC if d != args.shift_domain]
                    ret_kl = sum(final["per_domain"][d]["kl"] for d in base_doms) / len(base_doms)
                    print(f"  [DONE P2 {dt:5.1f}s] {tag}: {args.shift_domain}_bpb={final['per_domain'][args.shift_domain]['bpb']:.4f} "
                          f"| retained_4dom_KL={ret_kl:.4f} (refreshes={res['refresh_count']})")
                    p2_recs.append(res)
                    del model, ref_model, opt, sd
                    _trim_ram()

                if p2_recs:
                    base_doms = [d for d in DOMAIN_MIX_SPEC if d != args.shift_domain]
                    summary["phase2_from_base"][base_opt][key] = dict(
                        lr=p2_lr, n_seeds=len(p2_recs),
                        shift_bpb=summarize_seeds([r["history"][-1]["per_domain"][args.shift_domain]["bpb"] for r in p2_recs]),
                        retained_kl=summarize_seeds([
                            sum(r["history"][-1]["per_domain"][d]["kl"] for d in base_doms) / len(base_doms)
                            for r in p2_recs
                        ]),
                        retained_bpb=summarize_seeds([
                            sum(r["history"][-1]["per_domain"][d]["bpb"] for d in base_doms) / len(base_doms)
                            for r in p2_recs
                        ]),
                    )
            if not args.keep_checkpoints:
                for seed in args.seeds:
                    ckpt_path = out_dir / f"{args.preset}_p1_{base_opt}_s{seed}_ckpt.pt"
                    ckpt_path.unlink(missing_ok=True)

    (out_dir / f"summary_{args.preset}.json").write_text(json.dumps(summary, indent=2))
    print(f"Saved ladder summary -> {out_dir / f'summary_{args.preset}.json'}")


if __name__ == "__main__":
    main()
