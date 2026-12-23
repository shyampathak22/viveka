"""Run dense 7-point log-spaced μP calibration LR sweeps on proxy_25m."""

import argparse
import gc
import json
import time
from pathlib import Path

import torch

from viveka.data_mix import DOMAIN_MIX_SPEC, MixedTokenDataset, SingleDomainTokenDataset
from viveka.model_mup import LADDER_PRESETS, ModernTransformer
from viveka.sweeps import build_optimizer, log_lr_grid
from viveka.trainer import run_pretrain_loop

# Wide 7-point logarithmic brackets covering 3 orders of magnitude per optimizer.
DEFAULT_GRIDS = {
    "adamw": (1e-4, 3e-2, 7),
    "muon": (1e-3, 3e-1, 7),
    "soap": (1e-4, 3e-2, 7),
    "viveka": (1e-4, 3e-2, 7),
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("data/pretrain_mix_250m"))
    p.add_argument("--out-dir", type=Path, default=Path("results/phase2a_mup_sweep"))
    p.add_argument("--preset", type=str, default="proxy_25m", choices=list(LADDER_PRESETS))
    p.add_argument("--optimizers", nargs="+", default=["adamw", "muon", "soap", "viveka"])
    p.add_argument("--aux-lr-ratios", nargs="+", type=float, default=[1.0])
    p.add_argument("--tokens", type=int, default=20_000_000)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--viveka-mu", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--n-points", type=int, default=7)
    args = p.parse_args()

    torch.set_float32_matmul_precision("high")
    device = torch.device(args.device)
    cfg = LADDER_PRESETS[args.preset]
    seq_len = 512
    tokens_per_step = args.batch_size * args.grad_accum * seq_len
    total_steps = max(1, args.tokens // tokens_per_step)
    warmup_steps = max(10, total_steps // 10)
    eval_every = max(1, total_steps // 4)

    train_ds = MixedTokenDataset(args.data_dir, seq_len=seq_len, seed=args.seed)
    val_ds = {d: SingleDomainTokenDataset(args.data_dir, d, seq_len=seq_len, split="val") for d in DOMAIN_MIX_SPEC}
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print(f"μP Proxy Sweep: preset={args.preset} total_steps={total_steps} "
          f"({total_steps * tokens_per_step:,} tok, bs={args.batch_size}x{args.grad_accum}) on {device}")

    summary = {}
    for opt_name in args.optimizers:
        lo, hi, default_n = DEFAULT_GRIDS[opt_name]
        lrs = log_lr_grid(lo, hi, args.n_points or default_n)
        records = []
        for aux_ratio in args.aux_lr_ratios:
            for lr in lrs:
                tag = f"{args.preset}_{opt_name}_lr{lr:.3g}_aux{aux_ratio:.2g}_s{args.seed}"
                out_path = args.out_dir / f"{tag}.json"
                if out_path.exists():
                    data = json.loads(out_path.read_text())
                    final = data["history"][-1]
                    print(f"  [SKIP cached] {tag}: val_bpb={final['overall_bpb']:.4f}")
                    records.append(dict(split="val", lr=lr, aux_lr_ratio=aux_ratio,
                                        val_bpb=final["overall_bpb"], file=str(out_path)))
                    continue
                gc.collect()
                torch.cuda.empty_cache()
                torch.manual_seed(args.seed)
                model = ModernTransformer(cfg).to(device)
                extra = {}
                if opt_name == "viveka":
                    extra = dict(mu=args.viveka_mu, v_floor=0.5, scale_mode="mean",
                                 probe_amp="bf16", probe_rows=8, probe_len=128,
                                 probe_ctx_len=16, probe_batch_size=4,
                                 tau_mem=0.05, refresh_geo_tol=0.05)
                opt = build_optimizer(opt_name, model, lr=lr, aux_lr_ratio=aux_ratio,
                                      weight_decay=args.weight_decay, mup=True, **extra)
                t0 = time.perf_counter()
                try:
                    res = run_pretrain_loop(
                        model, opt, train_ds, val_ds,
                        total_steps=total_steps, batch_size=args.batch_size,
                        grad_accum=args.grad_accum, eval_every=eval_every,
                        warmup_steps=warmup_steps, bf16=True, compile_model=False,
                        device=device, seed=args.seed, result_path=out_path,
                    )
                    final = res["history"][-1]
                    val_bpb = final["overall_bpb"]
                    dt = time.perf_counter() - t0
                    print(f"  [DONE {dt:5.1f}s] {tag}: val_bpb={val_bpb:.4f} "
                          f"(tok/s={res['throughput_tok_s']:.0f}, vram={res['peak_gpu_vram_bytes']/1e9:.2f}GB, "
                          f"refreshes={res['refresh_count']})")
                    records.append(dict(split="val", lr=lr, aux_lr_ratio=aux_ratio,
                                        val_bpb=val_bpb, throughput=res["throughput_tok_s"],
                                        vram_gb=res["peak_gpu_vram_bytes"] / 1e9,
                                        per_domain={d: m["bpb"] for d, m in final["per_domain"].items()}))
                except Exception as e:
                    print(f"  [DIVERGED/ERR] {tag}: {type(e).__name__}: {e}")
                    records.append(dict(split="val", lr=lr, aux_lr_ratio=aux_ratio,
                                        val_bpb=None, error=str(e)))
                finally:
                    del model, opt
                    gc.collect()
                    torch.cuda.empty_cache()
        valid = [r for r in records if r["val_bpb"] is not None]
        best = min(valid, key=lambda r: (r["val_bpb"], r["lr"])) if valid else None
        summary[opt_name] = dict(best=best, records=records)
        if best:
            print(f"  >>> BEST {opt_name}: lr={best['lr']} aux={best['aux_lr_ratio']} val_bpb={best['val_bpb']:.4f}")

    (args.out_dir / f"summary_{args.preset}_s{args.seed}.json").write_text(json.dumps(summary, indent=2))
    print("Saved sweep summary!")


if __name__ == "__main__":
    main()
