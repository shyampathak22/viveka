"""Gate vs. variance-floor ablation on the 50M-token PubMed continual domain shift.

Tests whether the Wiener gate (mu) vs. the variance floor (v_floor / alpha) drives
Viveka's old-domain KL reduction and 5-domain pooled bpb improvement starting from
the saved 1B-token SOAP and Viveka checkpoints (~13 min total on 1 GPU).
"""

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

import torch

from scripts import run_option_b1_continual_pretrain as b1
from scripts import run_option_b2_flop_scaling as scaling
from scripts import run_pretrain_audit as audit
from viveka.data_mix import SingleDomainTokenDataset
from viveka.model_mup import LADDER_PRESETS, ModernTransformer


# (tag_suffix, hidden_lr, aux_lr, mu, v_floor)
ABLATIONS = (
    # Pooled-bpb headline operating point (0.0003, 0.001, mu=10, alpha=0.1)
    ("lr3e-4_aux1e-3_mu0_a0.1",   3e-4, 1e-3, 0.0,  0.1),
    ("lr3e-4_aux1e-3_mu10_a0",    3e-4, 1e-3, 10.0, 0.0),
    # Matched-Bio SOAP example operating point (0.001, 0.003, mu=1, alpha=0.1)
    ("lr1e-3_aux3e-3_mu0_a0.1",   1e-3, 3e-3, 0.0,  0.1),
    ("lr1e-3_aux3e-3_mu1_a0",     1e-3, 3e-3, 1.0,  0.0),
)

MU0_FRONTIER_EXTRA = (
    ("lr1e-4_aux3e-4_mu0_a0.1",   1e-4, 3e-4, 0.0,  0.1),
    ("lr3e-5_aux1e-4_mu0_a0.1",   3e-5, 1e-4, 0.0,  0.1),
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-dir", type=Path, default=Path("results/option_b1_continual_pretrain"))
    p.add_argument("--data-dir", type=Path, default=Path("data/pretrain_mix_1200m"))
    p.add_argument("--out-dir", type=Path, default=Path("results/option_b1_continual_pretrain/shift_ablations_50m"))
    p.add_argument("--phase2-tokens", type=int, default=50_000_000)
    p.add_argument("--bases", nargs="+", default=["soap", "viveka"])
    p.add_argument("--with-mu0-frontier", action="store_true",
                   help="Also evaluate lower-LR mu=0 points to bracket full Viveka's Bio bpb")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()

    torch.set_float32_matmul_precision("high")
    device = torch.device(args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    b1_args = b1.parse_args([
        "--data-dir", str(args.data_dir),
        "--out-dir", str(args.base_dir),
        "--phase2-tokens", str(args.phase2_tokens),
        "--device", args.device,
    ])
    val = scaling._validation(b1_args)
    bio = SingleDomainTokenDataset(b1_args.data_dir, "bio", b1_args.seq_len, split="train")
    targets = [math.ceil(i * b1_args.phase2_tokens / 4) for i in range(1, 5)]

    summary = {}
    for base in args.bases:
        rec_path, ckpt_path = b1._base_paths(b1_args, base, args.seed)
        digest = b1._digest(ckpt_path)
        ref = ModernTransformer(LADDER_PRESETS[b1.PRESET])
        ref.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
        ref.to(device).eval().requires_grad_(False)
        base_summary = {}

        # Copy the already-completed full runs into summary for side-by-side comparison.
        for full_tag in ("viveka_mu10_h0.0003_a0.001", "viveka_mu1_h0.001_a0.003"):
            fp = args.base_dir / f"phase2_from_{base}_by_{full_tag}_s{args.seed}.json"
            if fp.is_file():
                d = json.loads(fp.read_text())
                base_summary[full_tag] = dict(
                    bio_bpb=d["bio_bpb"], old_4domain_kl=d["old_4domain_kl"],
                    overall_5domain_bpb=d["overall_5domain_bpb"],
                )

        train = None
        grid = ABLATIONS + (MU0_FRONTIER_EXTRA if args.with_mu0_frontier else ())
        for tag, hlr, alr, mu, vf in grid:
            setting = f"viveka_{tag}"
            cfg = b1._shift_config(b1_args, base, args.seed, digest, setting, "viveka", mu,
                                   dict(hidden_lr=hlr, aux_lr=alr))
            cfg["opt_kwargs"]["v_floor"] = vf
            out_path = args.out_dir / f"ablation_from_{base}_by_{setting}_s{args.seed}.json"
            if not scaling._cached(out_path, cfg):
                if train is None:
                    train, due = b1._intervals(bio, targets, cfg["batch_size"] * cfg["grad_accum"])
                    due[0] = 0
                print(f"[RUN] {out_path.stem}", flush=True)
                b1._train_shift(out_path, cfg, ref, train, val, due, device)
                if device.type == "cuda":
                    audit._trim_ram()
            d = json.loads(out_path.read_text())
            assert d["train_tokens"] == args.phase2_tokens, f"Token budget mismatch: {d['train_tokens']} != {args.phase2_tokens}"
            base_summary[setting] = dict(
                bio_bpb=d["bio_bpb"], old_4domain_kl=d["old_4domain_kl"],
                overall_5domain_bpb=d["overall_5domain_bpb"],
            )
            print(f"  [{base}] {setting:32s} | Bio={d['bio_bpb']:.4f} | old_KL={d['old_4domain_kl']:.4f} | 5dom_bpb={d['overall_5domain_bpb']:.4f}", flush=True)
        summary[base] = base_summary

    (args.out_dir / "summary_shift_ablations.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("Saved:", args.out_dir / "summary_shift_ablations.json", flush=True)


if __name__ == "__main__":
    main()
