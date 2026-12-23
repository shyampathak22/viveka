"""Variance-floor component attribution: AdamW (alpha=0.1) & SOAP (alpha=0.1).

Directly isolates how much of Viveka's retention and pretraining benefit comes
from the tensor-RMS variance floor alone when transplanted into AdamW and SOAP:
  1. 50M-token PubMed continual domain shift (SOAP & Viveka 1B bases, full 3-LR grid
     matching SHIFT_LRS in run_option_b1_continual_pretrain.py) -> Pareto frontier.
  2. 100M-token 50M-parameter scratch-pretraining audit (Appendix B.2 Table 14,
     exact 3 paired seeds at the locked proxy-25M muP rates).
"""

import argparse
import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("MALLOC_ARENA_MAX", "2")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

import torch

from scripts import run_option_b1_continual_pretrain as b1
from scripts import run_option_b2_flop_scaling as scaling
from scripts import run_pretrain_audit as audit
from scripts.run_pretrain_ladder import _fixed_domain_batches, _trim_ram
from viveka.data_mix import SingleDomainTokenDataset
from viveka.metrics import summarize_seeds
from viveka.model_mup import LADDER_PRESETS, ModernTransformer


def run_pubmed_floor(args, device):
    out_dir = args.out_dir / "pubmed_50m"
    out_dir.mkdir(parents=True, exist_ok=True)
    b1_args = b1.parse_args([
        "--data-dir", str(args.data_dir_1b),
        "--out-dir", str(args.base_dir),
        "--phase2-tokens", "50000000",
        "--device", args.device,
    ])
    val = scaling._validation(b1_args)
    bio = SingleDomainTokenDataset(b1_args.data_dir, "bio", b1_args.seq_len, split="train")
    targets = [math.ceil(i * b1_args.phase2_tokens / 4) for i in range(1, 5)]

    summary = {}
    for base in args.bases:
        _, ckpt_path = b1._base_paths(b1_args, base, 0)
        digest = b1._digest(ckpt_path)
        ref = ModernTransformer(LADDER_PRESETS[b1.PRESET])
        ref.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
        ref.to(device).eval().requires_grad_(False)
        base_summary = {}
        train = None

        for opt_name in ("adamw", "soap"):
            for hlr, alr in b1.SHIFT_LRS[opt_name]:
                setting = f"{opt_name}_vf0.1_h{hlr:g}_a{alr:g}"
                cfg = b1._shift_config(b1_args, base, 0, digest, setting, opt_name, None,
                                       dict(hidden_lr=hlr, aux_lr=alr))
                cfg["opt_kwargs"]["v_floor"] = 0.1
                out_path = out_dir / f"shift_from_{base}_by_{setting}_s0.json"
                if not scaling._cached(out_path, cfg):
                    if train is None:
                        train, due = b1._intervals(bio, targets, cfg["batch_size"] * cfg["grad_accum"])
                        due[0] = 0
                    print(f"[RUN PubMed] {out_path.stem}", flush=True)
                    b1._train_shift(out_path, cfg, ref, train, val, due, device)
                    if device.type == "cuda":
                        _trim_ram()
                d = json.loads(out_path.read_text())
                assert d["train_tokens"] == 50_000_000
                base_summary[setting] = dict(
                    opt=opt_name, hidden_lr=hlr, aux_lr=alr, v_floor=0.1,
                    bio_bpb=d["bio_bpb"], old_4domain_kl=d["old_4domain_kl"],
                    overall_5domain_bpb=d["overall_5domain_bpb"],
                )
                print(f"  [{base}] {setting:28s} | Bio={d['bio_bpb']:.4f} | old_KL={d['old_4domain_kl']:.4f} | 5dom={d['overall_5domain_bpb']:.4f}", flush=True)
        summary[base] = base_summary

    (out_dir / "summary_pubmed_floor.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved {out_dir / 'summary_pubmed_floor.json'}", flush=True)


def run_pretrain_100m_floor(args, device):
    out_dir = args.out_dir / "pretrain_100m"
    out_dir.mkdir(parents=True, exist_ok=True)
    lock_path = Path("results/phase5_pretrain_audit") / audit.LOCK
    locked = json.loads(lock_path.read_text())
    audit_args = audit.parse_args([
        "--stage", "scale50m",
        "--data-dir", str(args.data_dir_250m),
        "--out-dir", str(out_dir),
        "--device", args.device,
    ])
    val = {d: SingleDomainTokenDataset(audit_args.data_dir, d, audit_args.seq_len, split="val")
           for d in audit.DOMAIN_MIX_SPEC}
    domain_train = {d: SingleDomainTokenDataset(audit_args.data_dir, d, audit_args.seq_len)
                    for d in audit.DOMAIN_MIX_SPEC}
    rep_args = argparse.Namespace(**vars(audit_args))
    rep_args.batch_size = audit_args.batch_size or 4
    diag_batches = (_fixed_domain_batches(val), _fixed_domain_batches(domain_train), *audit._validation(rep_args))

    summary = {}
    for opt_name in ("adamw", "soap"):
        cond = f"{opt_name}_vf0.1"
        hlr, alr = locked[opt_name]["hidden_lr"], locked[opt_name]["aux_lr"]
        recs = []
        for seed in args.seeds:
            cfg = audit._config(audit_args, "scale_50m", seed, cond, hlr, alr)
            cfg["opt_kwargs"]["v_floor"] = 0.1
            out_path = out_dir / f"scale50m_{cond}_s{seed}.json"
            rec = audit._cached(out_path, cfg) if out_path.exists() else None
            if rec is None:
                train = audit._BudgetMix(audit_args.data_dir, seed, audit_args.seq_len,
                                         audit_args.scale_tokens, cfg["batch_size"] * cfg["grad_accum"])
                print(f"[RUN 100M] {out_path.stem} (hlr={hlr}, alr={alr})", flush=True)
                rec = audit._train(out_path, cfg, train, val, diag_batches, device)
                if device.type == "cuda":
                    _trim_ram()
            recs.append(rec)
            print(f"  [100M] {cond} s{seed}: bpb={rec['overall_bpb']:.4f} nll={rec['history'][-1]['overall_token_nll']:.4f}", flush=True)
        bpbs = [r["overall_bpb"] for r in recs]
        nlls = [r["history"][-1]["overall_token_nll"] for r in recs]
        ppls = [math.exp(n) for n in nlls]
        summary[cond] = dict(
            hidden_lr=hlr, aux_lr=alr, v_floor=0.1,
            overall_bpb=summarize_seeds(bpbs),
            token_nll=summarize_seeds(nlls),
            perplexity=summarize_seeds(ppls),
        )
        print(f"  >>> {cond}: bpb={summary[cond]['overall_bpb']['mean']:.4f} ± "
              f"{summary[cond]['overall_bpb']['ci_high'] - summary[cond]['overall_bpb']['mean']:.4f}", flush=True)

    (out_dir / "summary_pretrain_100m_floor.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved {out_dir / 'summary_pretrain_100m_floor.json'}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=["pubmed", "pretrain100m", "all"], default="all")
    p.add_argument("--bases", nargs="+", default=["soap", "viveka"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--base-dir", type=Path, default=Path("results/option_b1_continual_pretrain"))
    p.add_argument("--data-dir-1b", type=Path, default=Path("data/pretrain_mix_1200m"))
    p.add_argument("--data-dir-250m", type=Path, default=Path("data/pretrain_mix_250m"))
    p.add_argument("--out-dir", type=Path, default=Path("results/variance_floor_attribution"))
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()

    torch.set_float32_matmul_precision("high")
    device = torch.device(args.device)
    if args.task in ("pubmed", "all"):
        run_pubmed_floor(args, device)
    if args.task in ("pretrain100m", "all"):
        run_pretrain_100m_floor(args, device)


if __name__ == "__main__":
    main()
