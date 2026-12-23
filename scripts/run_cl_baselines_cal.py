"""Zero-overlap 0%-leakage hyperparameter calibration for continual-learning baselines.

Mirrors scripts/run_posttrain_sweep.py bit-for-bit on SmolLM2-360M (120 steps on
50/50 FOMC + comp_arith train, evaluated on held-out eval splits and 32 calibration
LAMBADA passages; never touches test splits!).

Tunes BOTH learning rate AND method-specific retention hyperparameters:
  - SST (no-refresh) and SST-R10 (Chavan et al. 2026): rank_frac in {0.90, 0.95, 0.99} x 7 LRs
  - Kronecker Co-Natural Gradient (Michel et al. 2019, rescale_inf=True): mu in {1, 3, 10} x 7 LRs
  - Kronecker Co-Natural Adam (use_adam_norm=True): mu in {1, 3, 10} x 7 LRs
  - Equal-probe Online Fisher Anchor (intra_task_refresh=True): beta_A in {1e4, 1e5, 1e6} x 7 LRs
  - AdamW (v_floor=0.1) and SOAP (v_floor=0.1): 7 LRs each
"""

import argparse
import copy
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from viveka.metrics import eval_lm_bpb_and_kl
from viveka.suites import (
    load_general_anchors,
    load_suite_compositional,
    load_suite_heterogeneous,
    tokenize_sft_examples,
)
from viveka.sweeps import build_optimizer, log_lr_grid
from viveka.trainer import (
    _answer_row,
    _collate_rows,
    _eval_metrics,
    _shuffled_batches,
    evaluate_generation_task,
    train_sft_stage,
)

REPO = "HuggingFaceTB/SmolLM2-360M"


def build_specs(group: str):
    """Return list of (family_key, opt_name, lr_lo, lr_hi, extra_kwargs)."""
    specs = []
    if group in ("sst_and_floor", "all"):
        for r in (0.90, 0.95, 0.99):
            specs.append((f"sst_r{int(round(r * 100))}", "sst", 3e-6, 3e-3,
                          dict(rank_frac=r, refresh_every=None, park_basis_on_cpu=False)))
        for r in (0.90, 0.95, 0.99):
            specs.append((f"sst_r{int(round(r * 100))}_R10", "sst", 3e-6, 3e-3,
                          dict(rank_frac=r, refresh_every=10, park_basis_on_cpu=False)))
        specs.append(("adamw_vf0.1", "adamw", 1e-6, 1e-3, dict(v_floor=0.1)))
        specs.append(("soap_vf0.1", "soap", 3e-6, 3e-3, dict(v_floor=0.1, park_basis_on_cpu=False)))
    if group in ("fisher_baselines", "all"):
        fisher_base = dict(scale_mode="median", probe_amp="bf16", probe_rows=16, probe_len=128,
                           probe_ctx_len=16, probe_batch_size=4, park_basis_on_cpu=False)
        for mu in (1.0, 3.0, 10.0):
            specs.append((f"conatural_mu{mu:g}", "conatural", 1e-4, 1e-1,
                          dict(mu=mu, use_adam_norm=False, rescale_inf=True,
                               fisher_mode="evolving", tau_mem=0.05, refresh_geo_tol=0.05, **fisher_base)))
        for mu in (1.0, 3.0, 10.0):
            specs.append((f"conatural_adam_mu{mu:g}", "conatural", 3e-6, 3e-3,
                          dict(mu=mu, use_adam_norm=True, rescale_inf=False,
                               fisher_mode="evolving", tau_mem=0.05, refresh_geo_tol=0.05, **fisher_base)))
        for beta_a in (1e4, 1e5, 1e6):
            specs.append((f"anchor_matched_b{beta_a:.0e}", "anchor", 1e-6, 1e-3,
                          dict(beta=beta_a, intra_task_refresh=True, fisher_mode="accumulated",
                               refresh_geo_tol=0.002, tau_mem=0.005,
                               probe_amp="bf16", probe_rows=16, probe_len=128, probe_ctx_len=16,
                               probe_batch_size=4, park_basis_on_cpu=True)))
    return specs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--group", choices=["sst_and_floor", "fisher_baselines", "all"], required=True)
    p.add_argument("--n-points", type=int, default=7)
    p.add_argument("--steps", type=int, default=120)
    p.add_argument("--max-seq-len", type=int, default=512)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--out-dir", type=Path, default=Path("results/cl_baselines_cal/smollm2-360m"))
    args = p.parse_args()

    torch.set_float32_matmul_precision("high")
    device = torch.device(args.device)
    bs, ga = 4, 4
    args.out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(REPO)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    trace_suite = load_suite_heterogeneous(split_size=1000, seed=0, max_train=1000, max_eval=128, max_test=128)
    fomc = next(t for t in trace_suite.tasks if t.name == "FOMC")
    comp_suite = load_suite_compositional(n_train=1000, n_eval=128, n_test=128, seed=0)
    comp_arith = next(t for t in comp_suite.tasks if t.name == "comp_arith")

    cal_train_examples = fomc.train[:500] + comp_arith.train[:500]
    cal_train_rows = [_answer_row(ex, tokenizer, args.max_seq_len, True) for ex in cal_train_examples]

    fomc_eval_rows = [_answer_row(ex, tokenizer, args.max_seq_len, False) for ex in fomc.eval]
    fomc_eval_batches = [_collate_rows(fomc_eval_rows[i:i + bs], pad) for i in range(0, len(fomc_eval_rows), bs)]
    comp_eval_rows = [_answer_row(ex, tokenizer, args.max_seq_len, False) for ex in comp_arith.eval]
    comp_eval_batches = [_collate_rows(comp_eval_rows[i:i + bs], pad) for i in range(0, len(comp_eval_rows), bs)]

    anchors = load_general_anchors(n=32, seed=0, split_role="calibration")
    lam_batch = tokenize_sft_examples(anchors["lambada_openai"], tokenizer, max_length=256)
    anchor_batches = [
        dict(input_ids=lam_batch.input_ids[i:i + bs], labels=lam_batch.labels[i:i + bs],
             attention_mask=lam_batch.attention_mask[i:i + bs])
        for i in range(0, len(lam_batch.input_ids), bs)
    ]

    print(f"Loading base {REPO} on {device}...", flush=True)
    base_cpu = AutoModelForCausalLM.from_pretrained(REPO, dtype=torch.float32).eval()

    specs = build_specs(args.group)
    summary = {}
    for family, opt_name, lo, hi, extra_kw in specs:
        lrs = log_lr_grid(lo, hi, args.n_points)
        recs = []
        print(f"\n=== Calibrating {family} ({opt_name}, lrs={lrs}) ===", flush=True)
        for lr in lrs:
            tag = f"{family}_lr{lr:.3g}_s{args.seed}"
            out_path = args.out_dir / f"{tag}.json"
            if out_path.exists():
                rec = json.loads(out_path.read_text())
                if rec.get("family") == family and rec.get("steps") == args.steps:
                    print(f"  [SKIP cached] {tag}: cal_acc={rec.get('cal_acc')} cal_bpb={rec.get('cal_bpb')} kl={rec.get('lambada_kl')}", flush=True)
                    recs.append(rec)
                    continue

            gc.collect()
            torch.cuda.empty_cache()
            model = copy.deepcopy(base_cpu).to(device)
            model.gradient_checkpointing_enable()
            opt = build_optimizer(opt_name, model, lr=lr, weight_decay=0.0, mup=False, **extra_kw)
            rng = np.random.default_rng(args.seed)
            t0 = time.perf_counter()
            try:
                stage = train_sft_stage(
                    model, opt, _shuffled_batches(cal_train_rows, bs, pad, rng),
                    steps=args.steps, grad_accum=ga, warmup_frac=0.05, bf16=True,
                    device=device, seed=args.seed,
                )
                model.gradient_checkpointing_disable()
                fomc_gen = evaluate_generation_task(model, tokenizer, fomc.eval, fomc.score_fn,
                                                    max_new_tokens=16, batch_size=16, device=device)
                comp_gen = evaluate_generation_task(model, tokenizer, comp_arith.eval, comp_arith.score_fn,
                                                    max_new_tokens=16, batch_size=16, device=device)
                fomc_bpb = eval_lm_bpb_and_kl(model, fomc_eval_batches, tokenizer=tokenizer, device=device)["bpb"]
                comp_bpb = eval_lm_bpb_and_kl(model, comp_eval_batches, tokenizer=tokenizer, device=device)["bpb"]
                base_cpu.to(device)
                try:
                    anc = _eval_metrics(model, anchor_batches, device, ref_model=base_cpu, tokenizer=tokenizer)
                finally:
                    base_cpu.to("cpu")
                    torch.cuda.empty_cache()
                dt = time.perf_counter() - t0
                rec = dict(
                    split="val", arch="smollm2-360m", family=family, optimizer=opt_name,
                    lr=lr, opt_kwargs=extra_kw, seed=args.seed,
                    anchor_split_role="calibration", max_seq_len=args.max_seq_len,
                    steps=args.steps, wall_s=round(dt, 1),
                    fomc_acc=fomc_gen["score"], fomc_bpb=fomc_bpb,
                    comp_acc=comp_gen["score"], comp_bpb=comp_bpb,
                    cal_acc=0.5 * (fomc_gen["score"] + comp_gen["score"]),
                    cal_bpb=0.5 * (fomc_bpb + comp_bpb),
                    lambada_bpb=anc["bpb"], lambada_kl=anc["kl"],
                    train_wall_s=stage["train_wall_time_s"],
                    peak_gpu_vram_gb=stage["peak_gpu_vram_bytes"] / 1e9,
                    refresh_count=stage["refresh_count"],
                    weight_l2_delta=stage["weight_l2_delta"],
                )
                out_path.write_text(json.dumps(rec, indent=2) + "\n")
                print(f"  [DONE {dt:5.1f}s] {tag}: cal_acc={rec['cal_acc']:.4f} "
                      f"(FOMC={rec['fomc_acc']:.3f}, comp={rec['comp_acc']:.3f}) "
                      f"cal_bpb={rec['cal_bpb']:.4f} | KL={rec['lambada_kl']:.6f} | refs={rec['refresh_count']}", flush=True)
                recs.append(rec)
            except Exception as e:
                print(f"  [ERR] {tag}: {type(e).__name__}: {e}", flush=True)
                rec = dict(split="val", family=family, optimizer=opt_name, lr=lr, error=str(e))
                out_path.write_text(json.dumps(rec, indent=2) + "\n")
                recs.append(rec)
            finally:
                del model, opt
                gc.collect()
                torch.cuda.empty_cache()

        valid = [r for r in recs if "cal_acc" in r and np.isfinite(r["cal_bpb"])]
        if valid:
            best = min(valid, key=lambda r: (-r["cal_acc"], r["cal_bpb"], r["lambada_kl"], r["lr"]))
            edge = " [BOUNDARY WARNING!]" if best["lr"] in (lrs[0], lrs[-1]) else " [INTERIOR OK]"
            print(f"  >>> BEST {family}: lr={best['lr']:.3g} cal_acc={best['cal_acc']:.4f} "
                  f"cal_bpb={best['cal_bpb']:.4f} KL={best['lambada_kl']:.6f}{edge}", flush=True)
        summary[family] = recs

    summary_path = args.out_dir / f"summary_{args.group}_s{args.seed}.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved {summary_path}", flush=True)


if __name__ == "__main__":
    main()
