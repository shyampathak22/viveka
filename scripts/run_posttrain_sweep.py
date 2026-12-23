"""Run uniform 7-point log-spaced calibration LR sweeps across the 3 HF architectures.

Zero frozen parameters: every optimizer trains 100% of weights (2D matrices,
embeddings, LM head, and all 1D norms/biases). Evaluates on held-out calibration
splits (never test!), logging new-task accuracy + answer bpb + general anchor
bpb + exact full-vocab base KL + direct Theorem 2 / Non-Commuting theory probes.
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
    _base_factors,
    _collate_rows,
    _eval_metrics,
    _shuffled_batches,
    evaluate_generation_task,
    train_sft_stage,
)
from viveka.viveka import Viveka

ARCH_REPOS = {
    "smollm2-360m": "HuggingFaceTB/SmolLM2-360M",
    "pythia-410m": "EleutherAI/pythia-410m",
    "qwen3-0.6b": "PrimeIntellect/Qwen3-0.6B",
}

# Uniform 7-point log-spaced brackets (3 full orders of magnitude per optimizer).
DEFAULT_LR_BRACKETS = {
    "adamw": (1e-6, 1e-3),
    "muon": (3e-6, 3e-3),
    "soap": (3e-6, 3e-3),
    "anchor": (1e-6, 1e-3),
    "viveka": (1e-5, 1e-2),
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arch", type=str, required=True, choices=list(ARCH_REPOS))
    p.add_argument("--optimizers", nargs="+", default=["adamw", "muon", "soap", "anchor", "viveka"])
    p.add_argument("--n-points", type=int, default=7)
    p.add_argument("--steps", type=int, default=120)
    p.add_argument("--batch-size", type=int, default=None, help="Microbatch size (auto: 2 for qwen3, 4 otherwise)")
    p.add_argument("--grad-accum", type=int, default=None, help="Grad accum (auto keeps eff batch=16)")
    p.add_argument("--max-seq-len", type=int, default=512)
    p.add_argument("--viveka-mu", type=float, default=10.0)
    p.add_argument("--v-floor", type=float, default=0.5)
    p.add_argument("--anchor-beta", type=float, default=1e5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--out-dir", type=Path, default=Path("results/phase2b_posttrain_sweeps"))
    args = p.parse_args()

    torch.set_float32_matmul_precision("high")
    device = torch.device(args.device)
    repo = ARCH_REPOS[args.arch]
    bs = args.batch_size or (2 if args.arch == "qwen3-0.6b" else 4)
    ga = args.grad_accum or max(1, 16 // bs)
    park = args.arch == "qwen3-0.6b"

    out_dir = args.out_dir / args.arch
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(repo)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    # Calibration task: FOMC (TRACE heterogeneous) + comp_arith (compositional) eval splits.
    # Calibrate strictly on held-out eval split (never touching test!).
    trace_suite = load_suite_heterogeneous(split_size=1000, seed=0, max_train=1000, max_eval=128, max_test=128)
    fomc = next(t for t in trace_suite.tasks if t.name == "FOMC")
    comp_suite = load_suite_compositional(n_train=1000, n_eval=128, n_test=128, seed=0)
    comp_arith = next(t for t in comp_suite.tasks if t.name == "comp_arith")

    # Mix 50/50 train rows for a balanced calibration task measuring both classification & symbolic reasoning.
    cal_train_examples = fomc.train[:500] + comp_arith.train[:500]
    cal_train_rows = [_answer_row(ex, tokenizer, args.max_seq_len, True) for ex in cal_train_examples]

    fomc_eval_rows = [_answer_row(ex, tokenizer, args.max_seq_len, False) for ex in fomc.eval]
    fomc_eval_batches = [_collate_rows(fomc_eval_rows[i:i + bs], pad) for i in range(0, len(fomc_eval_rows), bs)]
    comp_eval_rows = [_answer_row(ex, tokenizer, args.max_seq_len, False) for ex in comp_arith.eval]
    comp_eval_batches = [_collate_rows(comp_eval_rows[i:i + bs], pad) for i in range(0, len(comp_eval_rows), bs)]

    # General anchor: 32 LAMBADA passages for exact full-vocab base KL + bpb!
    anchors = load_general_anchors(n=32, seed=0, split_role="calibration")
    lam_batch = tokenize_sft_examples(anchors["lambada_openai"], tokenizer, max_length=256)
    anchor_batches = [
        dict(input_ids=lam_batch.input_ids[i:i + bs], labels=lam_batch.labels[i:i + bs],
             attention_mask=lam_batch.attention_mask[i:i + bs])
        for i in range(0, len(lam_batch.input_ids), bs)
    ]

    # Load base model once on CPU to compute base scores + base F0 factors for theory probes.
    print(f"Loading base {repo} on {device} (bs={bs}x{ga}, park_basis={park})...")
    base_cpu = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.float32).eval()
    base_gpu = copy.deepcopy(base_cpu).to(device)
    base_fomc_gen = evaluate_generation_task(base_gpu, tokenizer, fomc.eval, fomc.score_fn, max_new_tokens=16, batch_size=16, device=device)
    base_comp_gen = evaluate_generation_task(base_gpu, tokenizer, comp_arith.eval, comp_arith.score_fn, max_new_tokens=16, batch_size=16, device=device)
    base_fomc_bpb = eval_lm_bpb_and_kl(base_gpu, fomc_eval_batches, tokenizer=tokenizer, device=device)["bpb"]
    base_comp_bpb = eval_lm_bpb_and_kl(base_gpu, comp_eval_batches, tokenizer=tokenizer, device=device)["bpb"]
    base_lam_bpb = eval_lm_bpb_and_kl(base_gpu, anchor_batches, tokenizer=tokenizer, device=device)["bpb"]
    print(f"Base {args.arch}: FOMC acc={base_fomc_gen['score']:.3f} bpb={base_fomc_bpb:.4f} | "
          f"comp_arith acc={base_comp_gen['score']:.3f} bpb={base_comp_bpb:.4f} | LAMBADA bpb={base_lam_bpb:.4f}")

    # Collect common base F0 K-FAC factors once for cross-optimizer theory probes!
    probe_opt = Viveka(base_gpu, lr=1e-4, mu=args.viveka_mu, probe_amp="bf16", probe_rows=16,
                       probe_len=128, probe_ctx_len=16, probe_batch_size=4, park_basis_on_cpu=True)
    probe_opt.refresh_curvature(generator=torch.Generator(device=device).manual_seed(args.seed))
    f0_factors = _base_factors(probe_opt)
    del probe_opt, base_gpu
    gc.collect()
    torch.cuda.empty_cache()

    base_info = dict(
        arch=args.arch, repo=repo,
        fomc_acc=base_fomc_gen["score"], fomc_bpb=base_fomc_bpb,
        comp_acc=base_comp_gen["score"], comp_bpb=base_comp_bpb,
        lambada_bpb=base_lam_bpb,
    )

    summary = {"base": base_info, "optimizers": {}}
    for opt_name in args.optimizers:
        lo, hi = DEFAULT_LR_BRACKETS[opt_name]
        lrs = log_lr_grid(lo, hi, args.n_points)
        recs = []
        for lr in lrs:
            tag = f"{args.arch}_{opt_name}_lr{lr:.3g}_s{args.seed}"
            out_path = out_dir / f"{tag}.json"
            if out_path.exists():
                rec = json.loads(out_path.read_text())
                if rec.get("anchor_split_role") == "calibration" and rec.get("max_seq_len") == args.max_seq_len:
                    print(f"  [SKIP cached] {tag}: cal_acc={rec['cal_acc']:.3f} cal_bpb={rec['cal_bpb']:.4f} kl={rec['lambada_kl']:.5f}")
                    recs.append(rec)
                    continue

            gc.collect()
            torch.cuda.empty_cache()
            model = copy.deepcopy(base_cpu).to(device)
            model.gradient_checkpointing_enable()
            kw = {}
            if opt_name == "viveka":
                kw = dict(mu=args.viveka_mu, v_floor=args.v_floor, scale_mode="median",
                          transport_v=True,
                          probe_amp="bf16", probe_rows=16, probe_len=128, probe_ctx_len=16,
                          probe_batch_size=4, park_basis_on_cpu=park)
            elif opt_name == "soap":
                kw = dict(park_basis_on_cpu=park)
            elif opt_name == "anchor":
                kw = dict(beta=args.anchor_beta, probe_amp="bf16", probe_rows=16,
                          probe_len=128, probe_ctx_len=16, probe_batch_size=4,
                          park_basis_on_cpu=True)

            opt = build_optimizer(opt_name, model, lr=lr, weight_decay=0.0, mup=False, **kw)
            rng = np.random.default_rng(args.seed)
            t0 = time.perf_counter()
            try:
                stage = train_sft_stage(
                    model, opt, _shuffled_batches(cal_train_rows, bs, pad, rng),
                    steps=args.steps, grad_accum=ga, warmup_frac=0.05, bf16=True,
                    device=device, probe_steps=[10, 60, args.steps], f0_factors=f0_factors,
                    seed=args.seed,
                )
                model.gradient_checkpointing_disable()
                fomc_gen = evaluate_generation_task(model, tokenizer, fomc.eval, fomc.score_fn, max_new_tokens=16, batch_size=16, device=device)
                comp_gen = evaluate_generation_task(model, tokenizer, comp_arith.eval, comp_arith.score_fn, max_new_tokens=16, batch_size=16, device=device)
                fomc_bpb = eval_lm_bpb_and_kl(model, fomc_eval_batches, tokenizer=tokenizer, device=device)["bpb"]
                comp_bpb = eval_lm_bpb_and_kl(model, comp_eval_batches, tokenizer=tokenizer, device=device)["bpb"]
                base_cpu.to(device)
                try:
                    anc = _eval_metrics(model, anchor_batches, device, ref_model=base_cpu, tokenizer=tokenizer)
                finally:
                    base_cpu.to("cpu")
                    torch.cuda.empty_cache()

                # Summarize theory probe metrics cleanly (aggregate layer basis_leakage before dropping per-layer blobs)
                probes_compact = []
                for pr in stage["theory_probes"]:
                    layer_leaks = [
                        lv["basis_leakage"]["weighted_mean"]
                        for lv in pr.get("layers", {}).values()
                        if "basis_leakage" in lv and lv["basis_leakage"].get("weighted_mean") is not None
                    ]
                    flat_leaks = [
                        lv["basis_leakage"]["unit_modes"]["flattest_positive"]["ratio"]
                        for lv in pr.get("layers", {}).values()
                        if "basis_leakage" in lv and "flattest_positive" in lv["basis_leakage"].get("unit_modes", {})
                        and lv["basis_leakage"]["unit_modes"]["flattest_positive"].get("ratio") is not None
                    ]
                    item = {k: v for k, v in pr.items() if k != "layers"}
                    item["basis_leakage_weighted_mean"] = float(np.mean(layer_leaks)) if layer_leaks else None
                    item["basis_leakage_flattest_median"] = float(np.median(flat_leaks)) if flat_leaks else None
                    probes_compact.append(item)
                dt = time.perf_counter() - t0
                rec = dict(
                    split="val", arch=args.arch, optimizer=opt_name, lr=lr, seed=args.seed,
                    anchor_split_role="calibration", max_seq_len=args.max_seq_len,
                    steps=args.steps, wall_s=round(dt, 1),
                    fomc_acc=fomc_gen["score"], fomc_bpb=fomc_bpb,
                    comp_acc=comp_gen["score"], comp_bpb=comp_bpb,
                    cal_acc=0.5 * (fomc_gen["score"] + comp_gen["score"]),
                    cal_bpb=0.5 * (fomc_bpb + comp_bpb),
                    lambada_bpb=anc["bpb"], lambada_nll=anc["token_nll"], lambada_ppl=anc["ppl"],
                    lambada_kl=anc["kl"],
                    train_wall_s=stage["train_wall_time_s"],
                    throughput_tok_s=stage["throughput_tok_s"],
                    peak_gpu_vram_gb=stage["peak_gpu_vram_bytes"] / 1e9,
                    refresh_count=stage["refresh_count"],
                    weight_l2_delta=stage["weight_l2_delta"],
                    probe_wall_s=stage["probe_wall_time_s"],
                    theory_probes=probes_compact,
                )
                out_path.write_text(json.dumps(rec, indent=2))
                print(f"  [DONE {dt:5.1f}s] {tag}: cal_acc={rec['cal_acc']:.3f} "
                      f"(FOMC={rec['fomc_acc']:.3f}, comp={rec['comp_acc']:.3f}) "
                      f"cal_bpb={rec['cal_bpb']:.4f} | LAM_bpb={rec['lambada_bpb']:.4f} "
                      f"exact_KL={rec['lambada_kl']:.5f}")
                recs.append(rec)
            except Exception as e:
                print(f"  [ERR] {tag}: {type(e).__name__}: {e}")
                recs.append(dict(split="val", arch=args.arch, optimizer=opt_name, lr=lr, error=str(e)))
            finally:
                del model, opt
                gc.collect()
                torch.cuda.empty_cache()
        summary["optimizers"][opt_name] = recs

    (out_dir / f"summary_{args.arch}_s{args.seed}.json").write_text(json.dumps(summary, indent=2))
    print(f"Saved post-training sweep summary -> {out_dir / f'summary_{args.arch}_s{args.seed}.json'}")


if __name__ == "__main__":
    main()
