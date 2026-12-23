"""Locked 5-seed 150-step SmolLM2-360M evaluation for tuned CL & variance-floor baselines.

Mirrors scripts/run_theory_controls.py and Table 1 / Table 4 bit-for-bit:
  - 600 FOMC + 600 comp_arith train rows, max_seq_len=384, 150 steps, eff batch 16
  - Evaluated on 200 FOMC + 200 comp_arith test items, 64 LAMBADA eval passages,
    and 192 MC anchor items (ARC-Easy, PIQA, SciQ), 5 paired seeds (0..4).
  - Records exact persistent GPU+CPU optimizer state and peak training VRAM.
"""

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

if __package__:
    from .run_theory_controls import _trim_ram, evaluate_mc_anchor
else:
    from run_theory_controls import _trim_ram, evaluate_mc_anchor
from viveka.metrics import eval_lm_bpb_and_kl, optimizer_memory_bytes, summarize_seeds
from viveka.suites import (
    load_general_anchors,
    load_suite_compositional,
    load_suite_heterogeneous,
    tokenize_sft_examples,
)
from viveka.sweeps import build_optimizer
from viveka.trainer import (
    _answer_row,
    _collate_rows,
    _eval_metrics,
    _result,
    _shuffled_batches,
    evaluate_generation_task,
    train_sft_stage,
)

REPO = "HuggingFaceTB/SmolLM2-360M"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True,
                   help="JSON mapping variant_name -> {opt_name, lr, opt_kwargs}")
    p.add_argument("--variants", nargs="+", default=None)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--steps", type=int, default=150)
    p.add_argument("--max-seq-len", type=int, default=384)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out-dir", type=Path, default=Path("results/cl_baselines_150step/smollm2-360m"))
    args = p.parse_args()

    torch.set_float32_matmul_precision("high")
    device = torch.device(args.device)
    bs, ga = 4, 4
    args.out_dir.mkdir(parents=True, exist_ok=True)

    cfg_map = json.loads(args.config.read_text())
    variants = args.variants or list(cfg_map.keys())

    tokenizer = AutoTokenizer.from_pretrained(REPO)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    trace_suite = load_suite_heterogeneous(split_size=1000, seed=0, max_train=1000, max_eval=128, max_test=200)
    fomc = next(t for t in trace_suite.tasks if t.name == "FOMC")
    comp_suite = load_suite_compositional(n_train=1000, n_eval=128, n_test=200, seed=0)
    comp_arith = next(t for t in comp_suite.tasks if t.name == "comp_arith")

    train_examples = fomc.train[:600] + comp_arith.train[:600]
    train_rows = [_answer_row(ex, tokenizer, args.max_seq_len, True) for ex in train_examples]

    fomc_test_rows = [_answer_row(ex, tokenizer, args.max_seq_len, False) for ex in fomc.test]
    fomc_test_batches = [_collate_rows(fomc_test_rows[i:i + bs], pad) for i in range(0, len(fomc_test_rows), bs)]
    comp_test_rows = [_answer_row(ex, tokenizer, args.max_seq_len, False) for ex in comp_arith.test]
    comp_test_batches = [_collate_rows(comp_test_rows[i:i + bs], pad) for i in range(0, len(comp_test_rows), bs)]

    anchors = load_general_anchors(n=64, seed=0, split_role="eval")
    lam_batch = tokenize_sft_examples(anchors["lambada_openai"], tokenizer, max_length=256)
    anchor_batches = [
        dict(input_ids=lam_batch.input_ids[i:i + bs], labels=lam_batch.labels[i:i + bs],
             attention_mask=lam_batch.attention_mask[i:i + bs])
        for i in range(0, len(lam_batch.input_ids), bs)
    ]

    print(f"Loading base {REPO} on {device}...", flush=True)
    base_cpu = AutoModelForCausalLM.from_pretrained(REPO, dtype=torch.float32).eval()

    summary = {"arch": "smollm2-360m", "steps": args.steps, "variants": {}}
    for variant in variants:
        spec = cfg_map[variant]
        opt_name = spec["opt_name"]
        lr = float(spec["lr"])
        opt_kwargs = dict(spec.get("opt_kwargs", {}))
        recs = []
        print(f"\n=== 150-step Test: {variant} ({opt_name}, lr={lr}, kw={opt_kwargs}) ===", flush=True)
        for seed in args.seeds:
            tag = f"smollm2-360m_{variant}_s{seed}"
            out_path = args.out_dir / f"{tag}.json"
            if out_path.exists():
                rec = json.loads(out_path.read_text())
                if rec.get("spec") == spec and rec.get("steps") == args.steps:
                    print(f"  [SKIP cached] {tag}: task_acc={rec['task_acc']:.4f} mc={rec['anchor_mc_avg']:.4f} kl={rec['lambada_kl']:.6f}", flush=True)
                    recs.append(rec)
                    continue

            _trim_ram()
            model = copy.deepcopy(base_cpu).to(device)
            model.gradient_checkpointing_enable()
            opt = build_optimizer(opt_name, model, lr=lr, weight_decay=0.0, mup=False, **opt_kwargs)
            rng = np.random.default_rng(seed)
            t0 = time.perf_counter()
            stage = train_sft_stage(
                model, opt, _shuffled_batches(train_rows, bs, pad, rng),
                steps=args.steps, grad_accum=ga, warmup_frac=0.05, bf16=True,
                device=device, seed=seed,
            )
            mem = optimizer_memory_bytes(opt)
            model.gradient_checkpointing_disable()
            fomc_gen = evaluate_generation_task(model, tokenizer, fomc.test, fomc.score_fn,
                                                max_new_tokens=16, batch_size=16, device=device)
            comp_gen = evaluate_generation_task(model, tokenizer, comp_arith.test, comp_arith.score_fn,
                                                max_new_tokens=16, batch_size=16, device=device)
            fomc_bpb = eval_lm_bpb_and_kl(model, fomc_test_batches, tokenizer=tokenizer, device=device)["bpb"]
            comp_bpb = eval_lm_bpb_and_kl(model, comp_test_batches, tokenizer=tokenizer, device=device)["bpb"]
            mc = {k: evaluate_mc_anchor(model, tokenizer, anchors[k], device) for k in ("arc_easy", "piqa", "sciq")}
            base_cpu.to(device)
            try:
                anc = _eval_metrics(model, anchor_batches, device, ref_model=base_cpu, tokenizer=tokenizer)
            finally:
                base_cpu.to("cpu")
                torch.cuda.empty_cache()
            dt = time.perf_counter() - t0
            rec = dict(
                arch="smollm2-360m", variant=variant, spec=spec, seed=seed, steps=args.steps,
                fomc_acc=fomc_gen["score"], comp_acc=comp_gen["score"],
                task_acc=0.5 * (fomc_gen["score"] + comp_gen["score"]),
                fomc_bpb=fomc_bpb, comp_bpb=comp_bpb, task_bpb=0.5 * (fomc_bpb + comp_bpb),
                anchor_mc={k: v["acc"] for k, v in mc.items()},
                anchor_mc_avg=float(np.mean([v["acc"] for v in mc.values()])),
                lambada_bpb=anc["bpb"], lambada_nll=anc["token_nll"], lambada_ppl=anc["ppl"],
                lambada_kl=anc["kl"],
                weight_l2_delta=stage["weight_l2_delta"],
                refresh_count=stage["refresh_count"],
                train_wall_s=stage["train_wall_time_s"], wall_s=round(dt, 1),
                throughput_tok_s=stage["throughput_tok_s"],
                peak_gpu_vram_gb=stage["peak_gpu_vram_bytes"] / 1e9,
                optimizer_memory_bytes=mem,
                state_gb=mem["total_state_bytes"] / 1e9,
            )
            _result(rec, out_path)
            print(f"  [DONE {dt:5.1f}s] {tag}: task_acc={rec['task_acc']:.4f} task_bpb={rec['task_bpb']:.4f} "
                  f"mc={rec['anchor_mc_avg']:.4f} kl={rec['lambada_kl']:.6f} state={rec['state_gb']:.3f}GB", flush=True)
            recs.append(rec)
            del model, opt
            _trim_ram()

        summary["variants"][variant] = {
            k: summarize_seeds([r[k] for r in recs])
            for k in ("task_acc", "task_bpb", "anchor_mc_avg", "lambada_bpb", "lambada_kl",
                      "weight_l2_delta", "peak_gpu_vram_gb", "state_gb", "train_wall_s")
        }
        s = summary["variants"][variant]
        print(f"  >>> SUMMARY {variant}: acc={s['task_acc']['mean']*100:.2f}±{(s['task_acc']['ci_high']-s['task_acc']['mean'])*100:.2f}% | "
              f"mc={s['anchor_mc_avg']['mean']*100:.2f}% | KL={s['lambada_kl']['mean']:.6f} | "
              f"state={s['state_gb']['mean']:.3f}GB | peak={s['peak_gpu_vram_gb']['mean']:.2f}GB", flush=True)

    _result(summary, args.out_dir / "summary_cl_baselines_150step.json")
    print(f"\nSaved {args.out_dir / 'summary_cl_baselines_150step.json'}", flush=True)


if __name__ == "__main__":
    main()
