"""Phase 3: Direct empirical verification of Theorem 2, Non-Commuting Basis Leakage,
and distribution-matched counterfactual controls across 5-10 seeds.

Compares:
  - AdamW, Muon, SOAP, OnlineFisherAnchor (all 100% trainable params)
  - Viveka (true self-Fisher geometry)
  - Viveka (Shuffled Gate: identical gate multiset, random coordinate assignment)
  - Viveka (Inverted Gate: identical gate multiset, reversed curvature alignment)
  - Viveka (Random Basis: identical (r, s) eigenvalues, Haar-random orthogonal frame)

At matched new-task learning, reports mean ± 95% CI across seeds for:
  - New-task accuracy + answer bpb
  - Held-out general capability (ARC-Easy, PIQA, SciQ log-likelihood accuracy)
  - Held-out LAMBADA bpb + exact full-vocab forward KL
  - Direct empirical theory quantities: R(Delta_t)/R(g_t), Cov_pi(x^2, lam_0),
    weighted Spearman rho, and K-FAC basis-rotation leakage!
"""

import argparse
import ctypes
import copy
import gc
import json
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

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from viveka.metrics import eval_lm_bpb_and_kl, summarize_seeds
from viveka.suites import (
    load_general_anchors,
    load_suite_compositional,
    load_suite_heterogeneous,
    tokenize_sft_examples,
)
from viveka.sweeps import build_optimizer
from viveka.theory_probes import (
    collect_data_kfac_factors,
    measure_kfac_step_diagnostics,
    measure_step_orthogonal_decomposition,
    measure_tail_kl_bins,
)
from viveka.trainer import (
    _answer_row,
    _base_factors,
    _collate_rows,
    _eval_metrics,
    _result,
    _shuffled_batches,
    _task_factors,
    evaluate_generation_task,
    train_sft_stage,
)
from viveka.viveka import Viveka

ARCH_REPOS = {
    "smollm2-360m": "HuggingFaceTB/SmolLM2-360M",
    "pythia-410m": "EleutherAI/pythia-410m",
    "qwen3-0.6b": "PrimeIntellect/Qwen3-0.6B",
}


@torch.inference_mode()
def evaluate_mc_anchor(model, tokenizer, examples, device):
    """Exact conditional log-likelihood multiple-choice accuracy on held-out anchor tasks."""
    model.eval()
    correct = []
    for ex in examples:
        prompt_ids = tokenizer.encode(ex.prompt, add_special_tokens=False)
        choice_scores = []
        for choice in ex.meta["choices"]:
            c_ids = tokenizer.encode(choice, add_special_tokens=False)
            ids = torch.tensor([prompt_ids + c_ids], dtype=torch.long, device=device)
            logits = model(ids, use_cache=False).logits[0].float()
            # Score continuation tokens starting at len(prompt_ids)
            start = len(prompt_ids) - 1
            logp = F.log_softmax(logits[start:start + len(c_ids)], dim=-1)
            tgt = torch.tensor(c_ids, dtype=torch.long, device=device)
            # Length-normalized mean log-prob (standard lm-eval acc_norm)
            score = logp.gather(-1, tgt[:, None]).mean().item()
            choice_scores.append(score)
        pred_idx = int(np.argmax(choice_scores))
        correct.append(1 if pred_idx == ex.meta["answer_index"] else 0)
    return dict(acc=float(np.mean(correct)), per_item=correct, n=len(correct))


def _compact_probe(probe):
    """Average defined layer leakage statistics, keeping the global step metrics."""
    item = {k: v for k, v in probe.items() if k != "layers"}
    leaks = [layer["basis_leakage"] for layer in probe["layers"].values() if "basis_leakage" in layer]

    def aggregate(values, reduce=np.mean):
        finite = [x for x in values if x is not None and np.isfinite(x)]
        return float(reduce(finite)) if finite else None

    item["basis_leakage_weighted_mean"] = aggregate(leak["weighted_mean"] for leak in leaks)
    for key in ("supported_weighted_mean", "null_origin_energy_frac"):
        item[key] = aggregate(leak.get(key) for leak in leaks)
    item["basis_leakage_flattest_median"] = aggregate(
        (leak["unit_modes"].get("flattest_positive", {}).get("ratio") for leak in leaks), np.median)
    return item


def _train_with_tail_probe(model, opt, batches, *, steps, f0_factors, f0_scale,
                           indep_f0_factors=None, device=None, **kwargs):
    """Share one CPU snapshot of the actual final update across all probes."""
    final_step = {}
    stage = train_sft_stage(model, opt, batches, steps=steps, f0_factors=f0_factors,
                            device=device, final_step_out=final_step, **kwargs)
    final_grads, final_delta = final_step.pop("grads"), final_step.pop("delta")
    stage["tail_kl_bins"] = dict(step=steps, **measure_tail_kl_bins(final_delta, f0_factors, f0_scale))
    if indep_f0_factors is not None:
        indep_f0_diag = measure_kfac_step_diagnostics(
            final_grads, final_delta, indep_f0_factors, task_factors=_task_factors(opt), device=device)
        stage["independent_f0_probe"] = dict(step=steps, **_compact_probe(indep_f0_diag))
        del indep_f0_diag
        stage["step_orthogonal_decomp"] = measure_step_orthogonal_decomposition(
            final_grads, final_delta, indep_f0_factors, device=device)
    del final_grads, final_delta
    return stage


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arch", type=str, required=True, choices=list(ARCH_REPOS))
    p.add_argument("--lr-config", type=Path, required=True,
                   help="JSON mapping optimizer name -> locked calibration LR (e.g. {'adamw': 3e-5, ...})")
    p.add_argument("--variants", nargs="+", default=[
        "adamw", "muon", "soap", "anchor",
        "viveka", "viveka_shuffled", "viveka_inverted", "viveka_random_basis",
    ])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--steps", type=int, default=150)
    p.add_argument("--max-seq-len", type=int, default=384)
    p.add_argument("--viveka-mu", type=float, default=10.0)
    p.add_argument("--v-floor", type=float, default=0.5)
    p.add_argument("--fisher-mode", choices=["evolving", "fixed"], default="evolving")
    p.add_argument("--anchor-beta", type=float, default=1e5)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--out-dir", type=Path, default=Path("results/phase3_theory_controls"))
    args = p.parse_args()

    torch.set_float32_matmul_precision("high")
    device = torch.device(args.device)
    repo = ARCH_REPOS[args.arch]
    bs = 2 if args.arch == "qwen3-0.6b" else 4
    ga = max(1, 16 // bs)
    park = args.arch == "qwen3-0.6b"

    lr_map = json.loads(args.lr_config.read_text())
    suffix = "_fixed" if args.fisher_mode == "fixed" else ""
    out_dir = args.out_dir / args.arch
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(repo)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    # Disjoint test evaluation on FOMC + comp_arith (using TEST split, never calibration eval!)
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

    # General capability anchors (LAMBADA exact KL/bpb + ARC-Easy, PIQA, SciQ accuracy!)
    anchors = load_general_anchors(n=64, seed=0, split_role="eval")
    lam_batch = tokenize_sft_examples(anchors["lambada_openai"], tokenizer, max_length=256)
    anchor_batches = [
        dict(input_ids=lam_batch.input_ids[i:i + bs], labels=lam_batch.labels[i:i + bs],
             attention_mask=lam_batch.attention_mask[i:i + bs])
        for i in range(0, len(lam_batch.input_ids), bs)
    ]

    print(f"Loading base {repo} on {device}...")
    base_cpu = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.float32).eval()
    base_gpu = copy.deepcopy(base_cpu).to(device)
    base_mc = {k: evaluate_mc_anchor(base_gpu, tokenizer, anchors[k], device)["acc"]
               for k in ("arc_easy", "piqa", "sciq")}
    base_lam_bpb = eval_lm_bpb_and_kl(base_gpu, anchor_batches, tokenizer=tokenizer, device=device)["bpb"]
    probe_opt = Viveka(base_gpu, lr=1e-4, mu=args.viveka_mu, scale_mode="median", probe_amp="bf16", probe_rows=16,
                       probe_len=128, probe_ctx_len=16, probe_batch_size=4, park_basis_on_cpu=True)
    probe_opt.refresh_curvature(generator=torch.Generator(device=device).manual_seed(0))
    f0_factors = _base_factors(probe_opt)
    f0_scale = probe_opt.lambda_scale
    del probe_opt
    _trim_ram()
    indep_f0_factors = collect_data_kfac_factors(base_gpu, anchor_batches[:4], device=device,
                                                probe_amp="bf16", seed=0)
    del base_gpu
    _trim_ram()
    print(f"Base {args.arch} general anchors: {base_mc} | LAMBADA bpb={base_lam_bpb:.4f}")

    summary = {"arch": args.arch, "fisher_mode": args.fisher_mode, "base_mc": base_mc,
               "base_lambada_bpb": base_lam_bpb, "variants": {}}
    for variant in args.variants:
        variant_key = variant + suffix
        base_opt = "viveka" if variant.startswith("viveka") else variant
        lr = float(lr_map[variant] if variant in lr_map else lr_map[base_opt])
        gate_control = "none"
        if variant == "viveka_shuffled":
            gate_control = "shuffled"
        elif variant == "viveka_inverted":
            gate_control = "inverted"
        elif variant == "viveka_random_basis":
            gate_control = "random_basis"

        seed_records = []
        for seed in args.seeds:
            tag = f"{args.arch}_{variant_key}_s{seed}"
            out_path = out_dir / f"{tag}.json"
            if out_path.exists():
                rec = json.loads(out_path.read_text())
                if {"tail_kl_bins", "independent_f0_probe", "step_orthogonal_decomp"} <= rec.keys():
                    print(f"  [SKIP cached] {tag}: task_acc={rec['task_acc']:.3f} anchor_mc={rec['anchor_mc_avg']:.3f} kl={rec['lambada_kl']:.5f}")
                    seed_records.append(rec)
                    continue

            _trim_ram()
            model = copy.deepcopy(base_cpu).to(device)
            model.gradient_checkpointing_enable()
            kw = {}
            if base_opt == "viveka":
                kw = dict(mu=args.viveka_mu, v_floor=args.v_floor, scale_mode="median", fisher_mode=args.fisher_mode,
                          transport_v=True,
                          gate_control=gate_control, control_seed=seed + 1000,
                          probe_amp="bf16", probe_rows=16, probe_len=128, probe_ctx_len=16,
                          probe_batch_size=4, park_basis_on_cpu=(park or gate_control != "none"))
            elif base_opt == "soap":
                kw = dict(park_basis_on_cpu=park)
            elif base_opt == "anchor":
                kw = dict(beta=args.anchor_beta, probe_amp="bf16", probe_rows=16,
                          probe_len=128, probe_ctx_len=16, probe_batch_size=4,
                          park_basis_on_cpu=True)

            opt = build_optimizer(base_opt, model, lr=lr, weight_decay=0.0, mup=False, **kw)
            rng = np.random.default_rng(seed)
            t0 = time.perf_counter()
            stage = _train_with_tail_probe(
                model, opt, _shuffled_batches(train_rows, bs, pad, rng),
                steps=args.steps, grad_accum=ga, warmup_frac=0.05, bf16=True,
                device=device, probe_steps=[15, 75, args.steps], f0_factors=f0_factors,
                seed=seed, f0_scale=f0_scale, indep_f0_factors=indep_f0_factors, track_weight_l2=False,
            )
            del opt
            model.zero_grad(set_to_none=True)
            _trim_ram()
            # Compute exact ||Delta W||_2 against already-resident base_cpu (avoids +2.4GB duplicate w_before).
            w_l2 = float(np.sqrt(sum(
                float((p.detach().float().cpu() - b.detach().float()).square().sum(dtype=torch.float64))
                for p, b in zip(model.parameters(), base_cpu.parameters(), strict=True) if p.requires_grad
            )))
            stage["weight_l2_delta"] = w_l2
            model.gradient_checkpointing_disable()
            fomc_gen = evaluate_generation_task(model, tokenizer, fomc.test, fomc.score_fn, max_new_tokens=16, batch_size=16, device=device)
            comp_gen = evaluate_generation_task(model, tokenizer, comp_arith.test, comp_arith.score_fn, max_new_tokens=16, batch_size=16, device=device)
            fomc_bpb = eval_lm_bpb_and_kl(model, fomc_test_batches, tokenizer=tokenizer, device=device)["bpb"]
            comp_bpb = eval_lm_bpb_and_kl(model, comp_test_batches, tokenizer=tokenizer, device=device)["bpb"]
            mc_scores = {k: evaluate_mc_anchor(model, tokenizer, anchors[k], device)["acc"]
                         for k in ("arc_easy", "piqa", "sciq")}
            base_cpu.to(device)
            try:
                anc = _eval_metrics(model, anchor_batches, device, ref_model=base_cpu, tokenizer=tokenizer)
            finally:
                base_cpu.to("cpu")
                torch.cuda.empty_cache()

            probes_compact = [_compact_probe(pr) for pr in stage["theory_probes"]]

            dt = time.perf_counter() - t0
            rec = dict(
                arch=args.arch, variant=variant_key, base_opt=base_opt, gate_control=gate_control,
                fisher_mode=args.fisher_mode,
                lr=lr, seed=seed, steps=args.steps, wall_s=round(dt, 1),
                fomc_acc=fomc_gen["score"], fomc_bpb=fomc_bpb,
                comp_acc=comp_gen["score"], comp_bpb=comp_bpb,
                task_acc=0.5 * (fomc_gen["score"] + comp_gen["score"]),
                task_bpb=0.5 * (fomc_bpb + comp_bpb),
                anchor_mc=mc_scores,
                anchor_mc_avg=float(np.mean(list(mc_scores.values()))),
                lambada_bpb=anc["bpb"], lambada_nll=anc["token_nll"], lambada_ppl=anc["ppl"],
                lambada_kl=anc["kl"],
                train_wall_s=stage["train_wall_time_s"],
                throughput_tok_s=stage["throughput_tok_s"],
                peak_gpu_vram_gb=stage["peak_gpu_vram_bytes"] / 1e9,
                refresh_count=stage["refresh_count"],
                weight_l2_delta=stage["weight_l2_delta"],
                probe_wall_s=stage["probe_wall_time_s"],
                theory_probes=probes_compact,
                tail_kl_bins=stage["tail_kl_bins"],
                independent_f0_probe=stage["independent_f0_probe"],
                step_orthogonal_decomp=stage["step_orthogonal_decomp"],
            )
            rec = _result(rec, out_path)
            print(f"  [DONE {dt:5.1f}s] {tag}: task_acc={rec['task_acc']:.3f} task_bpb={rec['task_bpb']:.4f} | "
                  f"anchor_mc={rec['anchor_mc_avg']:.3f} LAM_bpb={rec['lambada_bpb']:.4f} exact_KL={rec['lambada_kl']:.5f}")
            seed_records.append(rec)
            del model, stage
            _trim_ram()

        # Aggregate mean ± 95% CI across seeds
        summary["variants"][variant_key] = dict(
            lr=lr, n_seeds=len(seed_records),
            task_acc=summarize_seeds([r["task_acc"] for r in seed_records]),
            task_bpb=summarize_seeds([r["task_bpb"] for r in seed_records]),
            anchor_mc_avg=summarize_seeds([r["anchor_mc_avg"] for r in seed_records]),
            lambada_bpb=summarize_seeds([r["lambada_bpb"] for r in seed_records]),
            lambada_kl=summarize_seeds([r["lambada_kl"] for r in seed_records]),
        )

    summary_path = out_dir / f"summary_{args.arch}{suffix}.json"
    _result(summary, summary_path)
    print(f"Saved Phase 3 summary -> {summary_path}")


if __name__ == "__main__":
    main()
