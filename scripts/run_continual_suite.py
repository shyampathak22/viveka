"""Phase 4: N×N continual learning suites (A: TRACE Heterogeneous,
B: Compositional 8-task, C: Hybrid 10-task, D: Long Horizon 24-task).

Runs 5+ seeds per (architecture, suite, optimizer/fisher_mode), recording the full
(N+1)×N capability matrix R[t, k], answer bpb matrix, OP, BWT, FWT, exact base KL,
general anchor capability, and Fisher circuit reclamation trajectories.
"""

import argparse
import ctypes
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

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from viveka.metrics import summarize_seeds
from viveka.suites import (
    load_general_anchors,
    load_suite_compositional,
    load_suite_heterogeneous,
    load_suite_hybrid,
    load_suite_long_horizon,
    tokenize_sft_examples,
)
from viveka.trainer import _result, run_continual_sequence

ARCH_REPOS = {
    "smollm2-360m": "HuggingFaceTB/SmolLM2-360M",
    "pythia-410m": "EleutherAI/pythia-410m",
    "qwen3-0.6b": "PrimeIntellect/Qwen3-0.6B",
}
DEFAULT_METHODS = ["adamw", "muon", "soap", "anchor", "viveka_evolving", "viveka_fixed", "viveka_accumulated"]
STREAM_METHODS = ["viveka_stream_evolving", "viveka_stream_accumulated"]
METHODS = DEFAULT_METHODS + [
    "viveka", "anchor_stream", *STREAM_METHODS, "sst", "sst_r10", "anchor_stream_matched",
    "conatural_stream_accumulated", "conatural_adam_stream_accumulated",
]


def load_suite(name: str, *, seed: int, max_train: int, max_eval: int, max_test: int):
    if name == "heterogeneous":
        return load_suite_heterogeneous(split_size=1000, seed=seed, max_train=max_train, max_eval=max_eval, max_test=max_test)
    if name == "compositional":
        return load_suite_compositional(n_train=max_train, n_eval=max_eval, n_test=max_test, seed=seed)
    if name == "hybrid":
        return load_suite_hybrid(split_size=1000, seed=seed, max_train=max_train, max_eval=max_eval, max_test=max_test)
    if name == "long_horizon":
        return load_suite_long_horizon(n_train=max_train, n_eval=max_eval, n_test=max_test, seed=seed)
    raise ValueError(f"Unknown suite {name}")


def _cohort_summary(records, key):
    # A seed with no newly acquired items has no defined retention rate.
    values = [v for rec in records if (v := rec["cohorts"].get(key)) is not None]
    return summarize_seeds(values) if values else None


def _horizon_summary(records):
    """Equal task weights; difference within each seed before summarizing."""
    windows = []
    for rec in records:
        r = rec["R"]  # Row zero is the base, not the first post-task score.
        early, middle, late = (sum(r[k + 1][k] for k in range(i, i + 8)) / 8 for i in (0, 8, 16))
        final = sum(r[-1][:8]) / 8
        windows.append(dict(after_early=early, after_middle=middle, after_late=late,
                            after_late_minus_early=late - early, final_early=final, early_bwt=final - early))
    return {key: summarize_seeds([row[key] for row in windows]) for key in windows[0]}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arch", type=str, required=True, choices=list(ARCH_REPOS))
    p.add_argument("--suite", required=True, choices=["heterogeneous", "compositional", "hybrid", "long_horizon"])
    p.add_argument("--lr-config", type=Path, required=True)
    p.add_argument("--methods", nargs="+", choices=METHODS)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--steps-per-task", type=int, default=200)
    p.add_argument("--max-train", type=int, help="Examples per task (default 1000; long_horizon 512)")
    p.add_argument("--max-eval", type=int, help="Examples per task (default 128; long_horizon 64)")
    p.add_argument("--max-test", type=int, help="Examples per task (default 128; long_horizon 64)")
    p.add_argument("--eval-split", type=str, default="test", choices=["eval", "test"])
    p.add_argument("--max-seq-len", type=int, default=512)
    p.add_argument("--max-new-tokens", type=int, default=None, help="Override each task's generation budget")
    p.add_argument("--viveka-mu", type=float, default=10.0)
    p.add_argument("--v-floor", type=float, default=0.5)
    p.add_argument("--transport-v", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--refresh-geo-tol", type=float, default=0.002)
    p.add_argument("--tau-mem", type=float, default=0.005)
    p.add_argument("--boundary-refresh", choices=["none", "self_probe", "live_stream"], default="none")
    p.add_argument("--boundary-beta", type=float, default=None,
                   help="Override both evolving and accumulated boundary weights (default: method-specific)")
    p.add_argument("--anchor-beta", type=float, default=1e5)
    p.add_argument("--sst-rank-frac", type=float, default=0.99)
    p.add_argument("--sst-refresh-every", type=int, default=None)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--out-dir", type=Path, default=Path("results/phase4_continual"))
    args = p.parse_args(argv)
    long_horizon = args.suite == "long_horizon"
    if args.methods is None:
        args.methods = ["adamw", "soap", *STREAM_METHODS] if long_horizon else DEFAULT_METHODS
    defaults = (512, 64, 64) if long_horizon else (1000, 128, 128)
    for key, default in zip(("max_train", "max_eval", "max_test"), defaults):
        if getattr(args, key) is None:
            setattr(args, key, default)
    return args


def _method_settings(method, args, lr_map, park):
    opt_name = method.partition("_")[0]
    # Prefer calibrated method/optimizer rates. Older maps have only the parent baselines.
    lr_key = method if method in lr_map else opt_name
    if lr_key not in lr_map:
        lr_key = {"sst": "adamw", "conatural": "viveka"}.get(opt_name, opt_name)
    lr = float(lr_map[lr_key])
    boundary_refresh = "none"
    opt_kwargs = {}
    if opt_name in ("viveka", "conatural"):
        fisher_mode = method.rsplit("_", 1)[-1] if method != "viveka" else "evolving"
        boundary_refresh = "live_stream" if "_stream_" in method else args.boundary_refresh
        opt_kwargs = dict(
            mu=args.viveka_mu, scale_mode="median", fisher_mode=fisher_mode,
            tau_mem=args.tau_mem, refresh_geo_tol=args.refresh_geo_tol,
            probe_amp="bf16", probe_rows=16, probe_len=128, probe_ctx_len=16,
            probe_batch_size=4, park_basis_on_cpu=park,
        )
        if opt_name == "viveka":
            opt_kwargs.update(v_floor=args.v_floor, transport_v=args.transport_v)
        else:
            opt_kwargs.update(use_adam_norm=method.startswith("conatural_adam_"))
    elif opt_name == "sst":
        opt_kwargs = dict(rank_frac=args.sst_rank_frac, park_basis_on_cpu=park,
                          refresh_every=10 if method == "sst_r10" else args.sst_refresh_every)
    elif opt_name == "soap":
        opt_kwargs = dict(park_basis_on_cpu=park)
    elif opt_name == "anchor":
        boundary_refresh = "live_stream" if method.startswith("anchor_stream") else args.boundary_refresh
        opt_kwargs = dict(beta=args.anchor_beta, probe_amp="bf16", probe_rows=16,
                          probe_len=128, probe_ctx_len=16, probe_batch_size=4,
                          park_basis_on_cpu=True)
        if method == "anchor_stream_matched":
            opt_kwargs.update(intra_task_refresh=True, fisher_mode="accumulated",
                              refresh_geo_tol=args.refresh_geo_tol)
    return opt_name, lr, opt_kwargs, boundary_refresh


def main():
    args = parse_args()
    torch.set_float32_matmul_precision("high")
    device = torch.device(args.device)
    repo = ARCH_REPOS[args.arch]
    bs = 2 if args.arch == "qwen3-0.6b" else 4
    ga = max(1, 16 // bs)
    park = args.arch == "qwen3-0.6b"

    lr_map = json.loads(args.lr_config.read_text())
    out_dir = args.out_dir / args.arch / args.suite
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(repo)
    anchors = load_general_anchors(n=64, seed=0, split_role="eval")
    lam_batch = tokenize_sft_examples(anchors["lambada_openai"], tokenizer, max_length=256)
    anchor_batches = [
        dict(input_ids=lam_batch.input_ids[i:i + bs], labels=lam_batch.labels[i:i + bs],
             attention_mask=lam_batch.attention_mask[i:i + bs])
        for i in range(0, len(lam_batch.input_ids), bs)
    ]
    mc_anchors = {k: anchors[k] for k in ("arc_easy", "piqa", "sciq")}

    def model_fn():
        m = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.float32)
        m.gradient_checkpointing_enable()
        return m

    mu_suffix = f"_mu{args.viveka_mu:g}" if args.viveka_mu != 10.0 else ""
    summary = {"arch": args.arch, "suite": args.suite, "methods": {}}
    for method in args.methods:
        opt_name, lr, opt_kwargs, boundary_refresh = _method_settings(method, args, lr_map, park)
        method_key = method + mu_suffix if opt_name in ("viveka", "conatural") else method

        config = dict(lr=lr, opt_kwargs=opt_kwargs, steps_per_task=args.steps_per_task,
                      max_seq_len=args.max_seq_len, max_new_tokens=args.max_new_tokens,
                      max_train=args.max_train, max_eval=args.max_eval, max_test=args.max_test,
                      eval_split=args.eval_split, boundary_refresh=boundary_refresh,
                      boundary_beta=args.boundary_beta if boundary_refresh != "none" else None)
        seed_recs = []
        for seed in args.seeds:
            tag = f"{args.arch}_{args.suite}_{method_key}_s{seed}"
            out_path = out_dir / f"{tag}.json"
            if out_path.exists():
                rec = json.loads(out_path.read_text())
                if rec.get("config") == config:
                    print(f"  [SKIP cached] {tag}: OP={rec['OP']:.3f} BWT={rec['BWT']:+.3f} FWT={rec['FWT']:+.3f} final_KL={rec['base_kl'][-1]:.4f}")
                    seed_recs.append(rec)
                    continue

            gc.collect()
            torch.cuda.empty_cache()
            suite = load_suite(args.suite, seed=seed, max_train=args.max_train,
                               max_eval=args.max_eval, max_test=args.max_test)
            t0 = time.perf_counter()
            rec = run_continual_sequence(
                model_fn, tokenizer, suite,
                opt_name=opt_name, lr=lr, opt_kwargs=opt_kwargs,
                steps_per_task=args.steps_per_task, batch_size=bs, grad_accum=ga,
                max_seq_len=args.max_seq_len, max_new_tokens=args.max_new_tokens,
                seed=seed, device=device, eval_anchor_batches=anchor_batches,
                eval_mc_anchors=mc_anchors,
                collect_theory_probes=False,
                collect_fisher_snapshots=(opt_name in ("viveka", "conatural")),
                snapshot_top_k=16, bf16=True, eval_split=args.eval_split,
                boundary_refresh=boundary_refresh, boundary_beta=config["boundary_beta"],
            )
            rec["config"] = config
            _result(rec, out_path)
            dt = time.perf_counter() - t0
            print(f"  [DONE {dt:6.1f}s] {tag}: OP={rec['OP']:.3f} BWT={rec['BWT']:+.3f} "
                  f"FWT={rec['FWT']:+.3f} final_KL={rec['base_kl'][-1]:.4f}")
            seed_recs.append(rec)
            _trim_ram()

        summary["methods"][method_key] = dict(
            lr=lr, n_seeds=len(seed_recs),
            OP=summarize_seeds([r["OP"] for r in seed_recs]),
            BWT=summarize_seeds([r["BWT"] for r in seed_recs]),
            FWT=summarize_seeds([r["FWT"] for r in seed_recs]),
            after_mean=_cohort_summary(seed_recs, "after_mean"),
            continuously_retained_rate=_cohort_summary(seed_recs, "continuously_retained_rate"),
            anchor_lost=_cohort_summary(seed_recs, "anchor_lost"),
            anchor_gained=_cohort_summary(seed_recs, "anchor_gained"),
            total_refreshes=summarize_seeds([r["total_refreshes"] for r in seed_recs]),
            final_base_kl=summarize_seeds([r["base_kl"][-1] for r in seed_recs]),
            final_anchor_bpb=summarize_seeds([r["anchor_bpb"][-1] for r in seed_recs]),
            peak_gpu_vram_gb=summarize_seeds([max(s.get("peak_gpu_vram_bytes", 0) for s in r["stages"]) / 1e9 for r in seed_recs]),
            throughput_tok_s=summarize_seeds([
                sum(s.get("train_tokens", 0) for s in r["stages"]) / max(sum(s.get("train_wall_time_s", 0.0) for s in r["stages"]), 1e-9)
                for r in seed_recs
            ]),
            total_train_wall_s=summarize_seeds([sum(s.get("train_wall_time_s", 0.0) for s in r["stages"]) for r in seed_recs]),
            total_probe_wall_s=summarize_seeds([sum(s.get("probe_wall_time_s", 0.0) for s in r["stages"]) for r in seed_recs]),
        )
        if args.suite == "long_horizon":
            summary["methods"][method_key].update(_horizon_summary(seed_recs))

    summary_path = out_dir / f"summary_{args.arch}_{args.suite}{mu_suffix}.json"
    _result(summary, summary_path)
    print(f"Saved Phase 4 summary -> {summary_path}")


if __name__ == "__main__":
    main()
