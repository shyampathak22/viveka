"""Orchestrate Option A1 (Continual Verifiable RL) & Option A2 (2x2 FP8/Async Mismatch) on PrimeRL.

Runs seed-by-seed for fast early signal, prunes large temporary PrimeRL DCP/broadcast trees
after each completed arm JSON is verified, and continuously updates summary_option_a.json
with multi-seed means and 95% Student-t intervals.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "external/prime-rl-work"
PYTHON = WORK / ".venv/bin/python"
PROTOCOL = ROOT / "configs/continual_rl/protocol_option_a.toml"

sys.path.insert(0, str(ROOT / "src"))
from viveka.metrics import summarize_seeds


REGIMES = {
    "a1_continual_bf16_sync": dict(
        arms=("adamw", "soap", "anchor", "viveka", "viveka-rollout", "viveka-stream"),
        vllm_quantization="none",
        max_staleness=0,
    ),
    "a2_mismatch_fp8_sync": dict(
        arms=("adamw", "soap", "viveka", "viveka-rollout", "viveka-stream"),
        vllm_quantization="fp8_per_tensor",
        max_staleness=0,
    ),
    "a2_mismatch_bf16_async4": dict(
        arms=("adamw", "soap", "viveka", "viveka-rollout", "viveka-stream"),
        vllm_quantization="none",
        max_staleness=4,
    ),
    "a2_mismatch_fp8_async4": dict(
        arms=("adamw", "soap", "viveka", "viveka-rollout", "viveka-stream"),
        vllm_quantization="fp8_per_tensor",
        max_staleness=4,
    ),
}


def summarize_regime(regime_dir: Path, arms: tuple[str, ...], seeds: list[int]) -> dict:
    out = {}
    for arm in arms:
        records = []
        for s in seeds:
            p = regime_dir / f"{arm}-s{s}" / f"{arm}-s{s}.json"
            if p.is_file():
                records.append(json.loads(p.read_text()))
        if not records:
            continue
        ok = [r for r in records if r.get("status", "ok") == "ok" and "OP" in r]
        collapsed = [r for r in records if r.get("status") == "collapsed"]
        entry = dict(n_total=len(records), n_ok=len(ok), n_collapsed=len(collapsed))
        if collapsed:
            entry["collapsed_steps"] = [r.get("collapsed_at_step") for r in collapsed]
            entry["collapse_reasons"] = [r.get("collapse_reason") for r in collapsed]
        if ok:
            for key in ("After", "OP", "BWT", "FWT"):
                entry[key] = summarize_seeds([float(r[key]) for r in ok])
            entry["final_lambada_kl"] = summarize_seeds([float(r["boundaries"][-1]["anchors"]["lambada_openai"]["kl"]) for r in ok])
            entry["final_lambada_bpb"] = summarize_seeds([float(r["boundaries"][-1]["anchors"]["lambada_openai"]["bpb"]) for r in ok])
            entry["final_mc_avg"] = summarize_seeds([float(r["mc_avg"][-1]) for r in ok])
            entry["final_mc_lost"] = summarize_seeds([float(r["mc_lost"][-1]) for r in ok])
            entry["final_mc_gained"] = summarize_seeds([float(r["mc_gained"][-1]) for r in ok])
            entry["mean_mismatch_kl"] = summarize_seeds([fmean(t["unmasked_mismatch_kl"] for t in r["telemetry"]) for r in ok if r.get("telemetry")])
            entry["mean_is_masked"] = summarize_seeds([fmean(t["is_masked"] for t in r["telemetry"]) for r in ok if r.get("telemetry")])
            entry["max_staleness_seen"] = summarize_seeds([max(t["staleness_rollout_max"] for t in r["telemetry"]) for r in ok if r.get("telemetry")])
            entry["mean_entropy"] = summarize_seeds([fmean(t["entropy_mean"] for t in r["telemetry"]) for r in ok if r.get("telemetry")])
            entry["peak_vram_gib"] = summarize_seeds([max(t["peak_vram_gib"] for t in r["telemetry"]) for r in ok if r.get("telemetry")])
            refs = [r["boundaries"][-1].get("refreshes") for r in ok if r["boundaries"][-1].get("refreshes") is not None]
            if refs:
                entry["final_refreshes"] = summarize_seeds([float(x) for x in refs])
        out[arm] = entry
    return out


def write_summary(out_dir: Path, regimes: list[str], seeds: list[int]):
    summary = {"seeds": seeds, "regimes": {}}
    for name in regimes:
        rdir = out_dir / name
        if rdir.is_dir():
            summary["regimes"][name] = summarize_regime(rdir, REGIMES[name]["arms"], seeds)
    tmp = out_dir / "summary_option_a.json.tmp"
    tmp.write_text(json.dumps(summary, indent=2) + "\n")
    tmp.replace(out_dir / "summary_option_a.json")


def run_one(out_dir: Path, regime: str, arm: str, seed: int, lr_config: Path, steps_per_task: int | None, keep_prime: bool):
    spec = REGIMES[regime]
    run_dir = out_dir / regime / f"{arm}-s{seed}"
    result = run_dir / f"{arm}-s{seed}.json"
    if result.is_file():
        print(f"[SKIP cached] {regime}/{arm}-s{seed}", flush=True)
        return
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    prime_run = run_dir / "prime"

    cmd = [
        str(PYTHON), "-u", str(ROOT / "scripts/run_continual_rl.py"),
        "--protocol", str(PROTOCOL),
        "--lr-config", str(lr_config),
        "--arm", arm,
        "--seed", str(seed),
        "--vllm-quantization", spec["vllm_quantization"],
        "--max-staleness", str(spec["max_staleness"]),
        "--output", str(run_dir),
    ]
    if steps_per_task is not None:
        cmd.extend(["--steps-per-task", str(steps_per_task)])
    print(f"\n=== [OPTION A] {regime} | {arm} | seed={seed} ===", flush=True)
    t0 = time.perf_counter()
    subprocess.run(cmd, cwd=ROOT, check=True)
    dt = time.perf_counter() - t0
    if not result.is_file():
        raise RuntimeError(f"expected result JSON missing after run: {result}")
    rec = json.loads(result.read_text())
    st = rec.get("status", "ok")
    if st == "ok":
        kl = rec["boundaries"][-1]["anchors"]["lambada_openai"]["kl"]
        mis = fmean(t["unmasked_mismatch_kl"] for t in rec["telemetry"]) if rec.get("telemetry") else 0.0
        print(f"[DONE {dt/60:.1f}m] {regime}/{arm}-s{seed}: OP={rec['OP']:.4f} After={rec['After']:.4f} BWT={rec['BWT']:+.4f} KL={kl:.6f} MC_lost={rec['mc_lost'][-1]} misKL={mis:.5f}", flush=True)
    else:
        print(f"[COLLAPSED {dt/60:.1f}m] {regime}/{arm}-s{seed}: stage={rec.get('collapsed_stage')} step={rec.get('collapsed_at_step')} ({rec.get('collapse_reason')})", flush=True)
    if not keep_prime and prime_run.exists():
        shutil.rmtree(prime_run, ignore_errors=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lr-config", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, default=ROOT / "results/option_a_rl/headline")
    p.add_argument("--regimes", nargs="+", choices=list(REGIMES), default=list(REGIMES))
    p.add_argument("--arms", nargs="+", help="optional subset of arms to execute; summary always covers all arms/seeds present")
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--steps-per-task", type=int, default=40)
    p.add_argument("--keep-prime", action="store_true")
    args = p.parse_args()

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0,1":
        p.error("Option A PrimeRL requires CUDA_VISIBLE_DEVICES=0,1")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.lr_config, args.out_dir / "lr_config_locked.json")
    all_seeds = sorted(set(args.seeds) | set(range(max(args.seeds) + 1)))

    for regime in args.regimes:
        selected = [a for a in REGIMES[regime]["arms"] if not args.arms or a in args.arms]
        for seed in args.seeds:
            for arm in selected:
                run_one(args.out_dir, regime, arm, seed, args.lr_config, args.steps_per_task, args.keep_prime)
                write_summary(args.out_dir, list(REGIMES), all_seeds)
    print(f"\nOption A suite complete! Summary: {args.out_dir / 'summary_option_a.json'}", flush=True)


if __name__ == "__main__":
    main()
