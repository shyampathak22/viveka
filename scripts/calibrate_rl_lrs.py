"""Select per-arm LRs on a single mixed-source GRPO stage, without loading eval splits."""

import argparse
import json
from pathlib import Path
from statistics import fmean

if __package__:
    from . import run_continual_rl as rl
else:
    import run_continual_rl as rl


def calibration_protocol():
    p = rl.read_toml(rl.CONFIG / "protocol_option_a.toml")
    p["sha256"].update(p.pop("calibration_sha256"))
    p["counts"].pop("eval")
    p.update(steps_per_task=20, anchor_examples=p["counts"]["calibration"])
    return p


def select_lrs(trials):
    """Equal domain weights; prefer lower base KL, then smaller LR for equal reward."""
    locked = {}
    for arm in sorted({t["arm"] for t in trials}):
        valid = [t for t in trials if t["arm"] == arm and t.get("status", "ok") == "ok"]
        if not valid:
            raise ValueError(f"all calibration trials collapsed for {arm}")
        best = min(valid, key=lambda t: (-t["cal_reward"], t["cal_lambada_kl"], t["lr"],
                                         t.get("anchor_beta", 0), t.get("ref_kl_beta", 0)))
        locked[arm] = {k: v for k, v in best.items() if k in rl.OPT_FIELDS or k.startswith("cal_")}
    return locked


def trial(directory, base, payloads, arm, seed, options, dry_run):
    from viveka.rl_tasks import digest, file_sha

    directory.mkdir(parents=True, exist_ok=True)
    p = base["protocol"] | options
    manifest = dict(base, protocol=p, arm=arm, seed=seed)
    plan_hash = digest(manifest)
    path = directory / "manifest.json"
    if not path.exists():
        rl.write_json(path, manifest)
    if digest(json.loads(path.read_text())) != plan_hash:
        raise ValueError(f"calibration manifest changed; choose a new output: {path}")
    stage, checksum = rl.write_stage(directory / "mixed.toml", manifest, payloads, plan_hash, arm, seed, 0)
    if dry_run:
        return

    run = directory / "prime" / f"{arm}-s{seed}"
    boundary = directory / "boundary.json"
    result = directory / "trial.json"
    identity = dict(arm=arm, seed=seed, protocol_hash=plan_hash, stage_sha256=checksum, **options)
    steps = p["steps_per_task"]
    if result.exists():
        cached = json.loads(result.read_text())
        if cached.get("status") == "collapsed":
            print(f"Cached {directory.name} (collapsed: {cached.get('collapse_reason')})", flush=True)
            return cached
        row = json.loads(boundary.read_text())
    else:
        # If evaluation was interrupted, reuse only a committed, verified final DCP.
        if not run.exists():
            try:
                rl.train_stage(stage, checksum, manifest, run=run, start_step=1, timeout_s=720)
            except rl.PolicyCollapsedError as exc:
                summary = dict(identity, status="collapsed", cal_reward=0.0, cal_lambada_kl=None,
                               collapse_reason=exc.reason, collapsed_at_step=exc.step,
                               partial_telemetry=exc.telemetry)
                rl.write_json(result, summary)
                print(f"{directory.name}: COLLAPSED at step={exc.step} ({exc.reason})", flush=True)
                return summary
        elif not (run / f"checkpoints/step_{steps}/trainer/.metadata").is_file():
            raise ValueError(f"incomplete training; move aside the unfinished run before retrying: {run}")
        row = rl.evaluate_boundary(boundary, run, plan_hash, seed, 1)
    lambada = row["anchors"]["lambada_openai"]
    summary = dict(identity, status="ok", boundary_sha256=file_sha(boundary), cal_reward=fmean(row["scores"]),
                   cal_domain_rewards=dict(zip(p["domains"], row["scores"], strict=True)),
                   cal_lambada_kl=lambada["kl"], cal_lambada_bpb=lambada["bpb"],
                   refreshes=row.get("refreshes"), geo_drift=row.get("geo_drift"))
    if result.exists():
        if json.loads(result.read_text()) != summary:
            raise ValueError(f"cached calibration trial mismatch: {result}")
        print(f"Cached {directory.name}", flush=True)
        return summary
    rl.write_json(result, summary)
    print(f"{directory.name}: reward={summary['cal_reward']:.6g}, KL={lambada['kl']:.6g}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", nargs="+", choices=rl.ARMS, default=rl.ARMS[:4])
    parser.add_argument("--lrs", nargs="+", type=float, default=[3e-6, 1e-5, 3e-5, 1e-4])
    parser.add_argument("--anchor-betas", nargs="+", type=float)
    parser.add_argument("--ref-kl-betas", nargs="+", type=float)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    cache = rl.setup_runtime(parser, args)
    p = calibration_protocol()
    beta_grids = {
        "anchor": ("anchor_beta", args.anchor_betas or [p["anchor_beta"]]),
        "adamw-kl": ("ref_kl_beta", args.ref_kl_betas or [p.get("ref_kl_beta", rl.DEFAULT_REF_KL_BETA)]),
    }
    if args.anchor_betas and "anchor" not in args.arms:
        parser.error("--anchor-betas requires the anchor arm")
    if args.ref_kl_betas and "adamw-kl" not in args.arms:
        parser.error("--ref-kl-betas requires the adamw-kl arm")
    if any(len(set(grid)) != len(grid) for grid in (args.arms, args.lrs)):
        parser.error("duplicate arms or LRs")
    try:
        for lr in args.lrs:
            rl.check_options({"lr": lr})
        for key, grid in beta_grids.values():
            if len(set(grid)) != len(grid):
                parser.error(f"duplicate {key} values")
            for beta in grid:
                rl.check_options({key: beta})
    except ValueError as e:
        parser.error(str(e))

    directory = (args.output or rl.ROOT / "results/tmp/phase5b" /
                 ("calibration-dry-run" if args.dry_run else f"calibration-s{args.seed}")).resolve()
    data = directory / "data"
    data.mkdir(parents=True, exist_ok=True)
    manifest, payloads, _ = rl.prepare(data, p, cache, calibration_only=True)
    trials = []
    for arm in args.arms:
        beta_key, betas = beta_grids.get(arm, (None, [None]))
        for lr in args.lrs:
            for beta in betas:
                options = {"lr": lr}
                name = f"{arm}-s{args.seed}-lr{lr}"
                if beta is not None:
                    options[beta_key] = beta
                    name += f"-beta{beta}"
                trials.append(trial(directory / name, manifest, payloads, arm, args.seed, options, args.dry_run))
    print(f"Validated {len(trials)} mixed-source PrimeRL configs; {directory}", flush=True)
    if not args.dry_run:
        locked = select_lrs(trials)
        rl.write_json(directory / "summary.json", {"trials": trials, "selected": locked})
        rl.write_json(directory / "lr_config_rl_cal.json", locked)


if __name__ == "__main__":
    main()
