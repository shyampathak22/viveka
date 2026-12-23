"""Option B1: four independent 50M bases, then paired Bio adaptation sweeps.

PYTHONPATH=src:. python scripts/run_option_b1_continual_pretrain.py --stage phase1
PYTHONPATH=src:. python scripts/run_option_b1_continual_pretrain.py --stage phase2 --bases muon

Use separate output directories for different protocols. Workers with disjoint
base, shift optimizer or seed filters can share one experiment directory.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

if __package__:
    from . import run_option_b2_flop_scaling as scaling
    from . import run_pretrain_audit as audit
    from .run_phase2_pareto import BASELINES, COSTS, matched_costs
else:
    import run_option_b2_flop_scaling as scaling
    import run_pretrain_audit as audit
    from run_phase2_pareto import BASELINES, COSTS, matched_costs

import torch
from torch.utils.data import ConcatDataset, Dataset

from viveka.data_mix import DOMAIN_MIX_SPEC, SingleDomainTokenDataset
from viveka.metrics import summarize_seeds
from viveka.model_mup import LADDER_PRESETS, ModernTransformer
from viveka.trainer import _result


PRESET = "scale_50m"
SHIFT_LRS = {
    "adamw": ((1e-4, 3e-4), (3e-4, 1e-3), (1e-3, 3e-3)),
    "muon": ((3e-3, 1e-3), (1e-2, 1e-3), (3e-2, 3e-3)),
    "soap": ((1e-4, 3e-4), (3e-4, 1e-3), (1e-3, 3e-3)),
    "viveka": ((3e-4, 1e-3), (1e-3, 3e-3)),
}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    scaling._common_args(p, scaling.OPTIMIZERS, [0])
    p.add_argument("--stage", choices=("phase1", "phase2", "all"), default="all")
    p.add_argument("--out-dir", type=Path, default=Path("results/option_b1_continual_pretrain"))
    p.add_argument("--phase1-tokens", type=int, default=1_000_000_000)
    p.add_argument("--phase2-tokens", type=int, default=100_000_000)
    p.add_argument("--eval-every-tokens", type=int, default=100_000_000)
    p.add_argument("--sequences-per-domain", type=int, default=20)
    p.add_argument("--bases", nargs="+", choices=scaling.OPTIMIZERS,
                   help="default: all bases, or the selected phase1 optimizers for --stage all")
    p.add_argument("--shift-optimizers", nargs="+", choices=SHIFT_LRS, default=list(SHIFT_LRS))
    p.add_argument("--viveka-mus", nargs="+", type=float, default=[1., 3., 10.])
    args = p.parse_args(argv)
    scaling._validate(p, args)
    if min(args.phase1_tokens, args.phase2_tokens, args.eval_every_tokens) < 1:
        p.error("token budgets and evaluation intervals must be positive")
    if args.sequences_per_domain < 5:
        p.error("need at least five validation sequences per domain")
    if not all(0 < mu < math.inf for mu in args.viveka_mus):
        p.error("retention strengths must be positive and finite")
    if args.bases is None:
        args.bases = args.optimizers if args.stage == "all" else list(scaling.OPTIMIZERS)
    return args


class _TokenSpan(Dataset):
    """Score [start, stop) once, padding to an accumulation boundary.

    A milestone inside a window splits its labels, preserving the original
    causal context on both sides. Neither the sampler nor the LR schedule resets.
    """

    def __init__(self, source, start, stop, rows_per_step):
        self.source, self.start, self.stop = source, start, stop
        self.first = start // source.seq_len
        self.end = math.ceil(stop / source.seq_len)
        self.rows = math.ceil((self.end - self.first) / rows_per_step) * rows_per_step

    def __len__(self):
        return self.rows

    def __getitem__(self, i):
        if not 0 <= i < self.rows:
            raise IndexError(i)
        index = self.first + i
        row = self.source[min(index, self.end - 1)]
        offset = index * self.source.seq_len
        left = 1 + max(0, self.start - offset)
        right = 1 + max(0, self.stop - offset)
        row["labels"][:left] = -100
        row["labels"][right:] = -100
        row["attention_mask"][right:] = False
        return row


def _intervals(source, targets, rows_per_step):
    spans, due = [], {}
    step = start = 0
    for stop in sorted(set(targets)):
        span = _TokenSpan(source, start, stop, rows_per_step)
        spans.append(span)
        step += len(span) // rows_per_step
        due[step] = stop
        start = stop
    return ConcatDataset(spans), due


def _save_base(model, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        try:
            torch.save({k: v.detach().float().cpu() for k, v in model.state_dict().items()}, tmp)
            tmp.close()
            Path(tmp.name).replace(path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def _digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _base_paths(args, name, seed):
    tag = f"{name}_s{seed}"
    return args.out_dir / f"phase1_{tag}.json", args.out_dir / "bases" / f"{tag}.pt"


def _train_base(cfg, train, val, due, diagnostics, device, path, checkpoint):
    torch.manual_seed(cfg["seed"])
    model = ModernTransformer(LADDER_PRESETS[PRESET]).to(device)
    opt, groups = audit._optimizer(model, cfg)
    rec = scaling._fit(model, opt, cfg, train, val, due, path=path)
    # Freeze the artifact before the audit's reversible Bio interference branch.
    _save_base(model, checkpoint)
    rec.update(groups=groups, checkpoint=str(checkpoint.relative_to(path.parent)),
               checkpoint_sha256=_digest(checkpoint))
    rec.update(audit._diagnostics(model, opt, diagnostics, device, cfg["bf16"]))
    _result(rec, path)


def _phase1(args, device, val):
    rates = scaling._locked_rates(args)
    diagnostics = None
    for seed in args.seeds:
        train = None
        for name in args.optimizers:
            cfg = scaling._config(args, PRESET, seed, name, args.phase1_tokens, rates[name])
            cfg["eval_every_tokens"] = args.eval_every_tokens
            path, checkpoint = _base_paths(args, name, seed)
            cached = scaling._cached(path, cfg)
            if cached and checkpoint.is_file() and cached["checkpoint_sha256"] == _digest(checkpoint):
                continue
            if train is None:
                rows = cfg["batch_size"] * cfg["grad_accum"]
                mix = audit._BudgetMix(args.data_dir, seed, args.seq_len, cfg["tokens"], rows)
                targets = list(range(args.eval_every_tokens, cfg["tokens"], args.eval_every_tokens))
                train, due = _intervals(mix, [*targets, cfg["tokens"]], rows)
            if diagnostics is None:
                rep_args = argparse.Namespace(**vars(args))
                rep_args.batch_size = args.batch_size or 4
                shards = {d: SingleDomainTokenDataset(args.data_dir, d, args.seq_len) for d in DOMAIN_MIX_SPEC}
                diagnostics = (audit._fixed_domain_batches(val), audit._fixed_domain_batches(shards),
                               *audit._validation(rep_args))
            print(f"[RUN] {path.stem}", flush=True)
            _train_base(cfg, train, val, due, diagnostics, device, path, checkpoint)
            if device.type == "cuda":
                audit._trim_ram()


def _shift_grid(args):
    for name in args.shift_optimizers:
        for mu in args.viveka_mus if name == "viveka" else [None]:
            for h, a in SHIFT_LRS[name]:
                tag = name + (f"_mu{mu:g}" if mu is not None else "") + f"_h{h:g}_a{a:g}"
                yield tag, name, mu, dict(hidden_lr=h, aux_lr=a)


def _shift_config(args, base, seed, digest, tag, name, mu, pair):
    cfg = scaling._config(args, PRESET, seed, name, args.phase2_tokens, pair)
    cfg.update(base=base, checkpoint_sha256=digest, base_tokens=args.phase1_tokens,
               shift_domain="bio", train_weights={"bio": 1.}, sequences_per_domain=None,
               ungated_aux=False, setting=tag)
    if name == "viveka":
        cfg["opt_kwargs"].update(mu=mu, v_floor=.1, scale_mode="median", transport_v=True,
                                 refresh_geo_tol=.05, tau_mem=.05)
    return cfg


def _train_shift(path, cfg, ref, train, val, due, device):
    model = ModernTransformer(LADDER_PRESETS[PRESET]).to(device)
    model.load_state_dict(ref.state_dict())
    opt, groups = audit._optimizer(model, cfg)
    rec = scaling._fit(model, opt, cfg, train, val, due, path=path, ref_model=ref)
    _result(dict(rec, groups=groups), path)


def _nondominated_by_seed(rows, x_key="bio_bpb", cost_key="old_4domain_kl"):
    """Keep strictly nondominated (x_key, cost_key) frontier points per seed."""
    by_seed = {}
    for r in rows:
        by_seed.setdefault(r["config"]["seed"], []).append(r)
    kept = []
    for seed_rows in by_seed.values():
        best = float("inf")
        for r in sorted(seed_rows, key=lambda rec: (rec[x_key], rec[cost_key])):
            if r[cost_key] < best:
                kept.append(r)
                best = r[cost_key]
    return kept


def _summary(records):
    runs, digests = {}, {}
    first = records[0]["config"]
    for rec in records:
        cfg = rec["config"]
        if any(cfg[k] != first[k] for k in ("data_dir", "model", "seq_len", "base_tokens", "tokens",
                                              "batch_size", "grad_accum", "bf16")):
            raise ValueError("incompatible shift protocols; use separate output directories")
        key = cfg["base"], cfg["seed"]
        if digests.setdefault(key, cfg["checkpoint_sha256"]) != cfg["checkpoint_sha256"]:
            raise ValueError(f"different checkpoints for {key}")
        runs.setdefault(cfg["base"], {}).setdefault(cfg["setting"], []).append(rec)

    points, matches = {}, {}
    for base, settings in runs.items():
        points[base], matches[base] = {}, {}
        curves = {
            name: _nondominated_by_seed(
                [r for rows in settings.values() for r in rows if r["config"]["optimizer"] == name]
            )
            for name in BASELINES
        }
        for tag, rows in settings.items():
            cfg = rows[0]["config"]
            metrics = {k: summarize_seeds([r[k] for r in rows]) for k in ("bio_bpb", *COSTS, "wall_s")}
            points[base][tag] = dict(optimizer=cfg["optimizer"], hidden_lr=cfg["hidden_lr"],
                                     aux_lr=cfg["aux_lr"], mu=cfg["opt_kwargs"].get("mu"),
                                     seeds=sorted(r["config"]["seed"] for r in rows), **metrics)
            if cfg["optimizer"] == "viveka":
                # matched_costs calls match_learning_frontier only inside each
                # same-seed baseline's nondominated Pareto range of final Bio BPBs.
                matches[base][tag] = {name: matched_costs(rows, curve)
                                      for name, curve in curves.items() if curve}
    return dict(phase2_from_base=points, matched_at_shift_bpb=matches)


def _phase2(args, device, val):
    bio = SingleDomainTokenDataset(args.data_dir, "bio", args.seq_len, split="train")
    if args.phase2_tokens > len(bio.tokens):
        raise ValueError("Bio training budget exceeds the disjoint training shard")
    targets = [math.ceil(i * args.phase2_tokens / 4) for i in range(1, 5)]
    train = None
    for base in args.bases:
        for seed in args.seeds:
            record, checkpoint = _base_paths(args, base, seed)
            if not record.is_file() or not checkpoint.is_file():
                raise FileNotFoundError(f"run --stage phase1 for {base} seed {seed} first")
            saved = json.loads(record.read_text())
            source = saved["config"]
            digest = _digest(checkpoint)
            if (saved["status"] != "complete" or saved["checkpoint_sha256"] != digest
                    or source["optimizer"] != base or source["seed"] != seed
                    or saved["train_tokens"] != args.phase1_tokens or source["train_weights"] != audit.BASE_WEIGHTS
                    or source["data_dir"] != str(args.data_dir.resolve()) or source["seq_len"] != args.seq_len
                    or source["model"] != vars(LADDER_PRESETS[PRESET])):
                raise ValueError(f"incompatible or incomplete phase1 base: {record}")
            ref = None
            for entry in _shift_grid(args):
                cfg = _shift_config(args, base, seed, digest, *entry)
                path = args.out_dir / f"phase2_from_{base}_by_{cfg['setting']}_s{seed}.json"
                if scaling._cached(path, cfg):
                    continue
                if train is None:
                    train, due = _intervals(bio, targets, cfg["batch_size"] * cfg["grad_accum"])
                    due[0] = 0
                if ref is None:
                    ref = ModernTransformer(LADDER_PRESETS[PRESET])
                    ref.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
                    ref.to(device).eval().requires_grad_(False)
                print(f"[RUN] {path.stem}", flush=True)
                _train_shift(path, cfg, ref, train, val, due, device)
                if device.type == "cuda":
                    audit._trim_ram()
    scaling._publish_summary(args.out_dir, "phase2_from_*.json", args.out_dir / "summary_phase2.json", _summary)


def main(argv=None):
    args = parse_args(argv)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    val = scaling._validation(args)
    if args.stage in ("phase1", "all"):
        _phase1(args, device, val)
    if args.stage in ("phase2", "all"):
        _phase2(args, device, val)


if __name__ == "__main__":
    main()
