"""Run CPU pretraining probes or paired post-training interventions.

PYTHONPATH=src python scripts/run_mech_interp.py --mode pretrain-50m --device cpu
PYTHONPATH=src python scripts/run_mech_interp.py --mode posttrain-pair \
    --base-ckpt base/ --adapted-ckpt tuned/ --base-batches base.pt --task-batches task.pt
"""

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from viveka.data_mix import DOMAIN_MIX_SPEC, SingleDomainTokenDataset
from viveka.mech_interp import analyze_domain_representations, analyze_posttrain_mechanisms
from viveka.metrics import summarize_seeds
from viveka.model_mup import LADDER_PRESETS, ModernTransformer, MuPConfig


SEEDS = range(5)
OPTIMIZERS = ("muon", "viveka")


def _load(path: Path, device: str, preset: str, config: Path | None = None) -> nn.Module:
    """Local HF directory, or a strict state dict plus preset/explicit configuration."""
    if path.is_dir():
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True)
        return model.to(device).eval()
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file
        state = load_file(path, device="cpu")
    else:
        state = torch.load(path, map_location="cpu", weights_only=True)
    cfg = state.get("config")
    if config is not None:
        cfg = json.loads((config / "config.json" if config.is_dir() else config).read_text())
    if cfg and "model_type" in cfg:
        from transformers import AutoConfig, AutoModelForCausalLM
        hf = AutoConfig.for_model(**cfg)
        model = AutoModelForCausalLM.from_config(hf)
    else:
        model = ModernTransformer(MuPConfig(**cfg) if cfg else LADDER_PRESETS[preset])
    weights = state.get("state_dict", state.get("model_state_dict", state.get("model", state)))
    model.load_state_dict(weights, strict=True)
    return model.to(device).eval()


def _validation(args: argparse.Namespace) -> tuple[dict, dict]:
    """Non-overlapping whole windows spread deterministically across each shard."""
    batches, indices = {}, {}
    for d in DOMAIN_MIX_SPEC:
        ds = SingleDomainTokenDataset(args.data_dir, d, args.seq_len, split="val")
        available = len(ds.tokens) // args.seq_len
        if not 5 <= args.sequences_per_domain <= available:
            raise ValueError(f"need 5..{available} full validation sequences per domain for {d}")
        indices[d] = np.linspace(0, available - 1, args.sequences_per_domain, dtype=int).tolist()
        # Skip the extra context token supplied for shifted-label scoring.
        ids = torch.stack([ds[j]["input_ids"][1:] for j in indices[d]])
        batches[d] = list(ids.split(args.batch_size))
    return batches, indices


def _flatten(layer: dict, prefix: str = "") -> dict[str, float]:
    fields = {}
    for key, value in layer.items():
        if key == "layer":
            continue
        if isinstance(value, dict):
            fields.update(_flatten(value, f"{prefix}{key}."))
        elif isinstance(value, (float, int)):
            fields[prefix + key] = value
    return fields


def _summary(runs: list[dict], seeds: list[int] | range = SEEDS) -> dict:
    """One observation per seed; never treat layers, folds or units as replicates."""
    seeds = list(seeds)
    lookup = {(r["optimizer"], r["seed"]): [_flatten(layer) for layer in r["layers"]] for r in runs}
    expected = {(opt, seed) for opt in OPTIMIZERS for seed in seeds}
    if set(lookup) != expected or len(runs) != len(expected):
        raise ValueError(f"expected exactly {len(seeds)} matched Muon/Viveka seed pairs")
    example = lookup["muon", seeds[0]]
    if any(len(layers) != len(example) for layers in lookup.values()):
        raise ValueError("inconsistent depth")

    def compare(index: int | None) -> dict:
        out = {}
        for key in example[0]:
            def value(layers: list[dict]) -> float:
                if index is not None:
                    return layers[index][key]
                return math.fsum(row[key] for row in layers) / len(layers)

            muon, viveka = ([value(lookup[opt, s]) for s in seeds] for opt in OPTIMIZERS)
            paired = [v - m for m, v in zip(muon, viveka, strict=True)]
            out[key] = dict(muon=summarize_seeds(muon), viveka=summarize_seeds(viveka),
                            viveka_minus_muon=summarize_seeds(paired))
        return out

    return dict(layer_mean=compare(None), layers=[compare(i) for i in range(len(example))])


def _pretrain(args: argparse.Namespace) -> dict:
    seeds = list(getattr(args, "seeds", None) or SEEDS)
    preset = getattr(args, "preset", "scale_50m") or "scale_50m"
    paths = {(opt, s): args.checkpoint_dir / f"{preset}_p1_{opt}_s{s}_ckpt.pt"
             for s in seeds for opt in OPTIMIZERS}
    missing = [p.name for p in paths.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"missing {len(missing)}/{len(paths)} Phase 1 weights under {args.checkpoint_dir}: "
                                + ", ".join(missing) + ". Restore the .pt files or set --checkpoint-dir.")
    batches, indices = _validation(args)
    runs = []
    for (opt, seed), path in paths.items():
        start = time.perf_counter()
        model = _load(path, args.device, preset)
        analysis = analyze_domain_representations(
            model, batches, tokens_per_sequence=args.tokens_per_sequence, return_neurons=False)
        del model
        runs.append(dict(optimizer=opt, seed=seed, checkpoint=str(path), **analysis))
        print(f"{path.name}: {time.perf_counter() - start:.1f}s", flush=True)
    summary = _summary(runs, seeds=seeds)
    for key, stats in summary["layer_mean"].items():
        if key.startswith("trained."):
            delta = stats["viveka_minus_muon"]
            print(f"{key}: Muon {stats['muon']['mean']:.7g}, Viveka {stats['viveka']['mean']:.7g}, "
                  f"paired Δ {delta['mean']:.7g} [{delta['ci_low']:.7g}, {delta['ci_high']:.7g}]")
    return dict(
        preset=preset, phase=1, device=args.device, seeds=seeds,
        data_dir=str(args.data_dir), split="val", seq_len=args.seq_len, batch_size=args.batch_size,
        window_indices=indices, held_out="bio", runs=runs, summary=summary,
        protocol=dict(
            probe="5 contiguous stratified folds, train-centered dual ridge on sequence means",
            token_pr="centered post-block states, midpoint of each within-sequence stratum",
            position0_mass="first shard-window token; exclude query 0; no inserted BOS",
            outlier_ratio="global max abs / global RMS over live tokens and channels",
            ci=f"two-sided 95% Student-t, df={len(seeds) - 1}; pair by seed after averaging layers; unadjusted",
        ),
    )


def _posttrain(args: argparse.Namespace) -> dict:
    def batches(path: Path) -> Any:
        if path.suffix == ".npy":
            data = torch.as_tensor(np.load(path, allow_pickle=False), dtype=torch.long)
        else:
            data = torch.load(path, map_location="cpu", weights_only=True)
        if isinstance(data, torch.Tensor) and data.ndim == 2:
            return list(data.split(args.batch_size))
        return data

    base = _load(args.base_ckpt, args.device, args.preset, args.config)
    adapted = _load(args.adapted_ckpt, args.device, args.preset, args.config)
    special = set(args.special_ids)
    bos = args.bos_id
    if args.tokenizer:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
        special.update(tok.all_special_ids)
        special.update(range(len(tok), base.config.vocab_size))
        if bos is None:
            bos = tok.bos_token_id
    result = analyze_posttrain_mechanisms(
        base, adapted, batches(args.base_batches), batches(args.task_batches),
        top_k=args.top_k, bos_id=bos, special_ids=special, seed=args.seed,
        induction_length=args.induction_length, repeats=args.repeats,
    )
    return dict(base_checkpoint=str(args.base_ckpt), adapted_checkpoint=str(args.adapted_ckpt),
                base_batches=str(args.base_batches), task_batches=str(args.task_batches),
                device=args.device, special_ids=sorted(special), **result)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", required=True, choices=["pretrain-50m", "posttrain-pair"])
    p.add_argument("--device", default="cpu")
    p.add_argument("--output", type=Path)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--threads", type=int, default=4, help="CPU intra-op threads")
    pre = p.add_argument_group("pretrain-50m")
    pre.add_argument("--checkpoint-dir", type=Path, default=Path("results/phase5_pretrain_ladder/scale_50m"))
    pre.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    pre.add_argument("--data-dir", type=Path, default=Path("data/pretrain_mix_250m"))
    pre.add_argument("--sequences-per-domain", type=int, default=20)
    pre.add_argument("--seq-len", type=int, default=512, help="match Phase 1 context length by default")
    pre.add_argument("--tokens-per-sequence", type=int, default=16, help="samples for token PR only")
    post = p.add_argument_group("posttrain-pair")
    for side in ("base", "adapted"):
        post.add_argument(f"--{side}-ckpt", f"--{side}-checkpoint", type=Path,
                          help="local HF model directory or .pt/.safetensors state dict")
    for side in ("base", "task"):
        post.add_argument(f"--{side}-batches", type=Path, help=".pt token batches or [N,L] .npy IDs")
    post.add_argument("--preset", default="scale_50m", choices=LADDER_PRESETS)
    post.add_argument("--config", type=Path, help="MuPConfig JSON or local HF config for raw state dicts")
    post.add_argument("--top-k", type=int, default=16)
    post.add_argument("--tokenizer", type=Path, help="local HF tokenizer for induction exclusions")
    post.add_argument("--special-ids", type=int, nargs="*", default=[])
    post.add_argument("--bos-id", type=int)
    post.add_argument("--induction-length", type=int, default=32)
    post.add_argument("--repeats", type=int, default=8)
    post.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    if args.batch_size < 1 or args.threads < 1:
        p.error("batch-size and threads must be positive")
    if torch.device(args.device).type == "cpu":
        torch.set_num_threads(args.threads)
    try:
        if args.mode == "pretrain-50m":
            name, result = "scale_50m_pretrain_domains", _pretrain(args)
        else:
            if not all((args.base_ckpt, args.adapted_ckpt, args.base_batches, args.task_batches)):
                p.error("posttrain-pair requires --base-ckpt --adapted-ckpt --base-batches --task-batches")
            name, result = "posttrain_pair", _posttrain(args)
    except (FileNotFoundError, ValueError) as e:
        p.error(str(e))
    output = args.output or Path(f"results/mech_interp/{name}.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
