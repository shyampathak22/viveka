"""Build deterministic, document-disjoint 5-domain pretraining shards (Option 1)."""

import argparse
import time
from pathlib import Path

from viveka.data_mix import DOMAIN_MIX_SPEC, prepare_domain_mix_shards


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", type=Path, default=Path("data/pretrain_mix_250m"))
    p.add_argument("--tokenizer", type=str, default="EleutherAI/pythia-410m")
    p.add_argument("--train-tokens", type=int, default=250_000_000)
    p.add_argument("--val-tokens-per-domain", type=int, default=100_000)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    print(f"Preparing 5-domain mix -> {args.out_dir} ({args.train_tokens:,} train tokens, "
          f"{args.val_tokens_per_domain:,} val tokens/domain, tokenizer={args.tokenizer})")
    for dom, spec in DOMAIN_MIX_SPEC.items():
        print(f"  {dom:6s}: weight={spec['weight']:.2f}  dataset={spec['dataset']} ({spec['config']})")
    t0 = time.perf_counter()
    manifest = prepare_domain_mix_shards(
        args.out_dir,
        tokenizer_name=args.tokenizer,
        train_tokens=args.train_tokens,
        val_tokens_per_domain=args.val_tokens_per_domain,
        seq_len=args.seq_len,
        seed=args.seed,
    )
    dt = time.perf_counter() - t0
    print(f"Done in {dt:.1f}s! Domains:")
    for dom, info in manifest["domains"].items():
        print(f"  {dom:6s}: train={info['train_tokens']:,} tok | val={info['total_tokens']:,} tok ({info['total_utf8_bytes']:,} UTF-8 bytes)")


if __name__ == "__main__":
    main()
