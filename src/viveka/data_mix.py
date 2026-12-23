"""Document-disjoint, token-budgeted pretraining shards and their scored windows."""

import json
import math
import operator
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.utils.data import Dataset

from .metrics import compute_utf8_bytes


DOMAIN_MIX_SPEC = {
    "web": dict(weight=0.45, dataset="HuggingFaceFW/fineweb-edu", config="sample-10BT", field="text"),
    "code": dict(weight=0.20, dataset="angie-chen55/python-github-code", config=None, field="code"),
    "math": dict(weight=0.15, dataset="HuggingFaceTB/finemath", config="finemath-4plus", field="text"),
    "bio": dict(weight=0.10, dataset="ccdv/pubmed-summarization", config="document", field="article"),
    "books": dict(weight=0.10, dataset="emozilla/pg19", config=None, field="text"),
}


def _allocate(total, weights):
    """Largest remainders, ties in domain declaration order."""
    shares = np.asarray(weights, dtype=np.float64)
    if total < 1 or not np.isfinite(shares).all() or (shares <= 0).any():
        raise ValueError("positive finite weights and token/sample budget required")
    shares = shares / shares.sum() * total
    counts = np.floor(shares).astype(np.int64)
    counts[np.argsort(counts - shares, kind="stable")[:total - counts.sum()]] += 1
    return counts


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _publish(out_dir, train_tokens, val_tokens, seq_len, seed, eos, tokenizer_name, fill):
    if val_tokens < 1 or seq_len < 1 or eos is None:
        raise ValueError("positive validation budget, sequence length and an EOS token required")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    counts = _allocate(train_tokens, [s["weight"] for s in DOMAIN_MIX_SPEC.values()])
    if not counts.all():
        raise ValueError("training token budget must give each domain at least one token")
    manifest = dict(tokenizer=tokenizer_name, seq_len=seq_len, seed=seed, eos_token_id=int(eos),
                    domains={})
    # A failed stream must not publish a zero-filled but apparently valid shard.
    with TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        for domain, count in zip(DOMAIN_MIX_SPEC, counts, strict=True):
            def shard(split, size):
                return np.lib.format.open_memmap(stage / f"{split}_{domain}.npy", mode="w+",
                                                 dtype=np.uint32, shape=(int(size),))

            val, train = shard("val", val_tokens), shard("train", count)
            nbytes = fill(domain, val, train)
            val.flush()
            train.flush()
            del val, train
            meta = dict(total_utf8_bytes=int(nbytes), total_tokens=val_tokens)
            (stage / f"val_{domain}_meta.json").write_text(json.dumps(meta), encoding="utf-8")
            manifest["domains"][domain] = dict(train_tokens=int(count), **meta)
        for path in stage.iterdir():
            path.replace(out / path.name)
        path = stage / "mix_meta.json"
        path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        path.replace(out / path.name)
    return manifest


def _byte_counter(tokenizer):
    # ByteLevel BPE maps one underlying byte to one Unicode alphabet symbol.
    # This also counts a prefix cut inside a multi-byte code point correctly;
    # decoding that prefix as a string would count a replacement character.
    backend = getattr(tokenizer, "backend_tokenizer", None)
    decoder = getattr(backend, "decoder", None)
    if decoder is not None and type(decoder).__name__ == "ByteLevel":
        added = tokenizer.get_added_vocab()
        specials = set(tokenizer.all_special_ids)
        sizes = {idx: (0 if idx in specials else
                       len(token.encode("utf-8")) if token in added else len(token))
                 for token, idx in tokenizer.get_vocab().items()}
        return lambda ids: sum(sizes[idx] for idx in ids)
    return lambda ids: compute_utf8_bytes(ids, tokenizer)


def prepare_domain_mix_shards(out_dir, tokenizer_name="EleutherAI/pythia-410m",
                              train_tokens=100_000_000, val_tokens_per_domain=100_000,
                              seq_len=512, seed=0):
    """Stream documents once; discard the unused suffix of the last validation
    document. The seed determines interleaving, never validation membership.
    """
    from datasets import load_dataset
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    eos = tokenizer.eos_token_id
    count_bytes = _byte_counter(tokenizer)

    def fill(domain, val, train):
        spec = DOMAIN_MIX_SPEC[domain]
        docs = load_dataset(spec["dataset"], spec["config"], split="train", streaming=True)
        nval = ntrain = nbytes = 0
        for doc in docs:
            text = doc[spec["field"]]
            if not text:
                continue
            ids = tokenizer.encode(text, add_special_tokens=False)
            ids.append(eos)
            if nval < len(val):
                prefix = ids[:len(val) - nval]
                val[nval:nval + len(prefix)] = prefix
                nval += len(prefix)
                nbytes += count_bytes(prefix)
                continue
            prefix = ids[:len(train) - ntrain]
            train[ntrain:ntrain + len(prefix)] = prefix
            ntrain += len(prefix)
            if ntrain == len(train):
                return nbytes
        raise ValueError(f"{domain} stream exhausted: wrote {nval} validation and {ntrain} train tokens")

    return _publish(out_dir, train_tokens, val_tokens_per_domain, seq_len, seed,
                    eos, tokenizer_name, fill)


def make_synthetic_domain_shards(out_dir, train_tokens=4096, val_tokens_per_domain=128,
                                 seq_len=32, seed=0, vocab_size=64):
    """Offline fixture: EOS=0, other tokens represent one byte; domain-specific
    unigram distributions and independent draws for validation and training.
    """
    if vocab_size < 2:
        raise ValueError("vocab_size must include EOS and a text token")
    rng = np.random.default_rng(seed)

    def fill(domain, val, train):
        favorite = 1 + list(DOMAIN_MIX_SPEC).index(domain) % (vocab_size - 1)
        for arr in (val, train):
            arr[:] = rng.integers(1, vocab_size, size=len(arr), dtype=np.uint32)
            arr[::3] = favorite
            arr[11::13] = 0
        return np.count_nonzero(val)

    return _publish(out_dir, train_tokens, val_tokens_per_domain, seq_len, seed,
                    0, "synthetic-byte", fill)


class SingleDomainTokenDataset(Dataset):
    """Each item scores up to seq_len targets with a preceding context token.
    The very first context is EOS; padding on the final window is ignored.
    Thus even budget remainders contribute to the cached byte denominator.
    """

    def __init__(self, out_dir, domain, seq_len=None, *, split="train"):
        path = Path(out_dir)
        if split not in ("train", "val"):
            raise ValueError("expected a train or val shard")
        manifest = _read_json(path / "mix_meta.json")
        self.domain = domain
        self.seq_len = manifest["seq_len"] if seq_len is None else seq_len
        if self.seq_len < 1:
            raise ValueError("seq_len must be positive")
        self.eos = manifest["eos_token_id"]
        self.tokens = np.load(path / f"{split}_{domain}.npy", mmap_mode="r", allow_pickle=False)
        self.meta = _read_json(path / f"val_{domain}_meta.json") if split == "val" else None

    def __len__(self):
        return math.ceil(len(self.tokens) / self.seq_len)

    def __getitem__(self, index):
        index = operator.index(index)
        if not 0 <= index < len(self):
            raise IndexError(index)
        start = index * self.seq_len
        targets = self.tokens[start:start + self.seq_len]
        ids = torch.full((1 + self.seq_len,), self.eos, dtype=torch.long)
        ids[0] = int(self.tokens[start - 1]) if start else self.eos
        ids[1:1 + len(targets)] = torch.from_numpy(targets.astype(np.int64))
        mask = torch.arange(len(ids)) <= len(targets)
        labels = ids.masked_fill(~mask, -100)
        labels[0] = -100
        return dict(input_ids=ids, labels=labels, attention_mask=mask)


class MixedTokenDataset(Dataset):
    """Pre-interleaved index over mmap shards, with no duplicate token file.

    By default every packed window is visited once; the exact *token* mix is
    the allocated shard budget. With weights or num_samples, allocate sample
    counts by largest remainders, wrapping shorter shards deterministically.
    Pass e.g. weights={'web': 45, 'code': 20, 'math': 15, 'books': 10} to omit bio.
    """

    def __init__(self, out_dir, seq_len=None, *, seed=None, weights=None, num_samples=None):
        specs = {k: s["weight"] for k, s in DOMAIN_MIX_SPEC.items()} if weights is None else weights
        self.domains = tuple(k for k, w in specs.items() if w != 0)
        if not self.domains:
            raise ValueError("need at least one domain")
        self.datasets = [SingleDomainTokenDataset(out_dir, d, seq_len) for d in self.domains]
        counts = np.array([len(dataset) for dataset in self.datasets])
        if weights is not None or num_samples is not None:
            n = counts.sum() if num_samples is None else num_samples
            counts = _allocate(n, [specs[d] for d in self.domains])
        domain_ids = np.repeat(np.arange(len(counts), dtype=np.int32), counts)
        offsets = np.concatenate([np.arange(n) % len(ds) for n, ds in zip(counts, self.datasets)])
        if seed is None:
            seed = _read_json(Path(out_dir) / "mix_meta.json")["seed"]
        order = np.random.default_rng(seed).permutation(len(domain_ids))
        self.domain_ids, self.offsets = domain_ids[order], offsets[order]

    def __len__(self):
        return len(self.domain_ids)

    def domain_at(self, index):
        return self.domains[self.domain_ids[index]]

    def __getitem__(self, index):
        return self.datasets[self.domain_ids[index]][self.offsets[index]]
