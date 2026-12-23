"""Finite, local single-turn variants of the PrimeRL examples, shared by train and eval."""

import hashlib
import itertools
import json
import random
import re
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path

DOMAINS = ("reverse-text", "alphabet-sort", "gsm8k")
REVERSE_REV = "b6dc8a0d8c9f59cbd4b38c490aed11f5a31c8c7f"
AUTHORS_REV = "0e40e1b9757a0ade897150fea26e9ca2205fb384"
GSM_REV = "740312add88f781978c0658806c59bc2815b9866"
MODEL_REV = "15aba67c8ec68aeac96f57ba7e31d373564ee03c"
MODEL = "PrimeIntellect/Qwen3-0.6B"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def file_sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def prompt_hash(prompt):
    return digest(" ".join(unicodedata.normalize("NFKC", prompt).casefold().split()))


def score(domain, answer, text):
    """Reverse and first-turn sort match v1 rewards; GSM uses strict integer EM."""
    if domain == "reverse-text":
        m = re.search(r"<reversed_text>(.*?)</reversed_text>", text, re.DOTALL)
        return SequenceMatcher(None, m[1].strip() if m else "", answer).ratio()
    if domain == "alphabet-sort":
        attempts = []
        for value in re.findall(r"<alphabetical_sorted>(.*?)</alphabetical_sorted>", text, re.DOTALL):
            pred = "\n".join(s.strip().lower() for s in value.splitlines() if s.strip())
            attempts.append(SequenceMatcher(None, pred, answer.lower()).ratio() ** 4)
        if not attempts or any(a >= b for a, b in itertools.pairwise(attempts)):
            return 0.
        return attempts[-1]
    if domain == "gsm8k":
        m = re.search(r"(?:^|\n)\s*####\s*(-?(?:\d{1,3}(?:,\d{3})+|\d+))\s*\Z", text)
        return float(m is not None and m[1].replace(",", "") == answer)
    raise ValueError(domain)


def validate_splits(splits, *, calibration_only=False):
    """Reject reused source facts, even when the presentation or the row id changes."""
    seen = {k: set() for k in ("id", "key", "prompt_hash")}
    required = {"train", "calibration"} if calibration_only else {"train", "calibration", "eval"}
    if set(splits) != required:
        raise ValueError(f"expected splits: {sorted(required)}")
    for rows in splits.values():
        if not rows:
            raise ValueError("empty split")
        for row in rows:
            if row["prompt_hash"] != prompt_hash(row["prompt"]):
                raise ValueError("prompt hash mismatch")
            for field, values in seen.items():
                if row[field] in values:
                    raise ValueError(f"overlapping {field}: {row['id']}")
                values.add(row[field])
    return digest(splits)


def _candidates(domain, root, cache, test):
    import pyarrow.parquet as pq

    if domain == "reverse-text":
        path = root / "data/continual_rl/reverse-text.parquet"
        if file_sha(path) != "3cff91965e9de35d04a1d9297535bd13f8268aa38201abec97b6a5d94e7dabe2":
            raise ValueError("wrong Reverse-Text-RL parquet")
        for i, text in enumerate(pq.read_table(path)["prompt"].to_pylist()):
            if 8 <= len(text) <= 80 and text == text.strip():
                prompt = ("Reverse the text character-by-character. Put your answer in "
                          "<reversed_text> tags.\n\n" + text)
                yield f"{REVERSE_REV}:{i}", text, prompt, text[::-1]
    elif domain == "alphabet-sort":
        path = (cache / "datasets--kalomaze--alphabetic-arxiv-authors-it1/snapshots"
                / AUTHORS_REV / "alphabetic_names.jsonl")
        with path.open() as f:
            for i, line in enumerate(f):
                names = [s.replace(" ", "") for s in json.loads(line)["names"][:3]]
                if len(names) != 3 or not all(re.fullmatch("[A-Z][a-z]+[A-Z][a-z]+", s) for s in names):
                    continue
                first = [re.match("[A-Z][a-z]+", s)[0] for s in names]
                if len(set(first)) != 3 or first == sorted(first):
                    continue
                ordered = [s for _, s in sorted(zip(first, names))]
                prompt = (f"Sort these names in alphabetical order by FIRST name: {', '.join(names)}\n\n"
                          "Use exactly this format:\n<alphabetical_sorted>\nName1\nName2\nName3\n"
                          "</alphabetical_sorted>")
                yield f"{AUTHORS_REV}:{i}", " ".join(ordered), prompt, "\n".join(ordered)
    elif domain == "gsm8k":
        part = "test" if test else "train"
        path = (cache / "datasets--openai--gsm8k/snapshots" / GSM_REV / "main"
                / f"{part}-00000-of-00001.parquet")
        for i, row in enumerate(pq.read_table(path).to_pylist()):
            text = row["question"].strip()
            answer = row["answer"].split("####")[-1].strip().replace(",", "")
            if len(text) <= 220 and re.fullmatch(r"-?\d+", answer):
                prompt = ("Solve this math problem briefly. End with a line containing only "
                          "'#### ' and the integer answer (for example, #### 42).\n\n" + text)
                yield f"{GSM_REV}:{part}:{i}", text, prompt, answer
    else:
        raise ValueError(domain)


def make_splits(domain, root, cache, counts, seed, *, calibration_only=False):
    """Use separate source splits where available. Never use the arm/rollout seed here."""
    result, seen = {}, set()
    parts = ("train", "calibration") if calibration_only else ("train", "calibration", "eval")
    for test in ((False, True) if domain == "gsm8k" and not calibration_only else (False,)):
        pool = []
        for source, fact, prompt, answer in _candidates(domain, root, cache, test):
            key = prompt_hash(fact)
            if key in seen:
                continue
            seen.add(key)
            pool.append({"id": source, "key": key, "prompt": prompt, "answer": answer, "prompt_hash": prompt_hash(prompt)})
            if len(pool) >= 4096:
                break
        random.Random(f"{seed}:{domain}:{test}").shuffle(pool)
        for split in parts:
            if test != (domain == "gsm8k" and split == "eval"):
                continue
            n = counts[split]
            if n <= 0 or n > len(pool):
                raise ValueError(f"insufficient unique {domain} rows for {split} ({len(pool)} available)")
            result[split], pool = pool[:n], pool[n:]
    validate_splits(result, calibration_only=calibration_only)
    return result
