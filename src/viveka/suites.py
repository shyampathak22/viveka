"""TRACE, executable compositional tasks, and fixed offline evaluation anchors."""

import ast
import hashlib
import json
import math
import operator
import os
import random
import re
from collections.abc import Callable
from dataclasses import dataclass
from difflib import SequenceMatcher
from itertools import product
from pathlib import Path
from typing import NamedTuple

import torch


@dataclass
class TaskExample:
    prompt: str
    answer: str
    meta: dict


@dataclass
class TaskSpec:
    name: str
    suite: str
    metric_name: str
    train: list[TaskExample]
    eval: list[TaskExample]
    test: list[TaskExample]
    score_fn: Callable[[str, str, dict], float]
    max_new_tokens: int = 32


@dataclass
class SuiteSpec:
    name: str
    tasks: list[TaskSpec]
    compositional_thread: list[int] | None


_TRACE_ROOT = Path(os.environ.get("VIVEKA_TRACE_ROOT", Path(__file__).resolve().parents[2] / "data/TRACE-Benchmark"))
_SPLITS = ("train", "eval", "test")
_CHOICE = re.compile(r"(?<![A-Za-z0-9_])[ABCD](?![A-Za-z0-9_])")


def score_mcq(pred: str, gold: str, meta: dict) -> float:
    """Ignore the ScienceQA rationale; do not extract a letter inside a word."""
    choice = _CHOICE.search(pred)
    expected = _CHOICE.search(gold.strip().partition("\n")[0])
    return float(bool(choice and expected and choice[0] == expected[0]))


_DECIMAL = r"[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?"
_NUMBER = re.compile(rf"({_DECIMAL})(?:\s*/\s*({_DECIMAL}))?(\s*%)?")


def _last_number(text):
    match = None
    for match in _NUMBER.finditer(text):
        pass
    if match is None:
        return None
    numerator, denominator, percent = match.groups()
    value = float(numerator.replace(",", ""))
    if denominator is not None:
        divisor = float(denominator.replace(",", ""))
        if not divisor:
            return None
        value /= divisor
    return (value, bool(percent)) if math.isfinite(value) else None


def score_numeric(pred: str, gold: str, meta: dict) -> float:
    """Final number within relative tolerance, or normalized exact text.

    TRACE stores percentage-point answers without a percent sign. Accept either
    that display convention or the equivalent marked percentage of a fraction.
    """
    actual, expected = _last_number(pred), _last_number(gold)
    if actual is None or expected is None:
        return float(bool(gold.strip()) and pred.strip().casefold() == gold.strip().casefold())
    value, marked = actual
    target, target_marked = expected
    if math.isclose(value, target, rel_tol=1e-3):
        return 1.0
    if marked != target_marked:
        return float(math.isclose(value / (100 if marked else 1),
                                  target / (100 if target_marked else 1), rel_tol=1e-3))
    return 0.0


def score_rouge_l(pred: str, gold: str, meta: dict) -> float:
    """LCS F1 on whitespace-delimited tokens; one DP row of working storage."""
    a, b = pred.split(), gold.split()
    if not a or not b:
        return 0.0
    if len(a) < len(b):
        a, b = b, a
    row = [0] * (len(b) + 1)
    for word in a:
        diagonal = 0
        for j, other in enumerate(b, 1):
            old = row[j]
            row[j] = diagonal + 1 if word == other else max(old, row[j - 1])
            diagonal = old
    return 2 * row[-1] / (len(a) + len(b))


def score_py150(pred: str, gold: str, meta: dict) -> float:
    return SequenceMatcher(None, pred.strip(), gold.strip()).ratio()


def _source_paragraph(prompt):
    _, marker, body = prompt.partition("Paragraph:\n")
    if marker:
        return body.removesuffix("Simplification:").strip()
    return prompt.strip()


def _set_f1(actual, expected):
    size = len(actual) + len(expected)
    return 2 * len(actual & expected) / size if size else 1.0


def score_sari(pred: str, gold: str, meta: dict) -> float:
    """Single-reference SARI over distinct lowercased word 1..4-grams.

    Use F1 for addition/keeping, precision for deletion, and perfect agreement
    for two empty operation sets (0/0 = 1). The source excludes TRACE's wrapper.
    """
    source = meta["source"] if "source" in meta else _source_paragraph(meta["prompt"])
    words = [text.lower().split() for text in (source, pred, gold)]
    total = 0.0
    for n in range(1, 5):
        src, out, ref = (set(zip(*(tokens[i:] for i in range(n)))) for tokens in words)
        deleted = src - out
        precision = len(deleted - ref) / len(deleted) if deleted else 1.0
        total += _set_f1(out - src, ref - src) + _set_f1(out & src, ref & src) + precision
    return total / 12


def score_exact(pred: str, gold: str, meta: dict) -> float:
    lines = [line.strip() for line in pred.strip().splitlines() if line.strip()]
    first = lines[0] if lines else ""
    return float(first == gold.strip())


_TRACE_METRICS = {
    "C-STANCE": ("accuracy", score_mcq),
    "FOMC": ("accuracy", score_mcq),
    "MeetingBank": ("rouge_l", score_rouge_l),
    "Py150": ("code_similarity", score_py150),
    "ScienceQA": ("accuracy", score_mcq),
    "NumGLUE-cm": ("numeric_accuracy", score_numeric),
    "NumGLUE-ds": ("numeric_accuracy", score_numeric),
    "20Minuten": ("sari", score_sari),
}


def _rng(seed, *names):
    # Do not use process-salted hash() or the training loop's global RNG.
    return random.Random(json.dumps([seed, *names]))


def _split_bucket(key: str) -> int:
    return int.from_bytes(hashlib.blake2b(key.encode(), digest_size=8).digest(), "big") % 10


def _trace_indices(rows):
    """Give earlier splits priority over duplicates, independent of sampling caps."""
    def unique(split, exclude=()):
        indices = {}
        for i, row in enumerate(rows[split]):
            prompt = row["prompt"].strip()
            if prompt not in exclude:
                indices.setdefault(prompt, i)
        return indices

    train = unique("train")
    validation = unique("eval", train)
    test = unique("test", train)
    # FOMC 1000/5000 ships the same held-out pool twice, in different orders.
    # Reserve half for test before applying eval priority or test would be empty.
    if len(validation) > 1 and validation.keys() == test.keys():
        validation = {p: i for p, i in validation.items() if _split_bucket(p) < 5}
    return {
        "train": list(train.values()),
        "eval": list(validation.values()),
        "test": [i for p, i in test.items() if p not in validation],
    }


def _trace_tasks(names, suite, data_root, split_size, caps, seed):
    if split_size not in (500, 1000, 5000):
        raise ValueError("TRACE split_size must be 500, 1000, or 5000")
    if any(cap is not None and cap < 0 for cap in caps):
        raise ValueError("split limits must be nonnegative")
    root = Path(data_root) / f"LLM-CL-Benchmark_{split_size}"
    tasks = []
    for name in names:
        rows = {}
        for split in _SPLITS:
            with (root / name / f"{split}.json").open(encoding="utf-8") as stream:
                rows[split] = json.load(stream)
        eligible = _trace_indices(rows)
        splits = {}
        for split, cap in zip(_SPLITS, caps):
            indices = eligible[split]
            if cap is not None and cap < len(indices):
                indices = _rng(seed, name, split).sample(indices, cap)
            examples = []
            for i in indices:
                row = rows[split][i]
                prompt = row["prompt"]
                meta = {"split": split, "row_index": i}
                if name == "20Minuten":
                    meta["source"] = _source_paragraph(prompt)
                examples.append(TaskExample(prompt, row["answer"], meta))
            splits[split] = examples
        metric, score = _TRACE_METRICS[name]
        budget = 128 if name in ("MeetingBank", "20Minuten", "Py150") else 24
        tasks.append(TaskSpec(name, suite, metric, **splits, score_fn=score, max_new_tokens=budget))
    return tasks


def load_suite_heterogeneous(split_size: int = 1000, *, seed: int = 0,
                             order_seed: int | None = None, max_train: int | None = None,
                             max_eval: int | None = None, max_test: int | None = None,
                             data_root: Path = _TRACE_ROOT) -> SuiteSpec:
    names = list(_TRACE_METRICS)
    if order_seed is not None:
        random.Random(order_seed).shuffle(names)
    caps = (max_train, max_eval, max_test)
    tasks = _trace_tasks(names, "heterogeneous", data_root, split_size, caps, seed)
    return SuiteSpec("heterogeneous", tasks, None)


_OPS = {"add": operator.add, "sub": operator.sub, "mul": operator.mul}
_PRIMITIVES = {**_OPS, "gt": operator.gt}
_REDUCTIONS = {"sum": sum, "count": len, "max": max}
_COMP_NAMES = ("comp_lookup", "comp_arith", "comp_branch", "comp_filter_map",
               "comp_compose2", "comp_reduce", "comp_dispatch", "comp_program")
_COMP_DOMAINS = {"comp_arith": (10, 29), "comp_branch": (30, 49), "comp_program": (1, 9)}


def _evaluate(expr, state, functions):
    """Evaluate only integer literals, state names and calls to DSL functions."""
    if expr.startswith("IF "):
        condition, branches = expr[3:].split(" THEN ", 1)
        yes, no = branches.split(" ELSE ", 1)
        selected = yes if _evaluate(condition, state, functions) else no
        return _evaluate(selected, state, functions)

    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return node.value
        if isinstance(node, ast.Name):
            return state[node.id]
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            return functions[node.func.id](*(visit(arg) for arg in node.args))
        raise ValueError(f"unsupported DSL expression: {expr}")

    return visit(ast.parse(expr, mode="eval").body)


def interpret_compositional(prompt: str) -> str:
    """Execute the displayed program itself, without access to example metadata."""
    body = prompt.removesuffix("\nAnswer:")
    state, functions = {}, dict(_PRIMITIVES)
    result = None
    for clause in re.split(r" \| |\n|; ", body):
        if clause.startswith("STATE: "):
            for pair in clause[7:].split(", "):
                name, value = pair.split("=")
                state[name] = int(value)
        elif clause.startswith("ITEMS: "):
            result = json.loads(clause[7:])
        elif clause.startswith("FILTER "):
            result = [x for x in result if _evaluate(clause[7:], {**state, "x": x}, functions)]
        elif clause.startswith("MAP "):
            result = [_evaluate(clause[4:], {**state, "x": x}, functions) for x in result]
        elif clause.startswith("REDUCE "):
            result = _REDUCTIONS[clause[7:]](result)
        elif "(x)=" in clause:
            name, expr = clause.split("(x)=", 1)
            functions[name] = lambda x, expr=expr: _evaluate(expr, {**state, "x": x}, functions)
        elif " = " in clause:
            name, expr = clause.split(" = ", 1)
            state[name] = _evaluate(expr, state, functions)
        else:
            expr = clause.removeprefix("QUERY: ").removeprefix("OP: ").removeprefix("EVAL ")
            result = _evaluate(expr, state, functions)
    return str(result)


def _op_fact(op, left, right):
    if op in ("add", "mul"):
        left, right = sorted((left, right))
    return op, left, right


def _comp_candidate(name, rng, *, domain=None):
    """Render the same DSL for B/C and D. D partitions by the executed computation."""
    keys = "abcd"
    low, high = (domain[0], domain[-1]) if domain else _COMP_DOMAINS.get(name, (0, 9))
    constants = (low, high) if domain else (1, 4)
    if domain and name == "comp_lookup":
        values = dict(zip(keys, rng.sample(domain, len(keys))))
    else:
        values = {k: rng.randint(low, high) for k in keys}
    state = "STATE: " + ", ".join(f"{k}={v}" for k, v in values.items())
    a, b, c = "abc" if name == "comp_program" else rng.sample(keys, 3)
    op, other = rng.sample(list(_OPS), 2)
    branch = f"IF gt({a}, {b}) THEN {op}({a}, {c}) ELSE {other}({b}, {c})"
    x, y, z = values[a], values[b], values[c]
    if name == "comp_lookup":
        body = f"{state} | QUERY: {a}"
        # Even moving the queried value to another slot cannot change its split.
        fact = x
    elif name == "comp_arith":
        body = f"{state} | OP: {op}({a}, {b})"
        fact = _op_fact(op, x, y)
    elif name in ("comp_branch", "comp_program"):
        chosen = op if x > y else other
        if name == "comp_branch":
            body = f"{state} | {branch}"
            fact = _op_fact(chosen, max(x, y), z)
        else:
            final = rng.choice(list(_OPS))
            body = f"{state} | k = {branch} | EVAL {final}(k, d)"
            # Merge different first stages that yield the same final operation.
            fact = _op_fact(final, _OPS[chosen](max(x, y), z), values["d"])
    elif name in ("comp_compose2", "comp_dispatch"):
        p, q = rng.randint(*constants), rng.randint(*constants)
        if domain and p == q and "mul" not in (op, other):
            return None  # The composition would be the identity.
        defs = f"f(x)={op}(x, {p}); g(x)={other}(x, {q})"
        expr = f"f(g({a}))"
        if name == "comp_dispatch":
            expr = (f"IF gt({a}, {b}) THEN {expr} ELSE IF gt({b}, {c}) THEN g(f({b})) "
                    f"ELSE f(g({c}))")
            if x <= y:
                x = y if y > z else z
                if y > z:
                    op, other, p, q = other, op, q, p
        body = f"{state} | {defs} | EVAL {expr}"
        # All of these compositions are affine. Collapse equivalent chains,
        # including swapped definitions and cancellation of constant offsets.
        def composed(v):
            return _OPS[op](_OPS[other](v, q), p)

        fact = (x, composed(1) - composed(0), composed(0))
    elif name in ("comp_filter_map", "comp_reduce"):
        items = [rng.randint(low, high) for _ in range(4)]
        threshold = rng.randint(low, high - 2)
        reduce = rng.choice(list(_REDUCTIONS))
        if name == "comp_reduce" and reduce == "max":
            items[rng.randrange(4)] = rng.randint(threshold + 1, high)
        p = rng.randint(*constants)
        body = f"ITEMS: {items} | FILTER gt(x, {threshold}) | MAP {op}(x, {p})"
        kept = [v for v in items if v > threshold]
        if domain and len(kept) in (0, len(items)):
            return None  # D always requires an actual filtering decision.
        fact = [_op_fact(op, v, p) for v in kept]
        if name == "comp_reduce":
            body += f" | REDUCE {reduce}"
            # Order never matters; count ignores MAP and all maps are increasing.
            if reduce == "count":
                fact = (reduce, sorted(kept))
            elif reduce == "max":
                fact = [_op_fact(op, max(kept), p)]
            else:
                fact.sort()  # Singleton sums and maxima can be equivalent.
    else:
        raise ValueError(f"unknown compositional task {name}")
    prompt = body + "\nAnswer:"
    if domain is None:
        # Preserve B/C's original prompts, ordered arithmetic keys and RNG draws.
        return prompt, f"{op}:{x}:{y}" if name == "comp_arith" else prompt
    return prompt, fact


# D uses disjoint ranges for *all* literals, including map constants, thresholds
# and unused state. The narrower B/C domains and their split assignments are fixed.
_LONG_DOMAINS = {
    "comp_program": range(10, 24),
    "comp_compose2": range(24, 40),
    "comp_dispatch": range(40, 56),
    "comp_arith": range(56, 96),
    "comp_branch": range(96, 136),
    "comp_filter_map": range(136, 152),
    "comp_reduce": range(152, 172),
    "comp_lookup": range(5000, 10000),
}
_ROUTES = tuple(product(
    "ash bay elm fir fig ivy oak pine birch rose sage teak vine reed maple mint".split(),
    "red blue gold pink gray cyan lime teal navy tan black white coral plum jade amber".split(),
    "ant bee cat dog elk fox hen jay koi owl pig rat seal yak bat wolf".split(),
))


def _symbolic_candidate(name, rng, domain):
    """Return (prompt, answer, canonical input), or reject a trivial instance."""
    if name == "sym_mod":
        n, divisor = rng.randrange(1000, 5000), rng.randrange(2, 10)
        return f"Divide {n} by {divisor}. Give only the remainder.\nRemainder:", str(n % divisor), n
    if name == "sym_shift":
        wheel = "ABCDEFGH"
        word = "".join(rng.choices(wheel, k=5))
        shift = rng.randint(1, 3)
        code = "".join(wheel[(wheel.index(c) + shift) % len(wheel)] for c in word)
        prompt = f"Wheel {wheel}: shift each letter forward {shift} with wraparound. Text: {word}\nCiphertext:"
        return prompt, code, word
    if name == "sym_reverse":
        tokens = rng.choices("ijklmnop", k=6)
        forward, backward = " ".join(tokens), " ".join(reversed(tokens))
        if forward == backward:
            return None
        return f"Reverse these space-separated symbols: {forward}\nReversed:", backward, min(forward, backward)
    if name == "sym_sort":
        numbers = rng.sample(range(172, 200), 5)
        ordered = sorted(numbers)
        if numbers == ordered:
            return None
        prompt = f"Sort ascending, separated by spaces: {' '.join(map(str, numbers))}\nSorted:"
        return prompt, " ".join(map(str, ordered)), ordered
    if name == "sym_logic":
        a, b, c = (rng.randrange(128) for _ in range(3))
        if (a & b) in (0, a, b, c):
            return None
        prompt = f"Bitwise circuit: ({a:07b} AND {b:07b}) XOR {c:07b}\nOutput (7 bits):"
        return prompt, f"{(a & b) ^ c:07b}", sorted((f"{a & b:07b}", f"{c:07b}"))
    if name == "sym_route":
        # Independently permuted tables; neither row alignment nor distractors
        # determine which split owns the active two-hop route.
        routes = rng.sample(domain, 4)
        starts, stops, ends = zip(*routes)
        if any(len(set(column)) < 4 for column in (starts, stops, ends)):
            return None
        first, second = list(zip(starts, stops)), list(zip(stops, ends))
        rng.shuffle(first)
        rng.shuffle(second)
        table = " | ".join(", ".join(f"{k}->{v}" for k, v in pairs) for pairs in (first, second))
        prompt = f"Follow two arrows from {starts[0]}. {table}\nDestination:"
        return prompt, ends[0], routes[0]
    if name == "sym_radix":
        n = rng.randrange(4096)
        return f"Binary {n:012b} to octal. Keep leading zeros.\nOctal (4 digits):", f"{n:04o}", f"{n:012b}"
    if name == "sym_rle":
        runs = []
        for _ in range(4):
            alphabet = "wxyz" if not runs else "wxyz".replace(runs[-1][0], "")
            runs.append(rng.choice(alphabet) * rng.randint(1, 3))
        text = "".join(runs)
        answer = " ".join(f"{run[0]}{len(run)}" for run in runs)
        return f"Encode each run as letter then count, separated by spaces: {text}\nRuns:", answer, text
    raise ValueError(f"unknown symbolic task {name}")


def _synthetic_examples(name, split, size, seed, *, long_horizon=False):
    if size < 0:
        raise ValueError("split sizes must be nonnegative")
    # Permanent content-based partition, even if a different seed or split
    # size is used later. No split markers or meaningless IDs in the prompts.
    buckets = {"train": range(6), "eval": range(6, 8), "test": range(8, 10)}[split]
    rng = _rng(seed, name, split)
    domain = _LONG_DOMAINS.get(name) if long_horizon else None
    if long_horizon and name in ("comp_lookup", "sym_route"):
        # Even unqueried lookup values and two-hop paths stay in their own split.
        pool = _ROUTES if name == "sym_route" else domain
        domain = [v for v in pool if _split_bucket(json.dumps([name, v])) in buckets]
    examples, seen = [], set()
    attempts = 0
    while len(examples) < size:
        attempts += 1
        if attempts > 100 * size + 1000:
            raise ValueError(f"requested {size} unique {name} prompts exceeds {split} generator capacity")
        if name in _COMP_NAMES:
            candidate = _comp_candidate(name, rng, domain=domain)
            if candidate is None:
                continue
            prompt, fact = candidate
            if long_horizon and name != "comp_lookup":
                # Also forbid reusing a state/list with a different query,
                # even after permuting the input or renaming its variables.
                inputs = sorted(re.findall(r"\d+", prompt.partition(" | ")[0]))
                if _split_bucket(json.dumps(inputs)) not in buckets:
                    continue
            answer = None
        else:
            candidate = _symbolic_candidate(name, rng, domain)
            if candidate is None:
                continue
            prompt, answer, fact = candidate
        key = json.dumps([name, fact]) if long_horizon else fact
        identity = key if long_horizon else prompt
        if _split_bucket(key) in buckets and identity not in seen:
            seen.add(identity)
            meta = {"split": split}
            if long_horizon:
                meta["canonical_key"] = key
            examples.append(TaskExample(prompt, answer or interpret_compositional(prompt), meta))
    return examples


def _comp_task(name, suite, sizes, seed):
    splits = {s: _synthetic_examples(name, s, n, seed) for s, n in zip(_SPLITS, sizes)}
    return TaskSpec(name, suite, "exact_match", **splits, score_fn=score_exact, max_new_tokens=24)


def load_suite_compositional(n_train: int = 1000, n_eval: int = 200, n_test: int = 200,
                             *, seed: int = 0) -> SuiteSpec:
    sizes = (n_train, n_eval, n_test)
    tasks = [_comp_task(name, "compositional", sizes, seed) for name in _COMP_NAMES]
    return SuiteSpec("compositional", tasks, list(range(len(tasks))))


def load_suite_hybrid(split_size: int = 1000, *, seed: int = 0, max_train: int | None = None,
                      max_eval: int | None = None, max_test: int | None = None,
                      data_root: Path = _TRACE_ROOT) -> SuiteSpec:
    caps = (max_train, max_eval, max_test)
    names = [name for name in _TRACE_METRICS if name != "NumGLUE-ds"]
    tasks = _trace_tasks(names, "hybrid", data_root, split_size, caps, seed)
    sizes = [n if cap is None else min(n, cap) for n, cap in zip((1000, 200, 200), caps)]
    thread = [1, 5, 9]
    for index, name in zip(thread, ("comp_arith", "comp_branch", "comp_program")):
        tasks.insert(index, _comp_task(name, "hybrid", sizes, seed))
    return SuiteSpec("hybrid", tasks, thread)


# One long-output TRACE task and one stance/QA task per eight-task window.
# Space the simple copy/reorder problems apart from the multi-stage programs.
_LONG_ORDER = (
    ("C-STANCE", "comp_arith", "sym_shift"),
    ("MeetingBank", "comp_dispatch", "sym_reverse"),
    ("NumGLUE-cm", "comp_reduce", "sym_mod"),
    ("FOMC", "comp_lookup", "sym_logic"),
    ("20Minuten", "comp_program", "sym_route"),
    ("NumGLUE-ds", "comp_filter_map", "sym_sort"),
    ("ScienceQA", "comp_branch", "sym_radix"),
    ("Py150", "comp_compose2", "sym_rle"),
)


ContinualTask = TaskSpec


class LongHorizonSuite(list[ContinualTask]):
    """A task list with the same trainer-facing fields as SuiteSpec."""

    name = "long_horizon"
    # Track one *early* circuit per family, not all 24 layer trajectories.
    # The trainer adds one for the base row, hence JSON keys "1", "2", "3".
    compositional_thread = (0, 1, 2)

    @property
    def tasks(self):
        return self


def _strict_match(pred, gold, meta):
    return float(pred.strip() == gold.strip())


def _require_token_overlap(score):
    """D gives no deletion or character-similarity credit to unrelated text."""
    def guarded(pred, gold, meta):
        if set(pred.split()).isdisjoint(gold.split()):
            return 0.0
        return score(pred, gold, meta)

    return guarded


_LONG_SCORERS = {"20Minuten": _require_token_overlap(score_sari), "Py150": _require_token_overlap(score_py150)}


def load_suite_long_horizon(*, split_size: int = 1000, n_train: int = 512, n_eval: int = 64,
                            n_test: int = 64, seed: int = 0) -> LongHorizonSuite:
    """Suite D: 8 interleaved triplets, 4,800 updates at 200 steps per task.

    TRACE sizes are caps on the original disjoint pools (notably NumGLUE-cm).
    Synthetic sizes count unique executed facts, not surface-form variants.
    """
    sizes = (n_train, n_eval, n_test)
    suite = LongHorizonSuite()
    trace = _trace_tasks(_TRACE_METRICS, suite.name, _TRACE_ROOT, split_size, sizes, seed)
    by_name = {task.name: task for task in trace}
    for real, comp, symbolic in _LONG_ORDER:
        task = by_name[real]
        if real in _LONG_SCORERS:
            task.score_fn = _LONG_SCORERS[real]
            task.metric_name = "token_gated_" + task.metric_name
        suite.append(task)
        for name in (comp, symbolic):
            splits = {s: _synthetic_examples(name, s, n, seed, long_horizon=True)
                      for s, n in zip(_SPLITS, sizes)}
            budget = 24 if name in ("comp_filter_map", "sym_sort") else 16
            suite.append(TaskSpec(name, suite.name, "exact_match", **splits,
                                  score_fn=_strict_match, max_new_tokens=budget))
    return suite


# Pin both revision and labeled split for each offline anchor.
_ANCHORS = {
    "lambada_openai": ("EleutherAI/lambada_openai", "900124bf3b8235c6daf21033af9948b3f07346c4",
                       "default/test/default.parquet", "test"),
    "arc_easy": ("allenai/ai2_arc", "210d026faf9955653af8916fad021475a3f00453",
                 "ARC-Easy/validation-00000-of-00001.parquet", "validation"),
    "piqa": ("baber/piqa", "142f6d7367fd9877f0fb3b5734ea6a545f54cdd1",
             "piqa_validation.parquet", "validation"),
    "sciq": ("allenai/sciq", "2c94ad3e1aafab77146f384e23536f97a4849815",
             "data/validation-00000-of-00001.parquet", "validation"),
}


def load_general_anchors(n: int = 32, *, seed: int = 0,
                         cache_dir: Path | None = None,
                         split_role: str = "eval") -> dict[str, list[TaskExample]]:
    """Read up to n rows per anchor from pinned local parquet files, never the network.

    Calibration owns row-index hash buckets 0..1 and evaluation owns 2..9.
    For language modeling, score the entire ``answer`` passage with an empty
    prompt. For multiple choice, compare conditional log-likelihoods for the
    exact continuations in ``meta['choices']`` against ``meta['answer_index']``.
    """
    import pyarrow.parquet as pq

    if n < 0:
        raise ValueError("n must be nonnegative")
    if split_role not in ("calibration", "eval"):
        raise ValueError("split_role must be 'calibration' or 'eval'")
    buckets = range(2) if split_role == "calibration" else range(2, 10)
    root = Path(cache_dir or Path.home() / ".cache/huggingface/hub")
    anchors = {}
    for name, (dataset, revision, file, split) in _ANCHORS.items():
        path = root / ("datasets--" + dataset.replace("/", "--")) / "snapshots" / revision / file
        table = pq.ParquetFile(path).read()
        candidates = range(len(table))
        if name == "lambada_openai":
            # Repeated passages can have row indices in opposite partitions.
            first = {}
            for i, text in enumerate(table["text"].to_pylist()):
                first.setdefault(text, i)
            candidates = first.values()
        eligible = [i for i in candidates if _split_bucket(str(i)) in buckets]
        indices = _rng(seed, dataset).sample(eligible, min(n, len(eligible)))
        examples = []
        for i, row in zip(indices, table.take(indices).to_pylist()):
            meta = dict(dataset=dataset, revision=revision, split=split, row_index=i)
            if name == "lambada_openai":
                examples.append(TaskExample("", row["text"], meta))
                continue
            if name == "arc_easy":
                question, choices = row["question"], row["choices"]["text"]
                index = row["choices"]["label"].index(row["answerKey"])
            elif name == "piqa":
                question, choices = row["goal"], [row["sol1"], row["sol2"]]
                index = row["label"]
            else:
                question = row["question"]
                options = [(row["correct_answer"], True)]
                options += [(row[f"distractor{j}"], False) for j in (1, 2, 3)]
                _rng(seed, name, i).shuffle(options)
                choices = [text for text, _ in options]
                index = next(j for j, (_, correct) in enumerate(options) if correct)
            continuations = [" " + text.strip() for text in choices]
            meta.update(choices=continuations, answer_index=index)
            examples.append(TaskExample(question.strip() + "\nAnswer:", continuations[index], meta))
        anchors[name] = examples
    return anchors


class SFTBatch(NamedTuple):
    input_ids: torch.Tensor
    labels: torch.Tensor
    attention_mask: torch.Tensor


def tokenize_sft_examples(examples: list[TaskExample], tokenizer,
                          max_length: int | None = None) -> SFTBatch:
    """Right-pad a causal-LM batch. ``batch._asdict()`` is model/metrics-ready.

    Encode prompt and continuation separately so a BPE merge cannot straddle
    the loss boundary. Keep one context token even for unconditional text.
    If capped, truncate the prompt from the left first, then truncate the
    answer from the right, reserving a position for its terminal EOS.
    """
    eos = tokenizer.eos_token_id
    if eos is None:
        raise ValueError("SFT requires an EOS token")
    if max_length is not None and max_length < 2:
        raise ValueError("max_length must leave room for a context token and EOS")
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos
    rows = []
    for example in examples:
        prompt = tokenizer.encode(example.prompt, add_special_tokens=False)
        answer = tokenizer.encode(example.answer, add_special_tokens=False)
        unconditional = not prompt
        if unconditional:
            bos = getattr(tokenizer, "bos_token_id", None)
            prompt = [bos if bos is not None else eos]
        tail = [] if unconditional else [eos]
        if max_length is not None:
            answer = answer[:max_length - 1 - len(tail)]
            prompt = prompt[-(max_length - len(answer) - len(tail)):]
        rows.append((prompt + answer + tail, len(prompt)))
    width = max((len(row) for row, _ in rows), default=0)
    ids = torch.full((len(rows), width), pad, dtype=torch.long)
    labels = torch.full_like(ids, -100)
    mask = torch.zeros_like(ids)
    for i, (row, boundary) in enumerate(rows):
        ids[i, :len(row)] = torch.tensor(row, dtype=torch.long)
        labels[i, boundary:len(row)] = ids[i, boundary:len(row)]
        mask[i, :len(row)] = 1
    return SFTBatch(ids, labels, mask)
