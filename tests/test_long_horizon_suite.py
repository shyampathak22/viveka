"""CPU checks for Suite D, including facts reconstructed from the displayed questions."""

import re
from itertools import combinations, groupby

import pytest
import torch

from scripts import run_continual_suite as runner
from viveka.model_mup import ModernTransformer, MuPConfig
from viveka.suites import (
    ContinualTask, interpret_compositional, load_suite_heterogeneous, load_suite_long_horizon,
)
from viveka.trainer import run_continual_sequence


SPLITS = ("train", "eval", "test")
COMP = {"comp_arith", "comp_lookup", "comp_reduce", "comp_dispatch", "comp_compose2",
        "comp_filter_map", "comp_program", "comp_branch"}
SYMBOLIC = {"sym_shift", "sym_reverse", "sym_mod", "sym_logic", "sym_route",
            "sym_sort", "sym_radix", "sym_rle"}


@pytest.fixture(scope="module")
def suite(trace_data):
    return load_suite_long_horizon()


def test_interleaving_and_official_trace_data(suite):
    assert isinstance(suite, list) and len(suite) == len({t.name for t in suite}) == 24
    assert all(isinstance(t, ContinualTask) and t.suite == "long_horizon" for t in suite)
    trace = load_suite_heterogeneous(max_train=512, max_eval=64, max_test=64)
    by_name = {t.name: t for t in trace.tasks}
    assert {t.name for t in suite[::3]} == set(by_name)
    assert {t.name for t in suite[1::3]} == COMP
    assert {t.name for t in suite[2::3]} == SYMBOLIC
    for task in suite[::3]:
        original = by_name[task.name]
        assert task.max_new_tokens == original.max_new_tokens
        for split in SPLITS:
            assert getattr(task, split) == getattr(original, split)
    for start in (0, 8, 16):
        window = suite[start:start + 8]
        assert sum(t.max_new_tokens == 128 for t in window) == 1
        assert sum(t.metric_name == "accuracy" for t in window) == 1
        for family in (by_name, COMP, SYMBOLIC):
            assert 2 <= sum(t.name in family for t in window) <= 3


def test_every_prompt_and_score(suite):
    seen = set()
    for task in suite:
        synthetic = task.name in COMP | SYMBOLIC
        for split, size in zip(SPLITS, (512, 64, 64)):
            examples = getattr(task, split)
            assert 0 < len(examples) <= size
            if synthetic:
                assert len(examples) == size
                assert task.metric_name == "exact_match" and 16 <= task.max_new_tokens <= 32
            for ex in examples:
                prompt = " ".join(ex.prompt.split())
                assert prompt and prompt not in seen, (task.name, split, prompt)
                seen.add(prompt)
                assert ex.answer.strip() and ex.meta["split"] == split
                assert task.score_fn(ex.answer, ex.answer, ex.meta) == 1.0
                for wrong in ("", "§§§", "unrelated_garbage"):
                    assert task.score_fn(wrong, ex.answer, ex.meta) == 0.0
                if synthetic:
                    assert len(ex.answer.encode()) <= task.max_new_tokens
                    assert task.score_fn(ex.answer + "\nextra", ex.answer, ex.meta) == 0.0
                if task.name in COMP:
                    assert interpret_compositional(ex.prompt) == ex.answer


def _arithmetic(op, left, right):
    return (op, left, right) if op == "sub" else (op, *sorted((left, right)))


def _program_facts(name, prompt):
    """Ignore unused variables and untaken branches; do not read the generated key."""
    head, *clauses = prompt.removesuffix("\nAnswer:").split(" | ")
    yield ("input", *sorted(map(int, re.findall(r"\d+", head))))
    if head.startswith("ITEMS:"):
        threshold, constant = map(int, re.findall(r"\d+", " ".join(clauses)))
        values = [int(n) for n in re.findall(r"\d+", head) if int(n) > threshold]
        assert 0 < len(values) < 4
        if clauses[-1] == "REDUCE count":
            yield ("count", *sorted(values))
            return
        op = re.search(r"MAP (\w+)", clauses[1])[1]
        if clauses[-1] == "REDUCE max":
            values = [max(values)]
        mapped = [_arithmetic(op, n, constant) for n in values]
        yield tuple(sorted(mapped) if name == "comp_reduce" else mapped)
        return

    state = {k: int(v) for k, v in re.findall(r"(\w)=(\d+)", head)}
    if name == "comp_lookup":
        # A held-out value must not appear even as a training distractor.
        yield from state.values()
    elif name in ("comp_compose2", "comp_dispatch"):
        expr = clauses[-1].removeprefix("EVAL ")
        while expr.startswith("IF "):
            cond, branches = expr.split(" THEN ", 1)
            yes, no = branches.split(" ELSE ", 1)
            expr = yes if interpret_compositional(f"{head} | {cond[3:]}") == "True" else no
        var = expr[-3]
        # Two probes uniquely identify an affine map, regardless of f/g spelling.
        yield (state[var], *(interpret_compositional(f"STATE: {var}={x} | {clauses[0]} | EVAL {expr}")
                             for x in (0, 2)))
    else:
        expr = clauses[-1]
        if name == "comp_program":
            state["k"] = int(interpret_compositional(f"{head} | {clauses[0]} | EVAL k"))
        if name == "comp_branch":
            cond, branches = expr.split(" THEN ")
            yes, no = branches.split(" ELSE ")
            expr = yes if interpret_compositional(f"{head} | {cond[3:]}") == "True" else no
        op, a, b = re.search(r"(\w+)\((\w), (\w)\)$", expr).groups()
        yield _arithmetic(op, state[a], state[b])


def _symbolic_facts(name, prompt, answer):
    """Solve from the visible prompt and identify equivalent question variants."""
    question = prompt.splitlines()[0]
    payload = question.split(": ")[-1]
    if name == "sym_reverse":
        assert answer.split() == payload.split()[::-1]
        yield frozenset((answer, payload))
    elif name == "sym_sort":
        assert list(map(int, answer.split())) == sorted(map(int, payload.split()))
        yield frozenset(payload.split())
    elif name == "sym_shift":
        wheel = question.split()[1].rstrip(":")
        offset = int(re.search(r"\d+", question)[0])
        assert answer == payload.translate(str.maketrans(wheel, wheel[offset:] + wheel[:offset]))
        yield payload
    elif name == "sym_logic":
        a, b, c = [int(bits, 2) for bits in re.findall(r"[01]{7}", question)]
        assert len(answer) == 7 and int(answer, 2) ^ c == a & b
        yield frozenset((a & b, c))
    elif name == "sym_mod":
        dividend, divisor = map(int, re.findall(r"\d+", question))
        assert int(answer) == divmod(dividend, divisor)[1]
        yield dividend
    elif name == "sym_route":
        start = re.search(r"from (\w+)\.", question)[1]
        first, second = [dict(re.findall(r"(\w+)->(\w+)", table)) for table in question.split(" | ")]
        assert len(first) == len(second) == 4
        assert answer == second[first[start]]
        yield from ((key, via, second[via]) for key, via in first.items())
    elif name == "sym_radix":
        bits = re.search(r"[01]{12}", question)[0]
        assert len(answer) == 4 and int(answer, 8) == int(bits, 2)
        yield bits
    elif name == "sym_rle":
        assert answer.split() == [letter + str(len(list(group))) for letter, group in groupby(payload)]
        yield payload
    else:
        pytest.fail(f"no verifier for {name}")


def test_canonical_facts_and_domains_across_seeds_and_caps(suite):
    other = load_suite_long_horizon(seed=91, n_train=301, n_eval=83, n_test=97)
    domains = {}
    for original, changed in zip(suite, other, strict=True):
        name = original.name
        assert changed.name == name
        if name not in COMP | SYMBOLIC:
            continue
        by_split = {split: set() for split in SPLITS}
        for task in (original, changed):
            keys = set()
            for split in SPLITS:
                for ex in getattr(task, split):
                    key = ex.meta["canonical_key"]
                    assert key not in keys
                    keys.add(key)
                    by_split[split].add(key)
                    if name in COMP:
                        domains.setdefault(name, set()).update(map(int, re.findall(r"\d+", ex.prompt)))
                        by_split[split].update(_program_facts(name, ex.prompt))
                    else:
                        by_split[split].update(_symbolic_facts(name, ex.prompt, ex.answer))
        for left, right in combinations(by_split.values(), 2):
            assert left.isdisjoint(right), (name, left & right)
    for left, right in combinations(domains.values(), 2):
        assert left.isdisjoint(right)


def test_cli_defaults_and_explicit_limits(suite):
    argv = ["--arch", "smollm2-360m", "--lr-config", "unused.json", "--suite"]
    for name in ("heterogeneous", "compositional", "hybrid", "long_horizon"):
        args = runner.parse_args([*argv, name])
        expected = (512, 64, 64) if name == "long_horizon" else (1000, 128, 128)
        assert (args.max_train, args.max_eval, args.max_test) == expected
        if name == "long_horizon":
            assert args.steps_per_task * len(suite) == 4800 and args.boundary_beta is None
            assert args.methods == ["adamw", "soap", "viveka_stream_evolving", "viveka_stream_accumulated"]
        else:
            assert args.methods == runner.DEFAULT_METHODS
    args = runner.parse_args([*argv, "long_horizon", "--max-train", "8", "--max-eval", "3",
                              "--max-test", "5", "--methods", "soap"])
    assert args.methods == ["soap"]
    small = runner.load_suite(args.suite, seed=0, max_train=args.max_train, max_eval=args.max_eval,
                              max_test=args.max_test)
    for full, capped in zip(suite, small, strict=True):
        for split, size in zip(SPLITS, (8, 3, 5)):
            assert len(getattr(capped, split)) == size
            if full.name in COMP | SYMBOLIC:
                assert getattr(capped, split) == getattr(full, split)[:size]


def test_window_summary_uses_post_task_diagonal_and_final_row():
    matrix = [[0.0] * 24 for _ in range(25)]
    for k in range(24):
        matrix[k + 1][k] = (0.75, 0.625, 0.5)[k // 8]
    matrix[-1][:8] = [0.25] * 8
    summary = runner._horizon_summary([{"R": matrix}])
    assert {k: v["mean"] for k, v in summary.items()} == dict(
        after_early=0.75, after_middle=0.625, after_late=0.5, after_late_minus_early=-0.25,
        final_early=0.25, early_bwt=-0.5,
    )


class _Bytes:
    eos_token_id = pad_token_id = 256
    all_special_ids = [256]

    def encode(self, text, **kwargs):
        return list(text.encode())

    def decode(self, ids, **kwargs):
        return bytes(i for i in ids if i < 256).decode(errors="replace")


def test_cpu_stream_reclamation_over_all_24_boundaries(trace_data):
    suite = load_suite_long_horizon(n_train=1, n_eval=1, n_test=1)
    config = MuPConfig(vocab_size=257, d_model=8, base_d_model=4, d_head=4, base_d_head=4,
                       n_layers=1, d_ff=12, readout_zero_init=False)
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        result = run_continual_sequence(
            lambda: ModernTransformer(config), _Bytes(), suite, device="cpu", bf16=False,
            opt_name="viveka", opt_kwargs=dict(probe_rows=2, probe_batch_size=2, probe_ctx_len=2,
                                              probe_len=3, refresh_geo_tol=100., fisher_mode="evolving"),
            lr=0.001, steps_per_task=1, batch_size=1, grad_accum=1, max_new_tokens=1, max_seq_len=32,
            collect_fisher_snapshots=True, snapshot_top_k=2, boundary_refresh="live_stream", boundary_beta=0.7,
        )
    finally:
        torch.set_num_threads(threads)
    assert len(result["R"]) == len(result["fisher_snapshots"]) == 25
    assert all(len(row) == 24 for row in result["R"])
    assert set(result["circuit_reclamation"]) == {"1", "2", "3"}
    for key, rec in result["circuit_reclamation"].items():
        assert rec["task_idx"] == int(key)
        assert sum(rec["counts"].values()) == sum(layer["n_selected"] for layer in rec["layers"].values()) > 0
        for layer in rec["layers"].values():
            assert "trajectory" not in layer and "indices" not in layer
            assert len(layer["mean_trajectory"]) == (25 if layer["n_selected"] else 0)
