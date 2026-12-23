import hashlib
import re
from difflib import SequenceMatcher
from itertools import combinations

import pytest
import torch

from viveka.suites import (
    TaskExample, TaskSpec, interpret_compositional, load_general_anchors, load_suite_compositional,
    load_suite_heterogeneous, load_suite_hybrid, score_mcq, score_numeric, score_py150,
    score_rouge_l, score_sari, tokenize_sft_examples,
)


TRACE = ["C-STANCE", "FOMC", "MeetingBank", "Py150", "ScienceQA",
         "NumGLUE-cm", "NumGLUE-ds", "20Minuten"]
COMP = ["comp_lookup", "comp_arith", "comp_branch", "comp_filter_map",
        "comp_compose2", "comp_reduce", "comp_dispatch", "comp_program"]
SPLITS = ("train", "eval", "test")
LONG_OUTPUT = {"MeetingBank", "20Minuten", "Py150"}


def hash_bucket(key):
    return int(hashlib.blake2b(key.encode(), digest_size=8).hexdigest(), 16) % 10


def check_scores(task, examples):
    for e in examples:
        assert task.score_fn(e.answer, e.answer, e.meta) == 1.0
        for wrong in ("", "§§§"):
            assert 0 <= task.score_fn(wrong, e.answer, e.meta) < 1


@pytest.fixture(scope="module")
def trace(trace_data):
    return load_suite_heterogeneous()


def test_task_spec_default_generation_budget():
    task = TaskSpec("custom", "example", "accuracy", [], [], [], score_mcq)
    assert task.max_new_tokens == 32


@pytest.mark.parametrize("index,name", list(enumerate(TRACE)))
def test_trace_real_splits_and_metrics(trace, index, name):
    assert trace.compositional_thread is None
    assert len(trace.tasks) == len(TRACE)
    task = trace.tasks[index]
    assert task.name == name and task.suite == trace.name
    assert task.max_new_tokens == (128 if name in LONG_OUTPUT else 24)
    seen = set()
    for split in SPLITS:
        examples = getattr(task, split)
        assert examples and all(e.prompt and e.answer.strip() for e in examples)
        prompts = {e.prompt.strip() for e in examples}
        assert len(prompts) == len(examples)
        assert seen.isdisjoint(prompts)
        seen.update(prompts)
        check_scores(task, examples[:5] + examples[-1:])
    if name == "ScienceQA":
        e = task.test[1]
        assert e.answer.startswith("B\n")
        assert task.score_fn("Choice (B)", e.answer, e.meta) == 1
    if name == "20Minuten":
        e = task.test[0]
        assert e.meta["source"] == e.prompt.split("\nParagraph:\n")[1].split("\n\nSimplification:")[0]
        assert score_sari("", e.answer, {"prompt": e.prompt}) == score_sari("", e.answer, e.meta)
    if name.startswith("NumGLUE"):
        check_scores(task, task.train + task.eval + task.test)


def test_trace_caps_cannot_reassign_prompts_to_test(trace):
    capped = load_suite_heterogeneous(seed=91, max_train=0, max_eval=0)
    for full, limited in zip(trace.tasks, capped.tasks):
        assert not limited.train and not limited.eval
        assert limited.test == full.test


@pytest.mark.parametrize("split_size", [500, 5000])
def test_trace_sized_and_seeded_subsets(split_size, trace_data):
    kwargs = dict(split_size=split_size, seed=13, max_train=6, max_eval=3, max_test=4)
    fixed = load_suite_heterogeneous(**kwargs)
    shuffled = load_suite_heterogeneous(**kwargs, order_seed=42)
    assert [t.name for t in fixed.tasks] == TRACE
    assert [t.name for t in shuffled.tasks] != TRACE
    by_name = {t.name: t for t in shuffled.tasks}
    assert list(by_name) == [t.name for t in load_suite_heterogeneous(**kwargs, order_seed=42).tasks]
    for task in fixed.tasks:
        for split, size in zip(SPLITS, (6, 3, 4)):
            examples = getattr(task, split)
            assert len(examples) == size
            assert examples == getattr(by_name[task.name], split)


def test_mcq_uses_first_choice_and_never_scores_an_explanation_as_gold():
    assert score_mcq("Answer: (D), not B", "D\nB is a distractor.", {}) == 1
    assert score_mcq("BAD", "B", {}) == 0
    assert score_mcq("A", "unknown\nA", {}) == 0
    assert score_mcq("", "", {}) == 0


@pytest.mark.parametrize("pred,gold,expected", [
    ("2 crates, so 1,234 apples.", "1234", 1),
    ("Final answer: -1 / 8", "-0.125", 1),
    ("25%", "0.25", 1),
    ("36.36%", "36.36", 1),
    ("2.0009e2", "200", 1),
    ("2.003e2", "200", 0),
    ("0.0001", "0", 0),
    (" Friday\n", "friday", 1),
    ("November", "October", 0),
    ("1/0", "0", 0),
])
def test_numeric_formats(pred, gold, expected):
    assert score_numeric(pred, gold, {}) == expected


def test_partial_sequence_metrics():
    assert score_rouge_l("one two three two", "two one three", {}) == pytest.approx(4 / 7)
    for pred, gold in [(" def f():", "def g(): "), ("", ""), ("abcc", "acc")]:
        assert score_py150(pred, gold, {}) == SequenceMatcher(None, pred.strip(), gold.strip()).ratio()


def test_sari_hand_computed_operations_and_empty_sets():
    # source a b, candidate a c, target a d: at order 1 keep/delete are
    # perfect and add is wrong; at order 2 the same holds (empty keep sets).
    # At orders 3 and 4 every operation agrees on two empty sets.
    assert score_sari("a c", "a d", {"source": "a b"}) == pytest.approx(10 / 12)
    # No source bigrams kept by either output. Deleting a needed unigram
    # gives 1/2 deletion precision, despite predicting no correct new word.
    assert score_sari("x", "a y", {"source": "a b"}) == pytest.approx((0.5 + 2 + 3 + 3) / 12)
    for source, text in [("", ""), ("test", "test"), ("a a a a b", "a b"), ("", "x y")]:
        assert score_sari(text, text, {"source": source}) == 1


@pytest.fixture(scope="module")
def comp():
    return load_suite_compositional()


@pytest.mark.parametrize("index,name", list(enumerate(COMP)))
def test_compositional_defaults_disjointness_and_execution(comp, index, name):
    assert len(comp.tasks) == len(COMP)
    task = comp.tasks[index]
    assert task.name == name and task.suite == comp.name
    assert task.max_new_tokens == 24
    seen = set()
    for split, size in zip(SPLITS, (1000, 200, 200)):
        examples = getattr(task, split)
        assert len(examples) == size
        for e in examples:
            assert e.prompt.endswith("\nAnswer:") and e.prompt not in seen
            seen.add(e.prompt)
            assert interpret_compositional(e.prompt) == e.answer
            if name == "comp_program":
                state, branch, result = e.prompt.removesuffix("\nAnswer:").split(" | ")
                assert state.startswith("STATE: ")
                assert re.fullmatch(r"k = IF gt\(a, b\) THEN (add|sub|mul)\(a, c\) "
                                    r"ELSE (add|sub|mul)\(b, c\)", branch)
                assert re.fullmatch(r"EVAL (add|sub|mul)\(k, d\)", result)
        check_scores(task, examples)


def test_thread_operand_domains_and_arithmetic_fact_splits(comp, trace_data):
    domains = {"comp_arith": range(10, 30), "comp_branch": range(30, 50),
               "comp_program": range(1, 10)}
    operands = {name: set() for name in domains}
    facts = {split: set() for split in SPLITS}
    buckets = {"train": range(6), "eval": range(6, 8), "test": range(8, 10)}
    # Different seeds and suite layouts must agree on each fact's split.
    for suite in (comp, load_suite_hybrid(seed=91)):
        for task in suite.tasks:
            if task.name not in domains:
                continue
            for split in SPLITS:
                for e in getattr(task, split):
                    state = {k: int(v) for k, v in re.findall(r"([a-d])=(\d+)", e.prompt)}
                    assert set(state) == set("abcd")
                    operands[task.name].update(state.values())
                    if task.name == "comp_arith":
                        op, a, b = re.search(r"OP: (\w+)\((\w), (\w)\)", e.prompt).groups()
                        facts[split].add((op, state[a], state[b]))
                        assert hash_bucket(f"{op}:{state[a]}:{state[b]}") in buckets[split]

    for name, domain in domains.items():
        assert operands[name] == set(domain)
    for left, right in combinations(operands.values(), 2):
        assert left.isdisjoint(right)
    for left, right in combinations(facts.values(), 2):
        assert left and right and left.isdisjoint(right)


@pytest.mark.parametrize("body,answer", [
    ("STATE: a=4, b=9, c=2 | QUERY: a", "4"),
    ("STATE: a=4, b=9, c=2 | OP: sub(a, b)", "-5"),
    ("STATE: a=4, b=9, c=2 | IF gt(a, b) THEN add(a, c) ELSE mul(b, c)", "18"),
    ("STATE: a=9, b=4, c=2 | IF gt(a, b) THEN add(a, c) ELSE mul(b, c)", "11"),
    ("ITEMS: [3, 8, 2, 7] | FILTER gt(x, 4) | MAP add(x, 2)", "[10, 9]"),
    ("STATE: a=4 | f(x)=mul(x, 2); g(x)=add(x, 3) | EVAL f(g(a))", "14"),
    ("ITEMS: [3, 8, 2, 7] | FILTER gt(x, 4) | MAP mul(x, 2) | REDUCE sum", "30"),
    ("ITEMS: [1, 1, 1, 2] | FILTER gt(x, 5) | MAP mul(x, 2) | REDUCE count", "0"),
    ("STATE: a=2, b=4, c=3 | f(x)=sub(x, 1); g(x)=mul(x, 2) | "
     "EVAL IF gt(a, b) THEN f(g(a)) ELSE IF gt(b, c) THEN g(f(b)) ELSE f(g(c))", "6"),
    ("STATE: a=2, b=4, c=7 | f(x)=sub(x, 1); g(x)=mul(x, 2) | "
     "EVAL IF gt(a, b) THEN f(g(a)) ELSE IF gt(b, c) THEN g(f(b)) ELSE f(g(c))", "13"),
    ("STATE: a=4, b=9, c=2, d=7 | k = IF gt(a, b) THEN add(a, c) ELSE mul(b, c) "
     "| EVAL sub(k, d)", "11"),
    ("STATE: a=9, b=4, c=2, d=7 | k = IF gt(a, b) THEN add(a, c) ELSE mul(b, c) "
     "| EVAL sub(k, d)", "4"),
    ("STATE: a=4, b=9, c=2 | ITEMS: [3, 8, 2, 7]\n"
     "k = IF gt(a, b) THEN add(a, c) ELSE mul(b, c)\n"
     "FILTER gt(x, c) | MAP sub(x, k)\nREDUCE max", "-10"),
])
def test_interpreter_against_hand_solved_programs(body, answer):
    assert interpret_compositional(body + "\nAnswer:") == answer


def test_seed_and_split_size_do_not_leak_compositional_prompts(comp):
    small = load_suite_compositional(13, 7, 5, seed=0)
    another = load_suite_compositional(13, 7, 5, seed=91)
    for task, original, changed in zip(small.tasks, comp.tasks, another.tasks):
        for split in SPLITS:
            subset = getattr(task, split)
            assert getattr(original, split)[:len(subset)] == subset
            assert getattr(changed, split) != subset
            for other in set(SPLITS) - {split}:
                assert {e.prompt for e in getattr(changed, split)}.isdisjoint(
                    e.prompt for e in getattr(original, other))


def test_hybrid_spaced_thread_and_foreign_tasks(trace_data):
    hybrid = load_suite_hybrid(max_train=7, max_eval=3, max_test=4, seed=13)
    assert hybrid.compositional_thread == [1, 5, 9] and len(hybrid.tasks) == 10
    assert [t.name for t in hybrid.tasks] == [
        "C-STANCE", "comp_arith", "FOMC", "MeetingBank", "Py150", "comp_branch",
        "ScienceQA", "NumGLUE-cm", "20Minuten", "comp_program",
    ]
    for i, task in enumerate(hybrid.tasks):
        assert task.suite == hybrid.name
        assert task.max_new_tokens == (128 if task.name in LONG_OUTPUT else 24)
        for split, size in zip(SPLITS, (7, 3, 4)):
            examples = getattr(task, split)
            assert len(examples) == size
            check_scores(task, examples)
            if i in hybrid.compositional_thread:
                assert all(interpret_compositional(e.prompt) == e.answer for e in examples)


def test_fixed_offline_general_anchors(anchor_data):
    anchors = load_general_anchors(8)
    assert anchors == load_general_anchors(8, split_role="eval")
    assert set(anchors) == {"lambada_openai", "arc_easy", "sciq", "piqa"}
    for name, examples in anchors.items():
        assert len(examples) == len({e.meta["row_index"] for e in examples}) == 8
        for e in examples:
            assert len(e.meta["revision"]) == 40
            if name == "lambada_openai":
                assert e.prompt == "" and e.answer.strip() and e.meta["split"] == "test"
            else:
                assert e.prompt.endswith("Answer:") and e.meta["split"] == "validation"
                assert e.meta["choices"][e.meta["answer_index"]] == e.answer
                assert all(choice.strip() for choice in e.meta["choices"])


def test_general_anchor_roles_are_disjoint_even_when_exhausted(anchor_data):
    calibration = load_general_anchors(10_000, seed=17, split_role="calibration")
    evaluation = load_general_anchors(10_000, seed=91, split_role="eval")
    assert calibration.keys() == evaluation.keys() == {"lambada_openai", "arc_easy", "piqa", "sciq"}
    for name in calibration:
        cal_ids = {e.meta["row_index"] for e in calibration[name]}
        eval_ids = {e.meta["row_index"] for e in evaluation[name]}
        assert cal_ids and eval_ids and cal_ids.isdisjoint(eval_ids)
        assert all(hash_bucket(str(i)) < 2 for i in cal_ids)
        assert all(hash_bucket(str(i)) >= 2 for i in eval_ids)
    passages = {e.answer for e in calibration["lambada_openai"]}
    assert passages.isdisjoint(e.answer for e in evaluation["lambada_openai"])


def test_general_anchors_reject_unknown_role():
    with pytest.raises(ValueError, match="split_role"):
        load_general_anchors(split_role="train")


class ByteTokenizer:
    # Simulate an LM that uses EOS for padding.
    bos_token_id = 256
    eos_token_id = 257
    pad_token_id = None

    def encode(self, text, *, add_special_tokens):
        assert add_special_tokens is False
        return list(text.encode())


def test_sft_batch_masks_prompt_padding_and_scores_answer_and_eos():
    rows = [TaskExample("AB", "é", {}), TaskExample("C", " Z", {}), TaskExample("", "Q", {})]
    batch = tokenize_sft_examples(rows, ByteTokenizer())
    ids, labels, mask = batch
    assert ids.tolist() == [[65, 66, 195, 169, 257], [67, 32, 90, 257, 257], [256, 81, 257, 257, 257]]
    assert labels.tolist() == [[-100, -100, 195, 169, 257], [-100, 32, 90, 257, -100],
                               [-100, 81, -100, -100, -100]]
    assert mask.tolist() == [[1, 1, 1, 1, 1], [1, 1, 1, 1, 0], [1, 1, 0, 0, 0]]
    assert ids.dtype == labels.dtype == mask.dtype == torch.long
    assert set(batch._asdict()) == {"input_ids", "labels", "attention_mask"}


def test_sft_truncation_preserves_context_and_eos():
    tokenizer = ByteTokenizer()
    rows = [TaskExample("ABCDEF", "GH", {}), TaskExample("XY", "abcde", {})]
    ids, labels, mask = tokenize_sft_examples(rows, tokenizer, max_length=4)
    assert ids.tolist() == [[70, 71, 72, 257], [89, 97, 98, 257]]
    assert labels.tolist() == [[-100, 71, 72, 257], [-100, 97, 98, 257]]
    assert torch.all(mask == 1)
    with pytest.raises(ValueError, match="context token"):
        tokenize_sft_examples(rows, tokenizer, max_length=1)
