"""CPU-only B3 checks against the pinned, offline HF datasets."""

import copy
import json
import math
from pathlib import Path

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from scripts import run_option_b3_substantial_sft as b3
from viveka.trainer import _eval_metrics


@pytest.fixture(scope="module", autouse=True)
def cpu():
    threads, rng = torch.get_num_threads(), torch.random.get_rng_state()
    torch.set_num_threads(1)
    torch.random.default_generator.manual_seed(17)
    yield
    torch.random.set_rng_state(rng)
    torch.set_num_threads(threads)


class ByteTokenizer:
    pad_token_id, bos_token_id, eos_token_id = 0, 1, 2
    all_special_ids = [0, 1, 2]

    def encode(self, text, add_special_tokens=False):
        return [3 + byte for byte in text.encode()]

    def decode(self, ids, **kwargs):
        return bytes(i - 3 for i in ids if i >= 3).decode(errors="replace")


def tiny_model():
    config = LlamaConfig(vocab_size=259, hidden_size=24, intermediate_size=36, num_hidden_layers=1,
                         num_attention_heads=3, num_key_value_heads=1, head_dim=8, max_position_embeddings=2048,
                         bos_token_id=1, eos_token_id=2, pad_token_id=0, tie_word_embeddings=True)
    return LlamaForCausalLM(config).cpu().eval().requires_grad_(False)


def test_real_splits_default_sizes_repeatable_globally_unique_and_official_gsm8k(sft_data):
    splits = b3.load_sft_splits()
    assert splits == b3.load_sft_splits(seed=42)
    assert b3.prompt_hash("  Foo\nＢAR ") == b3.prompt_hash("foo bar")
    seen = set()
    gsm = {s: b3._rows("math", s) for s in ("train", "test")}
    for role, size in (("train", 1500), ("calibration", 96), ("test", 96)):
        assert set(splits[role]) == {"code", "medical", "math"}
        for domain, examples in splits[role].items():
            assert len(examples) == size
            for ex in examples:
                key = b3.prompt_hash(ex.prompt)
                assert key == ex.meta["prompt_hash"] and key not in seen
                seen.add(key)
                assert ex.meta["split"] == role and ex.answer.strip()
                if domain == "math":
                    source = "test" if role == "test" else "train"
                    assert ex.meta["source_split"] == source
                    row = gsm[source][ex.meta["row_index"]]
                    assert ex.prompt == f"Problem: {row['question'].strip()}\nSolution:\n"
                    assert ex.answer == row["answer"]
                elif domain == "medical":
                    assert ex.prompt.startswith("Question: ") and ex.prompt.endswith("\nAnswer:\n")
                else:
                    assert ex.prompt.startswith("Instruction: ") and ex.prompt.endswith("\nResponse:\n")
                    assert "\nInput: \n" not in ex.prompt
    assert len(seen) == 3 * (1500 + 96 + 96)
    code = splits["train"]["code"]
    assert 0 < sum("\nInput: " in ex.prompt for ex in code) < len(code)


def test_calibration_never_opens_gsm_test_and_caps_do_not_change_training(monkeypatch, sft_data):
    expected = b3.load_sft_splits(12, 6, 8)
    original = b3._rows

    def guarded(name, split):
        assert split != "test"
        return original(name, split)

    monkeypatch.setattr(b3, "_rows", guarded)
    actual = b3.load_sft_splits(12, 6, 0)
    assert actual["train"] == expected["train"]
    assert actual["calibration"] == expected["calibration"]
    assert not any(actual["test"].values())


@pytest.fixture(scope="module")
def anchors(sft_anchors):
    return b3.load_anchors("test")


def test_anchor_roles_disjoint_and_complete(anchors):
    cal = b3.load_anchors("calibration")
    assert set(cal) == set(anchors) == {*b3.MC_TASKS, "lambada_openai"}
    for name, examples in anchors.items():
        assert len(examples) == len(cal[name]) == 64
        ids = {ex.meta["row_index"] for ex in examples}
        assert len(ids) == 64 and ids.isdisjoint(ex.meta["row_index"] for ex in cal[name])
        if name in ("winogrande", "hellaswag"):
            assert all(ex.meta["split"] == "validation" for ex in examples)
            assert {b3.prompt_hash(ex.prompt) for ex in examples}.isdisjoint(
                b3.prompt_hash(ex.prompt) for ex in cal[name])


@torch.no_grad()
def _suffix_ll(model, tokenizer, prefix, tail):
    # Independent dense oracle: align true labels, mask every context position.
    ids = torch.tensor([tokenizer.encode(prefix + tail)])
    labels = ids.clone()
    labels[:, :len(tokenizer.encode(prefix))] = -100
    loss = model(ids, labels=labels, use_cache=False).loss.item()
    return -loss * len(tokenizer.encode(tail))


@pytest.mark.parametrize("name", ["hellaswag", "winogrande"])
def test_new_mc_tasks_score_only_conditional_continuations(name, anchors):
    model, tokenizer = tiny_model(), ByteTokenizer()
    examples = anchors[name][:5]
    scorer = b3.evaluate_hellaswag if name == "hellaswag" else b3.evaluate_winogrande
    result = scorer(model, tokenizer, examples, torch.device("cpu"))
    assert 0 <= result["acc"] <= 1 and result["n"] == len(result["per_item"]) == 5
    assert set(result["per_item"]) <= {0, 1}
    expected = []
    for ex in examples:
        if name == "hellaswag":
            assert len(ex.meta["choices"]) == 4
            scores = [_suffix_ll(model, tokenizer, ex.prompt, ending) / len(ending.encode())
                      for ending in ex.meta["choices"]]
        else:
            prefix, tail = ex.prompt.split("_")
            assert len(ex.meta["choices"]) == 2
            scores = [_suffix_ll(model, tokenizer, prefix + option, tail) for option in ex.meta["choices"]]
        expected.append(int(scores.index(max(scores)) == ex.meta["answer_index"]))
    assert result["per_item"] == expected
    assert result["acc"] == sum(expected) / len(expected)
    if name == "hellaswag":
        assert result["per_item_byte"] == expected and result["acc_byte"] == result["acc"]


def test_paired_changes_track_exchanges_even_if_mean_unchanged():
    assert b3.mc_changes([1, 0, 1, 0, 1, 0], [0, 1, 1, 0, 0, 1]) == {"mc_lost": 2, "mc_gained": 2}
    assert b3.mc_changes([0, 1, 1], [0, 0, 0]) == {"mc_lost": 2, "mc_gained": 0}
    with pytest.raises(ValueError):
        b3.mc_changes([1, 0], [1])


@pytest.fixture(scope="module")
def data(sft_data, sft_anchors):
    return b3.prepare_data(ByteTokenizer(), "test", n_train=5, n_test=2, n_anchors=2, max_seq_len=128)


@torch.no_grad()
def test_cpu_reference_cache_matches_dense_forward_kl(data):
    base, device = tiny_model(), torch.device("cpu")
    cache = b3.reference_logprobs(base, data.lambada, device)
    other = copy.deepcopy(base)
    other.model.embed_tokens.weight.add_(.02 * torch.randn_like(other.model.embed_tokens.weight))
    dense = []
    for row, batch in zip(cache, data.lambada, strict=True):
        x = batch["input_ids"][:, :-1]
        assert row.device.type == "cpu" and row.dtype == torch.float32 and row.shape == (x.size(1), 259)
        lp = base(x, use_cache=False).logits[0].double().log_softmax(-1)
        lq = other(x, use_cache=False).logits[0].double().log_softmax(-1)
        torch.testing.assert_close(row.double(), lp, atol=1e-6, rtol=1e-6)
        dense.append((lp.exp() * (lp - lq)).sum(-1))
    got = _eval_metrics(other, data.lambada, device, ref_logprobs=cache, tokenizer=ByteTokenizer())
    assert got["kl"] == pytest.approx(torch.cat(dense).mean().item(), abs=1e-7)


@pytest.mark.parametrize("method", ["adamw", "lora_r16", "viveka_mu10"])
def test_four_step_training_and_full_trajectory(method, data):
    base = tiny_model()
    original = copy.deepcopy(base.state_dict())
    run = b3.run_trial(base, ByteTokenizer(), data, arch="smollm2-360m", method=method, lr=.001, seed=0,
                       device="cpu", steps=4, eval_every=2, batch_size=2, grad_accum=2)
    traj = run["trajectory"]
    assert [row["step"] for row in traj] == [0, 2, 4]
    assert all(torch.equal(original[k], v) for k, v in base.state_dict().items())
    assert all(not p.requires_grad and p.device.type == "cpu" for p in base.parameters())
    if method == "lora_r16":
        assert 0 < run["trainable_params"] < sum(p.numel() for p in base.parameters())
    else:
        assert run["trainable_params"] == sum(p.numel() for p in base.parameters())
    if method == "viveka_mu10":
        kw = run["optimizer_kwargs"]
        assert (kw["mu"], kw["v_floor"], kw["scale_mode"], kw["transport_v"]) == (10., .1, "median", True)
        assert kw["probe_amp"] == "fp32" and kw["refresh_geo_tol"] == kw["tau_mem"] == .05
        assert run["n_refreshes"] >= 1 and run["geo_drift"] >= 0
    for row in traj:
        domains = row["per_domain"]
        assert set(domains) == {"code", "medical", "math"}
        for lm in domains.values():
            assert 0 < lm["bpb"] < math.inf and 0 < lm["token_nll"] < math.inf
            assert lm["ppl"] == pytest.approx(math.exp(lm["token_nll"]))
        assert row["sft_bpb"] == pytest.approx(sum(x["total_nats"] for x in domains.values()) / (
            math.log(2) * sum(x["total_utf8_bytes"] for x in domains.values())))
        assert 0 < row["lambada_bpb"] < math.inf
        assert row["lambada_ppl"] == pytest.approx(math.exp(row["lambada_token_nll"]))
        assert row["lambada_kl"] > 0 if row["step"] else row["lambada_kl"] == 0
        mc = row["anchor_mc"]
        assert set(mc) == set(b3.MC_TASKS)
        assert row["anchor_mc_avg"] == sum(v["acc"] for v in mc.values()) / 5
        before, after = [], []
        for name, scores in mc.items():
            assert len(scores["per_item"]) == scores["n"] == 2
            assert scores["acc"] == sum(scores["per_item"]) / 2
            before.extend(traj[0]["anchor_mc"][name]["per_item"])
            after.extend(scores["per_item"])
        assert row["mc_lost"] == sum(a == 1 and b == 0 for a, b in zip(before, after))
        assert row["mc_gained"] == sum(a == 0 and b == 1 for a, b in zip(before, after))
        memory = row["optimizer_memory_bytes"]
        assert memory["total_state_bytes"] == memory["cpu_state_bytes"]
        assert memory["gpu_state_bytes"] == row["peak_gpu_vram_gb"] == 0
        if row["step"]:
            assert memory["total_state_bytes"] > 0 and row["throughput_tok_s"] > 0
    assert run["optimizer_memory_bytes"] == traj[-1]["optimizer_memory_bytes"]
    assert traj[-1]["train_tokens"] > traj[1]["train_tokens"] > 0
    assert run["train_examples"] == 16  # Cross the 15-row epoch boundary without a short batch.
    assert run["train_input_tokens"] > run["train_tokens"]


def test_defaults_and_short_final_interval():
    for arch in b3.ARCH_REPOS:
        args = b3.parse_args(["--mode", "eval", "--arch", arch])
        assert args.batch_size * args.grad_accum == 16
        assert args.seeds == [0, 1, 2]
        assert b3.checkpoints(args.steps, args.eval_every) == [0, 100, 200, 300, 400, 500, 600]
        assert b3.checkpoints(args.cal_steps, args.eval_every) == [0, 100, 150]
        kw = b3.optimizer_kwargs("viveka_mu3", arch, torch.device("cpu"))
        assert kw["mu"] == 3 and kw["park_basis_on_cpu"] == (arch == "qwen3-0.6b")


def test_calibrate_lock_eval_resume_and_student_t_summary(monkeypatch, sft_data, sft_anchors):
    # Run the real CLI paths without writing experiment files or loading
    # production-size weights. Keep serialized records in memory across calls.
    files = {}
    out = Path("in-memory-b3")
    read, serialize = Path.read_text, b3._result

    def read_text(path, *args, **kwargs):
        if out not in path.parents:
            return read(path, *args, **kwargs)
        if path not in files:
            raise FileNotFoundError(path)
        return files[path]

    def save(record, path):
        obj = serialize(record, None)
        files[path] = json.dumps(obj, allow_nan=False)
        return obj

    base = tiny_model()
    monkeypatch.setattr(Path, "read_text", read_text)
    monkeypatch.setattr(b3, "_result", save)
    monkeypatch.setattr(b3, "LR_GRID", (.0001, .001))
    monkeypatch.setattr(b3.AutoModelForCausalLM, "from_pretrained", lambda *a, **kw: base)
    monkeypatch.setattr(b3.AutoTokenizer, "from_pretrained", lambda *a, **kw: ByteTokenizer())
    arch = "smollm2-360m"
    options = ["--arch", arch, "--methods", "soap", "anchor", "--out-dir", str(out),
               "--device", "cpu", "--batch-size", "2", "--grad-accum", "1", "--max-seq-len", "64",
               "--cal-steps", "1", "--steps", "1", "--n-train", "3", "--n-calibration", "1",
               "--n-test", "1", "--n-anchors", "1"]
    lock = b3.main([*options, "--mode", "calibrate"])
    path = out / arch / f"lr_config_sft_{arch}.json"
    assert json.loads(files[path]) == lock
    for method in ("soap", "anchor"):
        trials = [json.loads(v) for k, v in files.items() if k.parent.name == "calibration" and method in k.name]
        assert len(trials) == 2 and all(t["split"] == t["anchor_split_role"] == "calibration" for t in trials)
        assert lock[method] == min((t["trajectory"][-1]["sft_bpb"], t["trajectory"][-1]["lambada_kl"],
                                    t["lr"]) for t in trials)[2]
    evaluate = [*options, "--mode", "eval", "--lr-config", str(path)]
    summary = b3.main(evaluate)
    assert json.loads(files[out / arch / f"summary_{arch}.json"]) == summary
    for method, result in summary["methods"].items():
        runs = [json.loads(files[out / arch / f"{arch}_{method}_s{i}.json"]) for i in range(3)]
        assert all(r["split"] == r["anchor_split_role"] == "test" and r["lr"] == lock[method] for r in runs)
        stats = result["trajectory"][-1]["sft_bpb"]
        assert stats["n"] == 3 and stats["mean"] == pytest.approx(sum(r["trajectory"][-1]["sft_bpb"]
                                                                      for r in runs) / 3)
        assert stats["ci_high"] - stats["mean"] == pytest.approx(4.30265273 * stats["sem"])
        assert stats["mean"] - stats["ci_low"] == pytest.approx(4.30265273 * stats["sem"])
    monkeypatch.setattr(b3, "run_trial", lambda *a, **kw: pytest.fail("retrained a completed seed"))
    assert b3.main(evaluate) == summary
