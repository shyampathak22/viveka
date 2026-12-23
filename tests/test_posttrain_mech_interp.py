import copy
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest
import torch
from transformers import AutoConfig, AutoModelForCausalLM

from scripts import run_posttrain_mech_interp as runner
from viveka import mech_interp as mi
from viveka.suites import TaskExample, TaskSpec
from viveka.trainer import _collate_rows


@pytest.fixture(autouse=True)
def cpu():
    threads = torch.get_num_threads()
    rng = torch.random.get_rng_state()
    precision = torch.get_float32_matmul_precision()
    torch.set_num_threads(1)
    torch.random.default_generator.manual_seed(41)
    yield
    torch.set_float32_matmul_precision(precision)
    torch.random.set_rng_state(rng)
    torch.set_num_threads(threads)


@pytest.fixture
def out_dir():
    with TemporaryDirectory(dir=Path.cwd()) as directory:
        yield Path(directory)


def _model(arch="llama"):
    cfg = AutoConfig.for_model(
        arch, vocab_size=64, hidden_size=16, intermediate_size=24, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, head_dim=8, max_position_embeddings=256,
        bos_token_id=1, eos_token_id=2, pad_token_id=0, tie_word_embeddings=True,
    )
    return AutoModelForCausalLM.from_config(cfg).eval()


class _Tokenizer:
    pad_token_id, bos_token_id, eos_token_id = 0, 1, 2
    all_special_ids = [0, 1, 2]

    def __len__(self):
        return 60

    def encode(self, text, add_special_tokens=False):
        return [int(s) for s in text.split()]

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(str(i) for i in ids if i not in self.all_special_ids)


def _suite(name, start):
    train = [TaskExample(f"{start} {i} 6 7", str(30 + i % 2), {}) for i in range(4, 16)]
    test = [TaskExample(f"{start} 22 23 {i}", "31", {}) for i in range(4, 8)]
    # Would fail tokenization if calibration data were used.
    cal = [TaskExample("calibration", "never", {})]
    task = TaskSpec(name, "tiny", "exact", train, cal, test, lambda pred, gold, meta: float(pred == gold))
    return SimpleNamespace(tasks=[task])


def _finite(data):
    if isinstance(data, dict):
        for value in data.values():
            _finite(value)
    elif isinstance(data, list):
        for value in data:
            _finite(value)
    elif not isinstance(data, str):
        assert data is not None and math.isfinite(data)


def test_end_to_end_locked_training_paired_summary_and_resume(monkeypatch, out_dir, posttrain_sweep):
    monkeypatch.setattr(runner, "LR_CONFIG", str(posttrain_sweep / "{arch}/lr_config_{arch}.json"))
    base = _model()
    weights = copy.deepcopy(base.state_dict())
    # Recent transformers lazily installs persistent attention-output hooks.
    with mi._eval(base, attention=True):
        mi._features(base, torch.tensor([[1, 3, 4]]), lambda i, w: None)
    hooks = [(dict(m._forward_hooks), dict(m._forward_pre_hooks)) for m in base.modules()]
    monkeypatch.setattr(runner.AutoModelForCausalLM, "from_pretrained", lambda *a, **kw: base)
    monkeypatch.setattr(runner.AutoTokenizer, "from_pretrained", lambda *a, **kw: _Tokenizer())
    monkeypatch.setattr(runner.phase3, "load_suite_heterogeneous", lambda **kw: _suite("FOMC", 18))
    monkeypatch.setattr(runner.phase3, "load_suite_compositional", lambda **kw: _suite("comp_arith", 19))

    def anchors(n, seed, split_role):
        assert (n, seed, split_role) == (64, 0, "eval")
        return {"lambada_openai": [TaskExample("", f"{i} 40 41 6 10 12", {}) for i in range(5, 13)]}

    monkeypatch.setattr(runner.phase3, "load_general_anchors", anchors)
    methods, seeds = ["adamw", "soap", "viveka"], [1, 0]
    arch = "smollm2-360m"
    argv = ["--device", "cpu", "--out-dir", str(out_dir), "--steps", "3", "--seeds", "1", "0",
            "--eval-batches", "1", "--top-k", "3"]
    runner.main(argv)
    summary_path = out_dir / f"summary_posttrain_{arch}.json"
    summary = json.loads(summary_path.read_text())
    _finite(summary)
    assert summary["methods"] == methods and summary["seeds"] == seeds
    assert summary["lrs"] == dict(adamw=3.16e-5, soap=9.49e-5, viveka=1e-4)
    paths = {(m, s): out_dir / f"posttrain_{arch}_{m}_s{s}.json" for m in methods for s in seeds}
    assert set(out_dir.iterdir()) == {*paths.values(), summary_path}
    runs = {key: json.loads(path.read_text()) for key, path in paths.items()}
    for (m, seed), r in runs.items():
        _finite(r)
        assert (r["method"], r["seed"], r["steps"]) == (m, seed, 3)
        assert (r["n_task"], r["n_base"]) == (4, 4)
        assert r["task_acc"] == (r["fomc_acc"] + r["comp_acc"]) / 2
        if m == "viveka":
            assert r["opt_kwargs"]["fisher_mode"] == "fixed"
            assert r["opt_kwargs"]["mu"] == 10 and r["refresh_count"] == 1
        assert r["knockout"]["base_kl"] > 0
        assert all(x["delta_l2"] > 0 for x in r["knockout"]["knockouts"])
        assert len(r["cka"]) == len(r["cooption"]["layers"]) == len(r["induction"]["layers"]) == 2
        for row in r["cka"]:
            assert row["base_minus_task_cka"] == pytest.approx(row["base_cka"] - row["task_cka"])
        for domain in ("base", "task"):
            assert sum(r["cooption"][domain].values()) == pytest.approx(1)
        for key in ("induction_head_score", "outlier_ratio", "position0_mass"):
            stats = r["induction"][key]
            assert stats["delta"] == pytest.approx(stats["adapted"] - stats["base"])
            assert summary["induction"][key]["delta"][m]["n"] == 2
        assert runs["adamw", seed]["induction"]["heads"]["base"] == r["induction"]["heads"]["base"]
    assert {(x["layer"], x["component"]) for x in summary["knockout"]} == {
        (i, kind) for i in range(2) for kind in ("attn", "mlp")}
    for row in summary["knockout"]:
        for metric in ("task_loss_increase", "base_kl_reduction", "delta_l2",
                       "delta_effective_rank", "subspace_overlap_top_k"):
            assert row[metric]["viveka_minus_adamw"]["n"] == 2
    for other in ("adamw", "soap"):
        for q in ("Q1", "Q2", "Q3", "Q4"):
            deltas = [runs["viveka", s]["cooption"]["task"][q] - runs[other, s]["cooption"]["task"][q]
                      for s in seeds]
            mean = sum(deltas) / 2
            margin = 12.7062047364 * abs(deltas[0] - deltas[1]) / 2
            stats = summary["cooption"]["task"][q][f"viveka_minus_{other}"]
            assert stats["n"] == 2
            assert stats["mean"] == pytest.approx(mean)
            assert stats["ci_low"] == pytest.approx(mean - margin)
            assert stats["ci_high"] == pytest.approx(mean + margin)
    assert all(torch.equal(p, weights[k]) for k, p in base.state_dict().items())
    assert all(p.grad is None for p in base.parameters())
    assert [(dict(m._forward_hooks), dict(m._forward_pre_hooks)) for m in base.modules()] == hooks

    def unexpected_load(*args, **kwargs):
        pytest.fail("cached runs must not load a tokenizer or model")

    monkeypatch.setattr(runner.AutoTokenizer, "from_pretrained", unexpected_load)
    monkeypatch.setattr(runner.AutoModelForCausalLM, "from_pretrained", unexpected_load)
    timestamps = [path.stat().st_mtime_ns for path in paths.values()]
    summary_path.unlink()
    runner.main(argv)
    assert [path.stat().st_mtime_ns for path in paths.values()] == timestamps
    assert json.loads(summary_path.read_text()) == summary
    assert runner._summary(list(runs.values())[::-1], methods, seeds)["cka"] == summary["cka"]
    with pytest.raises(ValueError, match="matched"):
        runner._summary(list(runs.values())[1:], methods, seeds)


@pytest.mark.parametrize("arch", ["llama", "gpt_neox", "qwen3"])
def test_batched_suffix_replay_matches_full_knockout_with_padding(arch):
    base = _model(arch)
    model = copy.deepcopy(base)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(.002 * torch.randn_like(p))
    original = copy.deepcopy(model.state_dict())
    # 19 live rows: tall for the residual-stream projections, wide for MLP down.
    base_batch = _collate_rows([([1] + list(range(3, n)), [-100] + list(range(3, n)))
                                for n in (8, 10, 7)], 0)
    task = _collate_rows([([4, 7, 9, 5, 28], [-100, -100, -100, -100, 28]),
                          ([3, 5, 6, 7, 8, 29, 30], [-100] * 5 + [29, 30])], 0)
    rows = mi._rows(base_batch)
    prompts = runner._prompts(rows)
    assert [p.tolist() for p in runner._prompts(mi._rows(task), task=True)] == [[[4, 7, 9, 5]], [[3, 5, 6, 7, 8]]]
    bases = runner._base_bases(base, prompts, 3)
    fast = runner._knockout(base, model, rows, mi._rows(task), bases, 3)
    ref = mi.layer_component_knockout(base, model, base_batch, task, top_k=3)
    assert fast["task_loss"] == pytest.approx(ref["task_loss"], abs=1e-6)
    assert fast["base_kl"] == pytest.approx(ref["base_kl"], abs=1e-7)
    for row, expected in zip(fast["knockouts"], [r for r in ref["knockouts"] if r["component"] != "block"],
                             strict=True):
        assert row["component"] == expected["component"]
        for k in expected.keys() - {"component"}:
            assert row[k] == pytest.approx(expected[k], abs=1e-6, rel=1e-5)
    assert all(torch.equal(p, original[k]) for k, p in model.state_dict().items())
    geometry = runner._circuit_geometry(base, prompts)
    domains = mi.analyze_domain_representations(base, {"a": prompts, "b": prompts})
    for k in ("position0_mass", "outlier_ratio"):
        assert geometry[k] == pytest.approx([row["per_domain"]["a"][k] for row in domains["layers"]])
