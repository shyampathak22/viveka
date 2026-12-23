import copy
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM

from scripts import run_practical_baselines as runner
from viveka.suites import TaskExample, TaskSpec, score_exact
from viveka.trainer import _collate_rows, train_sft_stage
from viveka.viveka import _Probe, _ieee, target_linears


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


def _model(arch="llama"):
    cfg = AutoConfig.for_model(
        arch, vocab_size=48, hidden_size=16, intermediate_size=24, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, head_dim=8, max_position_embeddings=256,
        bos_token_id=1, eos_token_id=2, pad_token_id=0, tie_word_embeddings=arch != "gpt_neox",
    )
    return AutoModelForCausalLM.from_config(cfg).eval()


@pytest.mark.parametrize("arch", ["llama", "gpt_neox", "qwen3"])
def test_lora_zero_init_only_adapters_and_exact_merge(arch):
    model = _model(arch)
    base = copy.deepcopy(model)
    targets = target_linears(base)
    ids = torch.randint(3, 48, (3, 16))
    runner.apply_lora(model, 8)
    wrapped = {name: mod for name, mod in model.named_modules() if isinstance(mod, runner.LoRALinear)}
    assert wrapped.keys() == targets.keys()
    assert {p for p in model.parameters() if p.requires_grad} == {p for m in wrapped.values() for p in (m.A, m.B)}
    for name, mod in wrapped.items():
        assert mod.alpha == 16 and mod.A.count_nonzero() and not mod.B.count_nonzero()
        assert torch.equal(mod.merged_weight(), targets[name].weight)
    assert torch.equal(model(ids).logits, base(ids).logits)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.003,
                            betas=(.9, .95), weight_decay=0.)
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(model(ids[:, :-1]).logits.flatten(0, 1), ids[:, 1:].flatten()).backward()
        opt.step()
    expected = model(ids).logits.detach()
    merged = {}
    for name, mod in wrapped.items():
        assert torch.equal(mod.base.weight, targets[name].weight)
        merged[name] = targets[name].weight + 2 * (mod.B @ mod.A)
    runner.merge_lora(model)
    assert all(torch.equal(model.get_submodule(k).weight, w) for k, w in merged.items())
    torch.testing.assert_close(model(ids).logits, expected, atol=2e-7, rtol=1e-5)
    delta = runner.weight_l2_delta(model, base)
    assert 0 < delta < math.inf
    assert delta == pytest.approx(math.sqrt(sum((w - targets[k].weight).square().sum().item()
                                               for k, w in merged.items())))


def test_ancestral_probe_and_exact_forward_kl_all_parameters():
    student = _model()
    teacher = copy.deepcopy(student).requires_grad_(False)
    ids = runner.self_probe_rollouts(teacher, 7)
    assert ids.shape == (16, 128)
    with _ieee(torch.device("cpu")):
        probe = _Probe(teacher, {}, {}, "bf16", False)
        gen = torch.Generator().manual_seed(7)
        q = probe.unigram(None, 4, 128, gen)
        assert torch.equal(ids, probe.sample(q, 16, 128, 16, gen))
    assert runner.self_distill_kl(student, teacher, ids).item() == 0.
    opt = torch.optim.AdamW(student.parameters(), lr=.02, betas=(.9, .95), weight_decay=0.)
    F.cross_entropy(student(ids[:4]).logits.flatten(0, 1), ids[:4].roll(-1, 1).flatten()).backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    kl = runner.self_distill_kl(student, teacher, ids)
    with torch.no_grad():
        lp = teacher(ids).logits.double().log_softmax(-1)
        lq = student(ids).logits.double().log_softmax(-1)
        expected = (lp.exp() * (lp - lq)).sum(-1).mean().item()
    assert kl.item() > 0
    assert kl.item() == pytest.approx(expected, rel=1e-5, abs=1e-7)
    kl.backward()
    for p in student.parameters():
        assert p.requires_grad and p.grad is not None and p.grad.isfinite().all() and p.grad.count_nonzero()
    assert all(not p.requires_grad and p.grad is None for p in teacher.parameters())


def test_stronger_distillation_reduces_drift():
    base = _model().requires_grad_(False)
    ids = runner.self_probe_rollouts(base, 0)
    batch = _collate_rows([([1, 3, i, 11, 12, 13], [-100, -100, -100, 11, 12, 13]) for i in range(4, 8)], 0)

    def drift(beta):
        model = copy.deepcopy(base)
        config = dict(rank=None, seed=0, steps=8, batch_size=4, grad_accum=4, lr=.01, beta_kl=beta)
        costs = runner._train(model, base, [batch], config, torch.device("cpu"))
        assert costs["trainable_params"] == sum(p.numel() for p in base.parameters())
        assert costs["train_tokens"] == 8 * 4 * 4 * 3
        assert costs["probe_tokens_per_step"] == ids.numel()
        assert costs["ref_model_bytes"] == sum(t.numel() * t.element_size()
                                               for t in (*base.parameters(), *base.buffers()))
        assert costs["ref_model_vram_bytes"] == 0
        with torch.no_grad():
            return runner.self_distill_kl(model.eval(), base, ids).item(), runner.weight_l2_delta(model, base)

    kl0, l20 = drift(0.)
    kl10, l210 = drift(10.)
    assert 0 < kl10 < kl0
    assert 0 < l210 < l20


def test_accumulated_step_matches_joint_objective_before_one_clip():
    reference = _model().requires_grad_(False)
    model = copy.deepcopy(reference).requires_grad_(True)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(.035 * torch.randn_like(p))
    rows = [([1, 4, 5, 6], [-100, -100, -100, 6]), ([1, 7, 8, 9], [-100, 7, 8, 9])]
    full = _collate_rows(rows, 0)
    probes = torch.randint(3, 48, (7, 16))
    # One global mean over four scored answers, and one over 112 probe positions.
    logits = model(full["input_ids"][:, :-1]).logits
    ce = F.cross_entropy(logits.flatten(0, 1), full["labels"][:, 1:].flatten())
    (ce + 10 * runner.self_distill_kl(model, reference, probes)).backward()
    assert torch.nn.utils.clip_grad_norm_(model.parameters(), 1.) > 1
    expected = [p.grad.clone() for p in model.parameters()]

    opt = torch.optim.AdamW(model.parameters(), lr=0.)
    hook = runner._Distillation(model, reference, 10., seed=0, batch_size=3)
    hook.ids = probes  # final chunk has only one row
    opt.register_step_pre_hook(hook)
    train_sft_stage(model, opt, [_collate_rows([row], 0) for row in rows], steps=1, grad_accum=2,
                    bf16=False, max_grad_norm=None, track_weight_l2=False, device="cpu")
    for p, grad in zip(model.parameters(), expected, strict=True):
        torch.testing.assert_close(p.grad, grad, atol=1e-7, rtol=1e-5)


def test_cli_and_calibration_only_matching(posttrain_sweep):
    args = runner.parse_args(["--arch", "smollm2-360m", "--sweep-dir", str(posttrain_sweep)])
    assert (args.steps, args.max_seq_len, args.calibration_steps, args.n_points) == (150, 384, 120, 7)
    assert args.methods == ["lora_r8", "lora_r16", "lora_r32", "self_distill"]
    assert args.seeds == list(range(5))
    assert runner.parse_args(["--arch", "qwen3-0.6b", "--methods", "self_distill"]).methods == ["self_distill"]
    with pytest.raises(SystemExit):
        runner.parse_args(["--seeds", "1", "1"])
    scores = runner._reference_scores(args.sweep_dir, args.arch)
    target = .5 * sum(scores.values())
    assert target == 0.66796875
    grid = [dict(split="val", anchor_split_role="calibration", seed=0, task_acc=acc, lambada_kl=kl,
                 lr=lr, beta_kl=beta) for acc, kl, lr, beta in [
                     (.8, .01, 1e-4, .1), (target, .2, 2e-4, 1.), (target, .1, 3e-4, 10.)]]
    assert runner._select(grid, target) == grid[-1]
    for field, value in (("split", "test"), ("anchor_split_role", "eval"), ("seed", 1)):
        with pytest.raises(ValueError, match="calibration"):
            runner._select([*grid, dict(grid[0], **{field: value})], target)


class _Tokenizer:
    pad_token_id, bos_token_id, eos_token_id = 0, 1, 2
    all_special_ids = [0, 1, 2]

    def encode(self, text, add_special_tokens=False):
        return [int(s) for s in text.split()]

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(str(i) for i in ids if i not in self.all_special_ids)


def _suite(name, n_test):
    train = [TaskExample(f"4 5 {i}", "12", {}) for i in range(6, 14)]
    val = [TaskExample("7 14", "15", {})]
    test = [TaskExample("8 16", "17", {})] if n_test else []
    return SimpleNamespace(tasks=[TaskSpec(name, "tiny", "exact", train, val, test, score_exact)])


def test_tiny_cpu_end_to_end_and_resume(monkeypatch, posttrain_sweep):
    base = _model()
    original = copy.deepcopy(base.state_dict())
    arch = "smollm2-360m"
    roles = []
    prompts = []

    def anchors(n, seed, split_role):
        roles.append((n, seed, split_role))
        if split_role == "eval":
            assert (out / "calibration" / f"locked_{arch}.json").is_file()
        token = "18" if split_role == "calibration" else "19"
        choice = TaskExample(token, "20", dict(choices=["20", "21"], answer_index=0))
        return dict(arc_easy=[choice], piqa=[choice], sciq=[choice],
                    lambada_openai=[TaskExample("", token + " 22 23 24", {})])

    generation = runner.evaluate_generation_task

    def record_generation(model, tokenizer, examples, *args, **kwargs):
        prompts.append(examples[0].prompt)
        return generation(model, tokenizer, examples, *args, **kwargs)

    monkeypatch.setattr(runner, "evaluate_generation_task", record_generation)
    monkeypatch.setattr(runner.AutoTokenizer, "from_pretrained", lambda *a, **kw: _Tokenizer())
    monkeypatch.setattr(runner.AutoModelForCausalLM, "from_pretrained", lambda *a, **kw: base)
    for module in (runner, runner.phase3):
        monkeypatch.setattr(module, "load_suite_heterogeneous", lambda **kw: _suite("FOMC", kw["max_test"]))
        monkeypatch.setattr(module, "load_suite_compositional", lambda **kw: _suite("comp_arith", kw["n_test"]))
        monkeypatch.setattr(module, "load_general_anchors", anchors)

    with TemporaryDirectory(dir=Path.cwd()) as directory:
        out = Path(directory) / arch
        argv = ["--device", "cpu", "--arch", arch, "--steps", "2", "--calibration-steps", "1",
                "--seeds", "0", "1", "--n-points", "2", "--out-dir", directory,
                "--sweep-dir", str(posttrain_sweep)]
        summary = runner.main(argv)
        summary_path = out / f"summary_{arch}_practical_baselines.json"
        assert json.loads(summary_path.read_text()) == summary
        assert roles == [(32, 0, "calibration"), (64, 0, "eval")]
        assert prompts == ["7 14"] * (12 * 2) + ["8 16"] * (8 * 2)
        cal_files = list((out / "calibration").glob("*_s0.json"))
        assert len(cal_files) == 12
        cal = [json.loads(p.read_text()) for p in cal_files]
        assert all(r["split"] == "val" and r["anchor_split_role"] == "calibration" for r in cal)
        assert {(r["beta_kl"], r["lr"]) for r in cal if r["variant"] == "self_distill"} == {
            (b, lr) for b in (.1, 1., 10.) for lr in (1e-6, 1e-3)}
        assert set(summary["variants"]) == set(runner.METHODS)
        for method, stats in summary["variants"].items():
            assert stats["n_seeds"] == stats["task_acc"]["n"] == 2
            expected = (sum(p.numel() for p in base.parameters()) if method == "self_distill" else
                        runner.RANKS[method] * sum(m.in_features + m.out_features for m in target_linears(base).values()))
            for seed in (0, 1):
                row = json.loads((out / f"{arch}_{method}_s{seed}.json").read_text())
                assert row["split"] == "test" and row["anchor_split_role"] == "eval"
                assert row["lr"] == stats["lr"] and row["beta_kl"] == stats["beta_kl"]
                assert (row["batch_size"], row["grad_accum"], row["steps"]) == (4, 4, 2)
                assert row["trainable_params"] == expected
                assert row["optimizer_memory_bytes"]["by_key_bytes"]["exp_avg"]["cpu"] == 4 * expected
                assert all(math.isfinite(row[k]) for k in runner.METRICS)
                assert row["task_acc"] == .5 * (row["fomc_acc"] + row["comp_acc"])
                assert row["anchor_mc_avg"] == pytest.approx(sum(row["anchor_mc"].values()) / 3)
                assert row["lambada_ppl"] == pytest.approx(math.exp(row["lambada_nll"]))
                assert row["peak_gpu_vram_gb"] == row["ref_model_vram_bytes"] == 0
                assert (row["ref_model_bytes"] > 0) == (method == "self_distill")
                assert row["throughput_tok_s"] == pytest.approx(row["train_tokens"] / row["train_wall_s"])
                assert row["weight_l2_delta"] > 0
        assert all(torch.equal(original[k], v) for k, v in base.state_dict().items())

        broken = out / f"{arch}_lora_r8_s0.json"
        broken.write_text("{")
        invalid = out / f"{arch}_self_distill_s1.json"
        invalid.write_text(json.dumps(dict(json.loads(invalid.read_text()), ref_model_bytes=0)))
        prompts.clear()
        summary = runner.main(argv)
        assert prompts == ["8 16"] * 4
        assert json.loads(broken.read_text())["seed"] == 0
        assert json.loads(invalid.read_text())["ref_model_bytes"] > 0
        monkeypatch.setattr(runner.AutoTokenizer, "from_pretrained", lambda *a, **kw: pytest.fail("cache miss"))
        summary_path.unlink()
        assert runner.main(argv) == summary
        assert json.loads(summary_path.read_text()) == summary
