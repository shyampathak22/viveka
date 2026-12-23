import copy
import importlib.util
import json
import math
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
import torch
from torch.nn import functional as F

from viveka.data_mix import make_synthetic_domain_shards
from viveka.mech_interp import (
    analyze_circuit_reclamation, analyze_domain_representations, analyze_posttrain_mechanisms,
    dual_prompt_cka, induction_head_score, layer_component_knockout, linear_cka,
    mlp_neuron_cooption, neuron_selectivity, participation_ratio, ridge_probe_accuracy,
)
from viveka.model_mup import ModernTransformer, MuPConfig, _rope_table, _rotate


@pytest.fixture(autouse=True)
def cpu():
    threads, rng = torch.get_num_threads(), torch.random.get_rng_state()
    torch.set_num_threads(1)
    torch.random.default_generator.manual_seed(31)
    yield
    torch.random.set_rng_state(rng)
    torch.set_num_threads(threads)


def _modern():
    return ModernTransformer(MuPConfig(
        d_model=16, d_head=8, base_d_model=16, base_d_head=8, d_ff=24,
        vocab_size=64, n_layers=2, readout_zero_init=False, base_std=0.15))


@pytest.fixture(params=["modern", "llama", "gpt_neox", "qwen3"])
def model(request):
    if request.param == "modern":
        return _modern()
    from transformers import AutoConfig, AutoModelForCausalLM
    cfg = AutoConfig.for_model(
        request.param, vocab_size=64, hidden_size=16, intermediate_size=24, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, head_dim=8, max_position_embeddings=64,
        bos_token_id=1, eos_token_id=2, pad_token_id=0,
    )
    return AutoModelForCausalLM.from_config(cfg)


def _domains():
    return {d: [torch.randint(1, 64, (5, 7))] for d in ("web", "code", "math", "books", "bio")}


def _blocks(model):
    return model.layers if isinstance(model, ModernTransformer) else model.base_model.layers


def _loss(model, ids, labels):
    z = model(ids[:, :-1], use_cache=False).logits.double()
    return F.cross_entropy(z.flatten(0, 1), labels[:, 1:].flatten())


def test_selectivity_pr_and_ridge():
    a = torch.tensor([[0, 0, 0, 0], [0, 0, 2, 0], [2, 2, 0, 0], [4, 4, 4, 4]])
    stats = neuron_selectivity(a)
    assert stats["selectivity"].tolist() == pytest.approx([0, 1, 0.5, 0])
    assert stats["top_share"].tolist() == pytest.approx([0.25, 1, 0.5, 0.25])
    assert stats["shares"][1].tolist() == [0, 0, 1, 0]
    x = torch.randn(12, 6, dtype=torch.double)
    s = torch.linalg.svdvals(x - x.mean(0))
    assert participation_ratio(x + 40) == pytest.approx(float(s.square().sum() ** 2 / s.pow(4).sum()))
    assert participation_ratio(torch.ones(5, 4)) == 0
    assert participation_ratio(torch.eye(4)) == pytest.approx(3)
    groups = [row.repeat(7, 1) for row in torch.eye(4)]
    assert ridge_probe_accuracy(groups) == 1.0
    assert ridge_probe_accuracy([torch.ones(5, 4)] * 4) == 0.25
    with pytest.raises(ValueError, match="two sequences"):
        ridge_probe_accuracy([x[:1], x])


@pytest.mark.parametrize("n,d", [(8, 23), (30, 5)])
def test_linear_cka_matches_u_centered_grams(n, d):
    def u_center(x):
        k = (x @ x.T).fill_diagonal_(0)
        s = k.sum(0)
        return (k - (s[None] + s[:, None]) / (n - 2)
                + s.sum() / ((n - 1) * (n - 2))).fill_diagonal_(0)

    x = torch.randn(n, d, dtype=torch.double)
    y = torch.randn(n, d + 2, dtype=torch.double)
    kx, ky = u_center(x), u_center(y)
    expected = (kx * ky).sum() / (kx.norm() * ky.norm())
    assert linear_cka(x, y) == pytest.approx(float(expected), abs=1e-12)
    assert linear_cka(x, 3 * x.flip(1) + 1) == pytest.approx(1)
    assert linear_cka(x, torch.zeros_like(y)) is None
    with pytest.raises(ValueError, match="aligned"):
        linear_cka(x[:3], y[:3])


def test_domain_statistics_reference_and_padding():
    model = _modern().eval()
    domains = _domains()
    x = domains["web"][0]
    pad = F.pad(x, (2, 1), value=999)
    domains["web"] = [dict(input_ids=pad, attention_mask=pad.ne(999))]
    block = model.layers[0]
    with torch.no_grad():
        block.attn.q_proj.weight.zero_()  # Uniform over each causal prefix.
        h = model.embed_tokens(x)
        table = _rope_table(model.config, torch.arange(x.size(1)))
        h = h + block.attn(block.attn_norm(h), table, None, None, False)[0]
        pre = block.mlp_norm(h)
        a = F.silu(block.mlp.gate_proj(pre)) * block.mlp.up_proj(pre)
        h = h + block.mlp.down_proj(a)
    report = analyze_domain_representations(model, domains)
    assert report["trained_domains"] == ["web", "code", "math", "books"]
    assert report["tokens"]["web"] == x.numel()
    row = report["layers"][0]
    web = row["per_domain"]["web"]
    assert web["position0_mass"] == pytest.approx(sum(1 / j for j in range(2, 8)) / 6)
    assert web["outlier_ratio"] == pytest.approx(float(h.abs().max() / h.square().mean().sqrt()))
    assert web["token_pr"] == pytest.approx(participation_ratio(h.flatten(0, 1)))
    assert web["sequence_pr"] == pytest.approx(participation_ratio(h.mean(1)))
    activity = torch.tensor(row["mean_abs_activity"], dtype=torch.double)
    torch.testing.assert_close(activity[:, 0], a.double().abs().mean((0, 1)))
    shares = activity[:, :4] / activity[:, :4].sum(1, keepdim=True)
    assert row["trained"]["neurons"]["shares"] == shares.tolist()
    assert row["trained"]["top_share_gt_040"] == pytest.approx(float((shares.amax(1) > .4).double().mean()))
    assert row["trained"]["top_share_gt_050"] == pytest.approx(float((shares.amax(1) > .5).double().mean()))
    assert len(row["all"]["neurons"]["shares"][0]) == 5
    domains["bio"] = [torch.ones_like(x)]
    other = analyze_domain_representations(model, domains)
    assert other["layers"][0]["trained"] == row["trained"]


def test_paired_identity_and_domain_hooks_across_architectures(model):
    model.train()
    _blocks(model)[0].eval()
    modes = [mod.training for mod in model.modules()]
    implementation = getattr(model.config, "_attn_implementation", None)
    original = copy.deepcopy(model.state_dict())
    a, b = torch.randint(1, 64, (2, 8)), torch.randint(1, 64, (2, 9))
    domains = analyze_domain_representations(model, _domains(), tokens_per_sequence=3)
    for layer in domains["layers"]:
        assert 0 < layer["all"]["position0_mass"] < 1
        assert 0 <= layer["trained"]["selectivity"] <= 1
        assert len(layer["mean_abs_activity"]) == 24
    result = analyze_posttrain_mechanisms(model, copy.deepcopy(model), [a], [b],
                                         repeats=2, induction_length=5)
    json.dumps(result, allow_nan=False)
    assert result["dual_prompt_cka"]["task"] == pytest.approx([1, 1])
    assert result["dual_prompt_cka"]["base"] == pytest.approx([1, 1])
    assert result["induction_head_score"]["delta"] == [[0., 0.], [0., 0.]]
    for layer in result["mlp_neuron_cooption"]:
        assert layer["base"]["shift_energy"] == layer["task"]["shift_energy"] == 0
        assert layer["task"]["fractions"] == [0] * 4
    knockout = result["layer_component_knockout"]
    assert knockout["base_kl"] == 0
    assert len(knockout["knockouts"]) == 6
    for row in knockout["knockouts"]:
        assert row["task_loss_increase"] == row["base_kl_reduction"] == row["delta_l2"] == 0
        assert row["delta_effective_rank"] == row["subspace_overlap_top_k"] == 0
    assert [mod.training for mod in model.modules()] == modes
    assert getattr(model.config, "_attn_implementation", None) == implementation
    assert all(torch.equal(t, original[k]) for k, t in model.state_dict().items())


def test_planted_update_is_localized_and_weights_restored(model):
    model.eval()
    adapted = copy.deepcopy(model)
    block = _blocks(adapted)[1]
    down = block.mlp.down_proj if hasattr(block.mlp, "down_proj") else block.mlp.dense_4h_to_h
    w = down.weight
    task = torch.randint(1, 64, (3, 10))
    labels = task.clone()
    labels[:, :6] = -100
    base = torch.randint(1, 64, (3, 7))
    before = float(_loss(model, task, labels).detach())
    grad, = torch.autograd.grad(_loss(adapted, task, labels), w)
    with torch.no_grad():
        w.sub_(0.005 * grad / grad.norm())
        after = float(_loss(adapted, task, labels))
        log0 = model(base[:, :-1]).logits.double().log_softmax(-1)
        log1 = adapted(base[:, :-1]).logits.double().log_softmax(-1)
        expected_kl = float(F.kl_div(log1, log0, log_target=True, reduction="none").sum(-1).mean())
    assert before > after
    original = copy.deepcopy(adapted.state_dict())
    saved = []
    base_down = _blocks(model)[1].mlp
    base_down = base_down.down_proj if hasattr(base_down, "down_proj") else base_down.dense_4h_to_h
    with torch.no_grad(), base_down.register_forward_pre_hook(lambda mod, args: saved.append(args[0])):
        model(base)
    result = layer_component_knockout(model, adapted, base, [dict(input_ids=task, labels=labels)], top_k=3)
    assert result["task_loss"] == pytest.approx(after)
    assert result["base_kl"] == pytest.approx(expected_kl, abs=1e-12)
    rows = result["knockouts"]
    components = [r for r in rows if r["component"] != "block"]
    for key in ("task_loss_increase", "base_kl_reduction"):
        best = max(components, key=lambda r: r[key])
        assert (best["layer"], best["component"]) == (1, "mlp")
    delta = w.detach().double() - base_down.weight.detach().double()
    s = torch.linalg.svdvals(delta)
    v = torch.linalg.svd(saved[0].double().flatten(0, 1), full_matrices=False).Vh[:3]
    for r in rows:
        if r["layer"] == 1 and r["component"] in ("mlp", "block"):
            assert r["base_kl_reduction"] == pytest.approx(expected_kl, abs=1e-12)
            assert r["task_loss_increase"] == pytest.approx(before - after)
            assert r["delta_l2"] == pytest.approx(float(delta.norm()))
            assert r["delta_effective_rank"] == pytest.approx(float(s.square().sum() ** 2 / s.pow(4).sum()))
            assert r["subspace_overlap_top_k"] == pytest.approx(float((delta @ v.T).norm() ** 2 / delta.norm() ** 2))
        else:
            assert r["task_loss_increase"] == r["base_kl_reduction"] == r["delta_l2"] == 0
    assert all(torch.equal(t, original[k]) for k, t in adapted.state_dict().items())
    cka = dual_prompt_cka(model, adapted, base, task)
    assert cka["base"][0] == pytest.approx(1)
    assert cka["task"][1] < 1


def test_interrupted_reversion_is_bit_exact():
    base = _modern()
    adapted = copy.deepcopy(base)
    w = adapted.layers[0].attn.q_proj.weight
    with torch.no_grad():
        w[0, 0] += .1
    original = copy.deepcopy(adapted.state_dict())

    def fail_reverted(m, args):
        if torch.equal(w, base.layers[0].attn.q_proj.weight):
            raise RuntimeError("inside intervention")

    x = torch.randint(1, 64, (2, 9))
    with adapted.register_forward_pre_hook(fail_reverted), pytest.raises(RuntimeError, match="inside"):
        layer_component_knockout(base, adapted, x, x)
    assert all(torch.equal(t, original[k]) for k, t in adapted.state_dict().items())
    assert all(m.training for m in adapted.modules())
    assert all(not m._forward_pre_hooks for m in base.modules())


def test_dormant_cooption_and_signed_shift():
    base = _modern()
    with torch.no_grad():
        base.layers[0].mlp.up_proj.weight[3].zero_()
    adapted = copy.deepcopy(base)
    with torch.no_grad():
        adapted.layers[0].mlp.up_proj.weight[3].fill_(.1)
    x, y = torch.randint(1, 64, (2, 5)), torch.randint(1, 64, (3, 7))
    row = mlp_neuron_cooption(base, adapted, x, y)[0]
    assert row["counts"] == [6] * 4
    assert row["base_mean_abs"] == sorted(row["base_mean_abs"])
    assert row["task"]["fractions"] == [1, 0, 0, 0]
    with torch.no_grad():
        adapted.layers[0].mlp.up_proj.weight.copy_(-base.layers[0].mlp.up_proj.weight)
    row = mlp_neuron_cooption(base, adapted, x, y)[0]
    assert row["task"]["shift_energy"] > 0  # Absolute magnitudes alone would give zero.
    assert sum(row["task"]["fractions"]) == pytest.approx(1)


def test_induction_matches_sdpa_for_gqa_rope():
    base = _modern().eval()
    captured = []
    with base.embed_tokens.register_forward_pre_hook(lambda m, args: captured.append(args[0])):
        scores = induction_head_score(base, copy.deepcopy(base), repeats=3, length=5,
                                      special_ids=range(8), bos_id=2)
    ids = captured[0]
    assert (ids[:, 0] == 2).all() and (ids[:, 1:] >= 8).all()
    assert torch.equal(ids[:, 1:6], ids[:, 6:])
    assert all(len(row.unique()) == 5 for row in ids[:, 1:6])
    block = base.layers[0]
    attn = block.attn
    with torch.no_grad():
        h = block.attn_norm(base.embed_tokens(ids))
        table = _rope_table(base.config, torch.arange(11))
        q = _rotate(attn.q_norm(attn.q_proj(h).view(3, 11, 2, 8).transpose(1, 2)), table)
        k = _rotate(attn.k_norm(attn.k_proj(h)[:, None]), table).expand(-1, 2, -1, -1)
        weights = F.scaled_dot_product_attention(q, k, torch.eye(11).expand(3, 2, 11, 11),
                                                  is_causal=True, scale=attn.scale)
        ref = weights[:, :, 6:10, 2:6].diagonal(dim1=-2, dim2=-1).mean((0, 2))
    assert scores["base"][0] == pytest.approx(ref.tolist())


def test_reclamation_against_explicit_zero_columns(model):
    model.eval()
    updated = copy.deepcopy(model)
    with torch.no_grad():
        next(_blocks(updated)[0].mlp.parameters())[1, 2] += .3
    a, b = torch.randint(1, 64, (2, 8)), torch.randint(1, 64, (2, 6))
    result = analyze_circuit_reclamation([model, updated, model], a, b,
                                         neurons={0: [3]}, heads={0: [1]})
    assert result["update_cosine"] == [-1, None]
    for stage, net in (("after_task2", updated), ("final", model)):
        for r in result[stage]["interventions"]:
            ablated = copy.deepcopy(net)
            block = _blocks(ablated)[0]
            with torch.no_grad():
                if r["unit"] == "mlp":
                    down = block.mlp.down_proj if hasattr(block.mlp, "down_proj") else block.mlp.dense_4h_to_h
                    down.weight[:, 3].zero_()
                else:
                    out = (block.attn.o_proj if hasattr(block, "attn") else block.self_attn.o_proj
                           if hasattr(block, "self_attn") else block.attention.dense)
                    out.weight[:, 8:].zero_()
                for name, ids in (("task2", a), ("later", b)):
                    expected = float(_loss(ablated, ids, ids) - _loss(net, ids, ids))
                    assert r["loss_increase"][name] == pytest.approx(expected, abs=1e-10)


def test_reclamation_state_dicts_use_net_later_displacement():
    base = _modern()
    second, third, final = [copy.deepcopy(base) for _ in range(3)]
    with torch.no_grad():
        second.layers[1].mlp.down_proj.weight[0, 0] += 1
        third.layers[1].mlp.down_proj.weight[0, 0] -= 1
        final.layers[1].mlp.down_proj.weight[0, 0] += 3
    ids = torch.randint(1, 64, (2, 8))
    result = analyze_circuit_reclamation(
        [m.state_dict() for m in (base, second, third, final)], ids, ids,
        model_factory=_modern, neurons={}, heads={1: [1]})
    assert result["update_cosine"] == [None, 1.0]
    assert len(result["final"]["interventions"]) == 1


def _runner():
    path = Path(__file__).resolve().parents[1] / "scripts/run_mech_interp.py"
    spec = importlib.util.spec_from_file_location("run_mech_interp", path)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    return runner


def test_cli_transformers_loading_offline():
    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM, LlamaConfig
    model = AutoModelForCausalLM.from_config(LlamaConfig(
        vocab_size=64, hidden_size=16, intermediate_size=24, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, tie_word_embeddings=False))
    runner = _runner()
    with TemporaryDirectory(dir=Path.cwd()) as directory:
        root = Path(directory)
        model.save_pretrained(root)
        raw = root / "raw.safetensors"
        save_file(model.state_dict(), raw)
        for path, cfg in ((root, None), (raw, root / "config.json")):
            loaded = runner._load(path, "cpu", "scale_50m", cfg)
            assert all(torch.equal(t, model.state_dict()[k]) for k, t in loaded.state_dict().items())


def test_paired_ci_uses_seeds_not_layers():
    runner = _runner()
    runs = [
        dict(optimizer=opt, seed=s, layers=[dict(score=100 * s + i + (opt == "viveka") * s)
                                            for i in range(3)])
        for opt in ("muon", "viveka") for s in range(5)]
    summary = runner._summary(runs[::-1])
    delta = summary["layer_mean"]["score"]["viveka_minus_muon"]
    assert delta["mean"] == 2
    assert delta["n"] == 5
    assert delta["ci_high"] == pytest.approx(2 + 2.7764451052 / math.sqrt(2))
    assert delta["ci_low"] == pytest.approx(2 - 2.7764451052 / math.sqrt(2))
    with pytest.raises(ValueError, match="matched"):
        runner._summary(runs[:-1])


def test_cli_end_to_end_on_synthetic_checkpoints(monkeypatch):
    runner = _runner()
    with TemporaryDirectory(dir=Path.cwd()) as directory:
        root = Path(directory)
        make_synthetic_domain_shards(root, seq_len=8)
        monkeypatch.setitem(runner.LADDER_PRESETS, "scale_50m", _modern().config)
        out = root / "synthetic.json"
        args = ["run_mech_interp.py", "--device", "cpu", "--output", str(out), "--threads", "1"]
        monkeypatch.setattr(sys, "argv", args + ["--mode", "pretrain-50m", "--data-dir", directory,
                            "--checkpoint-dir", directory, "--sequences-per-domain", "5", "--seq-len", "8"])
        with pytest.raises(SystemExit):
            runner.main()
        assert not out.exists()
        for seed in range(5):
            model = _modern()
            for opt in ("muon", "viveka"):
                torch.save(model.state_dict(), root / f"scale_50m_p1_{opt}_s{seed}_ckpt.pt")
        runner.main()
        result = json.loads(out.read_text())
        assert len(result["runs"]) == 10
        assert result["summary"]["layer_mean"]["trained.token_pr"]["viveka_minus_muon"]["mean"] == 0
        ids = root / "ids.pt"
        torch.save(torch.randint(1, 64, (2, 7)), ids)
        path = str(root / "scale_50m_p1_muon_s0_ckpt.pt")
        monkeypatch.setattr(sys, "argv", args + ["--mode", "posttrain-pair", "--base-ckpt", path,
                            "--adapted-ckpt", path, "--base-batches", str(ids), "--task-batches", str(ids)])
        runner.main()
        assert json.loads(out.read_text())["layer_component_knockout"]["base_kl"] == 0
