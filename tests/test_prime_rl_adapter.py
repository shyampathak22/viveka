from copy import deepcopy
from dataclasses import replace

import pytest
import torch
from torch import nn
from transformers import AutoModelForCausalLM, LlamaConfig, Qwen3Config

from viveka.prime_rl_adapter import (
    CleanRLOptimConfig, HFViewPolicyAdapter, evaluate_exact_base_kl, normalize_policy_param_name,
)
from viveka.sweeps import build_optimizer, make_cosine_scheduler
from viveka.viveka import Viveka


METHODS = ("adamw", "muon", "soap", "anchor", "viveka")
PROBE = dict(probe_rows=1, probe_len=4, probe_ctx_len=2, probe_batch_size=1)
LR = dict(lr=.003, aux_lr_ratio=.4, weight_decay=.01)


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(81)
        yield
    torch.set_num_threads(threads)


def tiny(cls=Qwen3Config, tied=True):
    config = cls(vocab_size=17, hidden_size=8, intermediate_size=12, num_hidden_layers=1,
                 num_attention_heads=2, num_key_value_heads=1, head_dim=4, max_position_embeddings=32,
                 tie_word_embeddings=tied)
    return AutoModelForCausalLM.from_config(config, attn_implementation="eager")


def gradients(policy, seed):
    gen = torch.Generator().manual_seed(seed)
    return {n: torch.randn(p.shape, generator=gen) for n, p in policy.named_parameters()}


def set_grads(model, grads):
    for n, p in model.named_parameters():
        p.grad = grads[n].clone()


def assert_equal(a, b):
    for (name, p), (other, q) in zip(a.named_parameters(), b.named_parameters(), strict=True):
        assert name == other and torch.equal(p, q), name


@pytest.mark.parametrize("cls,tied", [(LlamaConfig, False), (Qwen3Config, True)])
@pytest.mark.parametrize("method", METHODS)
def test_five_updates_match_direct_optimizer(cls, tied, method):
    policy = tiny(cls, tied)
    original = {name: p.detach().clone() for name, p in policy.named_parameters()}
    reference = deepcopy(policy)
    config = CleanRLOptimConfig(method, **LR, **PROBE, seed=42, anchor_beta=3., mu=2., v_floor=.2,
                                refresh_geo_tol=10., park_basis_on_cpu=False)
    adapter = HFViewPolicyAdapter(policy, config)
    assert not adapter.inner.state
    assert adapter.group_counts == {
        "hidden_2d": {"tensors": 7, "numel": 480},
        "vocab": {"tensors": 1 if tied else 2, "numel": 136 if tied else 272},
        "1d_norm_bias": {"tensors": 5 if cls is Qwen3Config else 3, "numel": 32 if cls is Qwen3Config else 24},
    }
    extra = {}
    if method == "soap":
        extra = dict(v_floor=.2)
    if method in ("anchor", "viveka"):
        extra = dict(**PROBE, mu=2., v_floor=.2, refresh_geo_tol=10.)
        if method == "anchor":
            extra["beta"] = 3.
    direct = build_optimizer(method, reference, **LR, mup=False, **extra)
    gen = torch.Generator().manual_seed(42)
    probe_rng = torch.Generator().manual_seed(42)
    for i, grads in enumerate([gradients(policy, i) for i in range(5)]):
        set_grads(policy, grads)
        set_grads(reference, grads)
        if i == 2 and method == "viveka":
            for opt in (direct, adapter.inner):
                opt.param_groups[0]["geo_drift"] = 10.
            adapter.bind_masters_and_grads(policy)
            assert adapter.pre_step_refresh(probe_rng)
            assert adapter.inner.n_refreshes == 2
            leaves = dict(adapter.hf_view.named_parameters())
            for name, p in policy.named_parameters():
                assert p.grad.data_ptr() == leaves[name].grad.data_ptr()
                assert torch.equal(p.grad, grads[name])
        if isinstance(direct, Viveka):
            direct.maybe_refresh(generator=gen)
        direct.step()
        adapter.step_with_policy(policy, probe_rng)
        assert_equal(policy, reference)
        assert torch.equal(gen.get_state(), probe_rng.get_state())
        assert all(p.grad is None for model in (policy, adapter.hf_view) for p in model.parameters())
    for name, p in policy.named_parameters():
        assert not torch.equal(p, original[name]), name


@pytest.mark.parametrize("cls,tied", [(LlamaConfig, True), (Qwen3Config, False)])
def test_wrappers_and_replaced_local_storage(cls, tied):
    raw = "module._orig_mod.model._checkpoint_wrapped_module.x.weight"
    assert normalize_policy_param_name(raw) == "module.model.x.weight"
    assert normalize_policy_param_name("_orig_mod2.model.weight") == "_orig_mod2.model.weight"
    model = tiny(cls, tied)
    policy = nn.Module()
    policy._fsdp_wrapped_module = nn.Module()
    policy._fsdp_wrapped_module._orig_mod = model
    param = model.get_input_embeddings().weight
    master = param.detach().clone()
    param.to_local = lambda: master
    adapter = HFViewPolicyAdapter(policy, CleanRLOptimConfig("adamw", **LR), hf_config=model.config)
    view = adapter.hf_view
    leaf = view.get_input_embeddings().weight
    assert (view.get_output_embeddings().weight is leaf) == tied
    assert leaf is not param and leaf.data_ptr() == master.data_ptr()
    assert leaf.grad is None
    assert torch.equal(view.model.rotary_emb.inv_freq, model.model.rotary_emb.inv_freq)
    before = master
    master = torch.ones(param.numel() + 2)[2:].view_as(param)
    param.grad = torch.zeros_like(master)
    grad = torch.ones_like(master, requires_grad=True)
    param.grad.to_local = lambda: grad
    adapter.bind_masters_and_grads(policy)
    assert leaf is view.get_input_embeddings().weight
    assert leaf.data_ptr() == master.data_ptr() and leaf.storage_offset() == 2
    assert leaf.grad.data_ptr() == grad.data_ptr() and not leaf.grad.requires_grad
    adapter.step_with_policy(policy)
    assert (master < 1.).all() and torch.equal(param, before)
    assert param.grad is leaf.grad is None
    param.grad = torch.zeros_like(master)
    param.grad.to_local = lambda: grad.detach().clone()
    with pytest.raises(RuntimeError, match="task gradient"):
        adapter.bind_masters_and_grads(policy)
    param.grad = None
    param.to_local = lambda: master[:2]
    with pytest.raises(ValueError, match="partial shard"):
        adapter.bind_masters_and_grads(policy)
    param.to_local = lambda: master.clone()
    with pytest.raises(RuntimeError, match="live master"):
        adapter.bind_masters_and_grads(policy)


@pytest.mark.parametrize("error", ["frozen", "duplicate", "name mismatch", "ties", "FP32", "shape", "stride"])
def test_reject_invalid_mapping(error):
    policy = tiny()
    if error == "frozen":
        policy.model.norm.weight.requires_grad_(False)
    elif error == "duplicate":
        policy.model._orig_mod = nn.Module()
        policy.model._orig_mod.norm = policy.model.norm
    elif error == "name mismatch":
        del policy.model.norm.weight
    elif error == "ties":
        policy.lm_head.weight = nn.Parameter(policy.lm_head.weight.clone())
    elif error == "FP32":
        policy.bfloat16()
    elif error == "shape":
        policy.model.norm.weight = nn.Parameter(torch.ones(7))
    elif error == "stride":
        q = policy.model.layers[0].self_attn.q_proj
        q.weight = nn.Parameter(q.weight.T)
    with pytest.raises(ValueError, match=error):
        HFViewPolicyAdapter(policy, CleanRLOptimConfig("adamw"))


@pytest.mark.parametrize("method", METHODS)
def test_sidecar_next_update_and_parking(tmp_path, method):
    config = CleanRLOptimConfig(method, **LR, **PROBE, seed=13, park_basis_on_cpu=True, refresh_geo_tol=1e-10)
    policy = tiny()
    adapter = HFViewPolicyAdapter(policy, config)
    adapter.scheduler = make_cosine_scheduler(adapter.inner, 5)
    set_grads(policy, gradients(policy, 18))
    adapter.step_with_policy(policy)
    adapter.scheduler.step()
    adapter.start_task(policy, 1)
    path = tmp_path / "clean_optim.pt"
    meta = {"run": "test", "step": 1}
    adapter.save_sidecar(path, meta=meta)
    saved = torch.load(path, weights_only=True)
    assert all(t.device.type == "cpu" for st in saved["optimizer"]["state"].values()
               for t in st.values() if torch.is_tensor(t))
    restored_policy = deepcopy(policy)
    resumed = HFViewPolicyAdapter(restored_policy, config)
    resumed.scheduler = make_cosine_scheduler(resumed.inner, 5)
    resumed.load_sidecar(path, expected_meta=meta)
    resumed.start_task(restored_policy, 1)
    assert resumed.scheduler.state_dict() == adapter.scheduler.state_dict()
    assert resumed.inner.state_dict()["param_groups"] == adapter.inner.state_dict()["param_groups"]
    assert torch.equal(resumed.probe_rng.get_state(), adapter.probe_rng.get_state())
    if method in ("soap", "viveka", "anchor"):
        # A non-CPU destination exposes accidental device transfers even on CPU-only CI.
        with torch.device("meta"):
            dest = config.build(tiny())
        dest.load_state_dict(saved["optimizer"])
        matrix = dest.state[next(iter(dest.matrices.values()))]
        parked = {"L", "R", "Q_L", "Q_R", "eig_L", "eig_R"} if method == "soap" else {"Ur", "Vs", "r", "s"}
        if method == "anchor":
            parked.add("theta_ref")
            assert resumed.inner.n_refreshes == 2
        assert all(matrix[k].device.type == "cpu" for k in parked)
        assert matrix["exp_avg"].device.type == "meta"
    grads = gradients(policy, 19)
    for opt, model in [(adapter, policy), (resumed, restored_policy)]:
        set_grads(model, grads)
        opt.step_with_policy(model)
        opt.scheduler.step()
    assert_equal(policy, restored_policy)
    assert resumed.scheduler.get_last_lr() == adapter.scheduler.get_last_lr()
    assert torch.equal(resumed.probe_rng.get_state(), adapter.probe_rng.get_state())


def test_atomic_lazy_checkpoint_and_strict_manifest(tmp_path, monkeypatch):
    policy = tiny()
    config = CleanRLOptimConfig("viveka", **PROBE)
    adapter = HFViewPolicyAdapter(policy, config)
    path = tmp_path / "clean_optim.pt"
    meta = {"run": "run-a", "step": 0}
    adapter.save_sidecar(path, meta=meta)

    def interrupt(payload, file):
        file.write(b"broken")
        raise OSError("interrupted")

    monkeypatch.setattr(torch, "save", interrupt)
    with pytest.raises(OSError, match="interrupted"):
        adapter.save_sidecar(path, meta=meta)
    adapter.load_sidecar(path, expected_meta=meta)
    assert not adapter.inner.state and not adapter.inner.n_refreshes
    with pytest.raises(ValueError, match="metadata"):
        adapter.load_sidecar(path, expected_meta=dict(meta, step=1))
    for cfg in (replace(config, method="adamw"), replace(config, mu=1.)):
        with pytest.raises(ValueError, match="manifest"):
            HFViewPolicyAdapter(policy, cfg).load_sidecar(path, expected_meta=meta)
    hf_config = deepcopy(policy.config)
    hf_config.rms_norm_eps *= 2
    with pytest.raises(ValueError, match="manifest"):
        HFViewPolicyAdapter(policy, config, hf_config=hf_config).load_sidecar(path, expected_meta=meta)
    adapter.inner.param_groups[0]["params"].reverse()
    with pytest.raises(ValueError, match="manifest"):
        adapter.load_sidecar(path, expected_meta=meta)
    adapter.inner.param_groups[0]["params"].reverse()
    with torch.no_grad():
        policy.model.norm.weight.add_(1)
    with pytest.raises(ValueError, match="manifest"):
        adapter.load_sidecar(path, expected_meta=meta)
    path.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        adapter.load_sidecar(path, expected_meta=meta)


def test_exact_kl_against_immutable_base():
    policy = tiny()
    base = deepcopy(policy)
    adapter = HFViewPolicyAdapter(policy, CleanRLOptimConfig("adamw", **LR))
    ids = torch.tensor([[1, 2, 3, 4, 5]])
    batches = [dict(input_ids=ids, labels=[[1, 2, -100, 4, 5]], attention_mask=[[1, 1, 1, 1, 0]])]
    assert evaluate_exact_base_kl(adapter.hf_view, base, batches) == 0.
    policy(ids, labels=ids).loss.backward()
    adapter.step_with_policy(policy)
    kl = evaluate_exact_base_kl(adapter.hf_view, base, batches)
    with torch.no_grad():
        ref, cur = [m(ids[:, :-1]).logits[0, [0, 2]].double().log_softmax(-1) for m in (base, policy)]
        expected = (ref.exp() * (ref - cur)).sum().item() / 2
    assert kl > 0 and kl == pytest.approx(expected, abs=2e-7)
