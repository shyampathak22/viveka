import copy
import math

import pytest
import torch

from scripts import run_continual_suite as runner
from viveka.baselines import AdamW, CoNaturalGradient, OnlineFisherAnchor, SubspaceTuning, _advance, _first, _scale
from viveka.model_mup import ModernTransformer, MuPConfig
from viveka.sweeps import build_optimizer
from viveka.trainer import _task_factors, run_continual_sequence


PROBE = dict(probe_rows=2, probe_len=4, probe_ctx_len=2, probe_batch_size=2)
IDS = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])


@pytest.fixture(autouse=True)
def reproducible():
    threads = torch.get_num_threads()
    with torch.random.fork_rng(devices=[]):
        torch.set_num_threads(1)
        torch.manual_seed(41)
        yield
    torch.set_num_threads(threads)


def tiny(vocab=16):
    return ModernTransformer(MuPConfig(vocab_size=vocab, d_model=12, base_d_model=12, d_head=4,
                                      base_d_head=4, n_layers=1, d_ff=16, readout_zero_init=False))


def test_adamw_zero_floor_is_native():
    model = tiny()
    reference = copy.deepcopy(model)
    opt = AdamW(model, lr=.01, v_floor=0., weight_decay=.2)
    native = torch.optim.AdamW([
        dict(params=[p for p in reference.parameters() if p.ndim == 2]),
        dict(params=[p for p in reference.parameters() if p.ndim == 1], weight_decay=0.),
    ], lr=.01, betas=(.9, .95), weight_decay=.2)
    for _ in range(4):
        for p, q in zip(model.parameters(), reference.parameters(), strict=True):
            p.grad = q.grad = torch.randn_like(p)
        opt.step()
        native.step()
        for p, q in zip(model.parameters(), reference.parameters(), strict=True):
            torch.testing.assert_close(p, q, rtol=0, atol=0)
    with pytest.raises(ValueError, match="v_floor"):
        AdamW(model, v_floor=-.01)


def test_adamw_floor_exact_scale_and_resume():
    model = tiny()
    opt = build_optimizer("adamw", model, lr=.03, weight_decay=.1, v_floor=.1)
    name, p = next(iter(opt.matrices.items()))
    expected = p.detach().clone()
    st = {}
    for i in range(3):
        grad = p.grad = torch.randn_like(p)
        grad[0].mul_(1e-5)
        _advance(st, grad)
        direction = _scale(st, _first(st, grad, .9), grad, .95, 1e-8, floor=.1)
        expected.mul_(1 - .03 * .1).add_(direction, alpha=-.03)
        opt.step()
        assert torch.equal(p, expected)
        assert torch.equal(opt.precond_factors()[name]["diag_v"], st["exp_avg_sq"])
        if i == 0:
            saved = opt.state_dict()
            opt = AdamW(model)
            opt.load_state_dict(saved)


@pytest.mark.parametrize("shape", [(12, 12), (16, 12), (12, 16), (28, 12), (12, 28)])
@pytest.mark.parametrize("rank_frac", [.5, .9, .99])
def test_subspace_dense_projector_and_full_adam_moments(shape, rank_frac):
    model = tiny()
    model.extra = torch.nn.Linear(shape[1], shape[0], bias=False)
    opt = SubspaceTuning(model, lr=.02, weight_decay=.3, rank_frac=rank_frac)
    p = model.extra.weight
    before = p.detach().clone()
    k = math.floor(rank_frac * min(shape))
    u, _, vh = torch.linalg.svd(before)
    u, v = u[:, :k], vh[:k].T
    left = torch.eye(shape[0]) - u @ u.T
    right = torch.eye(shape[1]) - v @ v.T
    opt.refresh_subspace()
    st = opt.state[p]
    for key, size in zip(("left", "right"), shape):
        kind, basis = st[key]
        assert kind == ("bot" if size - k < k else "top")
        assert basis.shape == (size, min(k, size - k))
        assert basis.is_contiguous()
        assert basis.untyped_storage().nbytes() == basis.numel() * basis.element_size()
    delta = torch.randn_like(p)
    torch.testing.assert_close(opt._project(delta, st), left @ delta @ right, atol=1e-5, rtol=0)

    grad = p.grad = torch.randn_like(p)
    proposal = before * (1 - .02 * .3) - .02 * grad / (grad.abs() + 1e-8)
    opt.step()
    applied = p.detach() - before
    torch.testing.assert_close(applied, left @ (proposal - before) @ right, atol=1e-6, rtol=0)
    assert (u.T @ applied).norm() < 1e-5
    assert (applied @ v).norm() < 1e-5
    torch.testing.assert_close(st["exp_avg"], grad * .1)
    torch.testing.assert_close(st["exp_avg_sq"], grad.square() * .05)
    assert _task_factors(opt) == {}


@pytest.mark.parametrize("kwargs", [dict(rank_frac=-.1), dict(rank_frac=1.),
                                    dict(refresh_every=0), dict(refresh_every=1.5)])
def test_subspace_invalid_settings(kwargs):
    with pytest.raises(ValueError):
        SubspaceTuning(tiny(), **kwargs)


def test_subspace_svd_fallback_and_bfloat16_state(monkeypatch):
    svd = torch.linalg.svd

    def fail_fp32(w, **kwargs):
        if w.dtype == torch.float32:
            raise RuntimeError("SVD failed to converge")
        assert w.device.type == "cpu" and w.dtype == torch.float64
        return svd(w, **kwargs)

    monkeypatch.setattr(torch.linalg, "svd", fail_fp32)
    model = tiny().bfloat16()
    opt = SubspaceTuning(model, rank_frac=.5, park_basis_on_cpu=True)
    p = next(iter(opt.matrices.values()))
    p.grad = torch.randn_like(p)
    opt.step()
    resumed = SubspaceTuning(model)
    resumed.load_state_dict(opt.state_dict())
    for key in ("exp_avg", "exp_avg_sq"):
        assert resumed.state[p][key].dtype == torch.float32
        assert torch.equal(resumed.state[p][key], opt.state[p][key])
    for key in ("left", "right"):
        assert resumed.state[p][key][1].dtype == torch.float32
        assert torch.equal(resumed.state[p][key][1], opt.state[p][key][1])


def test_subspace_refresh_and_parked_resume():
    model = tiny()
    ref = copy.deepcopy(model)
    opt = build_optimizer("sst", model, lr=.01, aux_lr_ratio=.5, refresh_every=2, park_basis_on_cpu=True)
    adam = AdamW(ref, lr=.01, aux_lr=.005)
    for step, count in enumerate([1, 2, 2, 3], 1):
        for p, q in zip(model.parameters(), ref.parameters(), strict=True):
            p.grad = q.grad = torch.randn_like(p)
        opt.step()
        adam.step()
        assert opt.n_refreshes == count
        for p, q in zip(model.parameters(), ref.parameters(), strict=True):
            if p not in opt.hidden:
                torch.testing.assert_close(p, q, atol=1e-6, rtol=0)
        if step == 3:
            saved = opt.state_dict()
            opt = SubspaceTuning(model)
            opt.load_state_dict(saved)
            assert opt.n_refreshes == 2 and opt._step_count == 3
            for p in opt.hidden:
                for side in ("left", "right"):
                    assert opt.state[p][side][1].device.type == "cpu"


@pytest.mark.parametrize("adam,rescale", [(False, True), (False, False), (True, True)])
def test_conatural_refresh_and_live_batches(adam, rescale):
    model = tiny()
    opt = build_optimizer("conatural", model, lr=.01, use_adam_norm=adam, rescale_inf=rescale,
                          refresh_geo_tol=1e-12, fisher_mode="accumulated", transport_v=True, **PROBE)
    assert opt.param_groups[0]["transport_v"] is False
    for i in (1, 2):
        opt.zero_grad()
        model(IDS).logits.square().mean().backward()
        opt.step()
        assert opt.n_refreshes == i and opt.geo_drift > 0 and opt.needs_refresh()
    p = next(iter(opt.matrices.values()))
    if adam:
        variance = opt.state[p]["exp_avg_sq"].clone()
    opt.refresh_from_batches([IDS], beta=.7)
    assert opt.n_refreshes == 3 and opt.geo_drift == 0
    if adam:
        assert torch.equal(variance, opt.state[p]["exp_avg_sq"])
    assert _task_factors(opt) == {}


@pytest.mark.parametrize("adam,rescale,b1", [(False, True, .9), (False, False, .9),
                                             (False, True, 0.), (True, True, .9)])
def test_conatural_direction_and_actual_path_length(adam, rescale, b1):
    model = tiny()
    opt = CoNaturalGradient(model, lr=.125, beta1=b1, mu=2., rescale_inf=rescale, use_adam_norm=adam,
                            fisher_mode="fixed", v_floor=10., **PROBE)
    opt.refresh_curvature()
    p = next(iter(opt.matrices.values()))
    st = opt.state[p]
    u, v = st["Ur"], st["Vs"]
    lam = torch.outer(st["r"], st["s"])
    m, variance = torch.zeros_like(p), torch.zeros_like(p)
    for i in (1, 2):
        before, drift = p.detach().clone(), opt.geo_drift
        grad = p.grad = torch.randn_like(p)
        m = b1 * m + (1 - b1) * grad
        variance = .95 * variance + .05 * grad.square()
        m_hat = m / (1 - b1**i)
        base = m_hat / ((variance / (1 - .95**i)).sqrt() + 1e-8) if adam else m_hat
        expected = u @ ((u.T @ base @ v) / (1 + 2 * lam / opt.lambda_scale)) @ v.T
        if rescale and not adam:
            expected.mul_(m_hat.abs().max() / expected.abs().max())
        opt.step()
        delta = p.detach() - before
        torch.testing.assert_close(-delta / .125, expected, rtol=0, atol=1e-5)
        if rescale and not adam:
            assert abs(delta.abs().max() / .125 - m_hat.abs().max()) < 1e-5
        if adam:
            torch.testing.assert_close(st["exp_avg_sq"], variance)
        length = (lam * (u.T @ delta @ v).square()).sum().sqrt()
        assert opt.geo_drift - drift == pytest.approx(length.item(), rel=1e-5)


def test_conatural_vocab_uses_one_global_rescale():
    model = tiny(vocab=4100)
    opt = CoNaturalGradient(model, lr=.1, beta1=0., **PROBE)
    opt.refresh_curvature()
    p = model.lm_head.weight
    before = p.detach().clone()
    p.grad = torch.ones_like(p)
    p.grad[-1].mul_(2.)
    diag = opt.state[p]["lambda_diag"]
    diag[:4096].fill_(opt.lambda_scale)
    diag[4096:].zero_()
    opt.step()
    torch.testing.assert_close((before - p) / .1, p.grad / (1 + 10 * diag / opt.lambda_scale))


@pytest.mark.parametrize("beta", [0., 1e4])
def test_anchor_refresh_keeps_reference_until_live_boundary(beta):
    model = tiny()
    opt = OnlineFisherAnchor(model, lr=.01, beta=beta, intra_task_refresh=True, park_basis_on_cpu=True,
                             refresh_geo_tol=1e-12, **PROBE)
    opt.maybe_refresh()
    assert opt.param_groups[0]["fisher_mode"] == "accumulated"
    saved = opt.state_dict()
    opt = OnlineFisherAnchor(model)
    opt.load_state_dict(saved)
    assert opt.intra_task_refresh
    refs = {p: opt.state[p]["theta_ref"].clone() for p in model.parameters()}
    p = next(iter(opt.matrices.values()))
    initial = opt.state[p]["A"].clone()
    model(IDS).logits.square().mean().backward()
    opt.step()
    assert opt.geo_drift > 0 and opt.maybe_refresh()
    assert opt.n_refreshes == 2 and opt.geo_drift == 0
    assert all(torch.equal(ref, opt.state[q]["theta_ref"]) for q, ref in refs.items())
    assert not torch.equal(initial, opt.state[p]["A"])
    old = {key: opt.state[p][key].clone() for key in ("A", "G")}
    live = OnlineFisherAnchor(model, **PROBE)
    live.update_anchor(batches=[IDS], generator=torch.Generator().manual_seed(9))
    opt.update_anchor(batches=[IDS], beta=.7, generator=torch.Generator().manual_seed(9))
    assert opt.n_refreshes == 3
    assert all(torch.equal(q, opt.state[q]["theta_ref"]) for q in refs)
    assert any(not torch.equal(q, refs[q]) for q in refs)
    for key, prev in old.items():
        torch.testing.assert_close(opt.state[p][key], .7 * prev + .3 * live.state[p][key])
        assert not torch.equal(opt.state[p][key], prev)


class Alphabet:
    eos_token_id = pad_token_id = 0
    all_special_ids = [0]

    def encode(self, text, **kwargs):
        return [ord(c) - 96 for c in text]

    def decode(self, ids, **kwargs):
        return "".join(chr(i + 96) for i in ids if i)


@pytest.mark.parametrize("method,refreshes", [
    ("sst", 2), ("sst_r10", 1), ("conatural_stream_accumulated", 3),
    ("conatural_adam_stream_accumulated", 3), ("anchor_stream_matched", 3), ("anchor_stream", 2),
])
def test_suite_method_live_boundaries(method, refreshes):
    args = runner.parse_args(["--arch", "smollm2-360m", "--lr-config", "unused.json", "--suite", "hybrid",
                              "--methods", method, "--sst-rank-frac", ".5", "--sst-refresh-every", "2",
                              "--refresh-geo-tol", "100", "--tau-mem", ".02", "--viveka-mu", "3"])
    rates = dict(adamw=.01, viveka=.02, anchor=.03)
    name, lr, kwargs, boundary = runner._method_settings(method, args, rates, False)
    if name == "sst":
        assert lr == .01 and boundary == "none" and kwargs["rank_frac"] == .5
        assert kwargs["refresh_every"] == (10 if method == "sst_r10" else 2)
    else:
        assert boundary == "live_stream"
        if name == "conatural":
            assert kwargs["use_adam_norm"] == ("adam" in method)
            assert lr == .02 and kwargs["mu"] == 3 and kwargs["tau_mem"] == .02
        if method == "anchor_stream":
            assert kwargs == dict(beta=1e5, probe_amp="bf16", probe_rows=16, probe_len=128,
                                  probe_ctx_len=16, probe_batch_size=4, park_basis_on_cpu=True)
        else:
            assert kwargs["fisher_mode"] == "accumulated" and kwargs["refresh_geo_tol"] == 100
        kwargs.update(PROBE, probe_amp=None, park_basis_on_cpu=False)
    tasks = []
    for char in "ab":
        examples = [dict(prompt="de", answer=char)]
        tasks.append(dict(name=char, train=examples, eval=examples, max_new_tokens=1,
                          score_fn=lambda pred, answer, meta: pred == answer))
    result = run_continual_sequence(tiny, Alphabet(), tasks, opt_name=name, opt_kwargs=kwargs, lr=lr,
                                    steps_per_task=1, batch_size=1, grad_accum=1, device="cpu", bf16=False,
                                    boundary_refresh=boundary, collect_theory_probes=True)
    assert result["total_refreshes"] == refreshes
