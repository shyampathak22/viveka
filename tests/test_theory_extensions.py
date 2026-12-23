import copy
import importlib.util
import json
import math
from pathlib import Path

import pytest
import torch
from torch import nn

from viveka.model_mup import ModernTransformer, MuPConfig
from viveka.sweeps import build_optimizer
from viveka.theory_probes import (
    collect_data_kfac_factors, measure_cross_domain_interference, measure_kfac_step_diagnostics,
    measure_kl_label_bridge, measure_step_orthogonal_decomposition, measure_tail_kl_bins,
)
from viveka.trainer import _Updates, _base_factors
from viveka.viveka import target_linears


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(autouse=True)
def seeded():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        yield


@pytest.mark.parametrize("singular", [False, True])
def test_singular_fisher_leakage_split(singular):
    r, s = torch.tensor([1., 2., 5.], dtype=torch.double), torch.tensor([3., 4.], dtype=torch.double)
    if singular:
        r[0] = s[1] = 0.
    q, w = (torch.linalg.qr(torch.randn(n, n, dtype=torch.double)).Q for n in (3, 2))
    x = torch.rand(3, 2, dtype=torch.double) + .1
    factors = {"a": (torch.eye(3), r, torch.eye(2), s)}
    task = {"a": dict(Q_L=q, Q_R=w, x=x)}
    g = {"a": torch.ones_like(x)}
    result = measure_kfac_step_diagnostics(g, g, factors, task)["layers"]["a"]["basis_leakage"]

    frame = torch.kron(q, w)
    p = (frame * x.flatten()) @ frame.T
    lam = torch.outer(r, s).flatten()
    by_origin = lam @ p.square()
    denom = lam @ p.diag().square()
    assert result["singular"] is singular
    assert result["weighted_mean"] == pytest.approx(float(by_origin.sum() / denom), abs=1e-12)
    assert result["supported_weighted_mean"] == pytest.approx(float(by_origin[lam > 0].sum() / denom), abs=1e-12)
    if singular:
        assert result["null_origin_energy_frac"] > 0
        expected = float(by_origin[lam == 0].sum() / by_origin.sum())
        assert result["null_origin_energy_frac"] == pytest.approx(expected, abs=1e-12)
    else:
        assert result["null_origin_energy_frac"] == 0.
        assert result["weighted_mean"] == result["supported_weighted_mean"]


def test_arbitrary_step_decomposition_against_dense_blocks():
    grads, steps, factors, blocks = {}, {}, {}, []
    for name, m, n in (("a", 3, 4), ("b", 5, 2)):
        u, v = (torch.linalg.qr(torch.randn(k, k, dtype=torch.double)).Q for k in (m, n))
        r, s = torch.rand(m, dtype=torch.double), torch.rand(n, dtype=torch.double)
        grads[name] = torch.randn(m, n, dtype=torch.double)
        steps[name] = torch.randn_like(grads[name])
        factors[name] = dict(Q_L=u, eig_L=r, Q_R=v, eig_R=s)
        blocks.append(torch.kron((u * r) @ u.T, (v * s) @ v.T))
    result = measure_step_orthogonal_decomposition(grads, steps, factors)
    g, d = (torch.cat([t.flatten() for t in data.values()]) for data in (grads, steps))
    fisher = torch.block_diag(*blocks)
    residual = d * (g @ g) / (g @ d) - g
    eg = g @ fisher @ g
    ratio = float((d @ fisher @ d) / (g @ d)**2 * (g @ g)**2 / eg)
    assert abs(result["R_ratio"] - ratio) < 1e-8
    assert abs(ratio - result["sec2_angle"] * result["rayleigh_ratio"]) < 1e-8
    assert abs(ratio - (1 + result["cross_term"] + result["perp_term"])) < 1e-8
    assert result["sec2_angle"] == pytest.approx(float((g @ g) * (d @ d) / (g @ d)**2), abs=1e-8)
    assert result["cross_term"] == pytest.approx(float(2 * g @ fisher @ residual / eg), abs=1e-8)
    assert result["perp_term"] == pytest.approx(float(residual @ fisher @ residual / eg), abs=1e-8)


def test_orthogonal_component_cancels_stiff_mode():
    factors = {"a": (torch.eye(2), torch.tensor([9., 1.]), torch.eye(1), torch.ones(1))}
    g = {"a": torch.ones(2, 1)}
    d = {"a": torch.tensor([[-1.], [-9.]])}
    result = measure_step_orthogonal_decomposition(g, d, factors)
    assert result == measure_step_orthogonal_decomposition({"a": -g["a"]}, d, factors)
    assert result["cross_term"] < 0 < result["perp_term"]
    assert result["R_ratio"] == pytest.approx(.36, abs=1e-12)
    with pytest.raises(ValueError, match="progress"):
        measure_step_orthogonal_decomposition(g, {"a": torch.tensor([[1.], [-1.]])}, factors)


def test_kl_label_bridge_and_flip_bound():
    base = torch.randn(8, 21, 13, dtype=torch.double)
    new = base + torch.rand(8, 21, 1) * torch.randn_like(base)
    labels = torch.randint(13, base.shape[:-1])
    labels[0, :5] = -100
    result = measure_kl_label_bridge(base, new, labels)

    def nll(z):
        return nn.functional.cross_entropy(z.flatten(0, 1), labels.flatten())

    assert result["delta_nll"] == pytest.approx(float(nll(new) - nll(base)), abs=1e-12)
    assert abs(result["delta_nll"] - (result["forward_kl"] + result["signed_label_residual"])) < 1e-8

    p, q = (z[labels != -100].softmax(-1) for z in (base, new))
    kl = (p * (p / q).log()).sum(-1)
    a, b = p.sort(descending=True).values[:, :2].T
    threshold = a * (2*a / (a+b)).log() + b * (2*b / (a+b)).log()
    flipped = p.argmax(-1) != q.argmax(-1)
    assert flipped.any() and (~flipped).any()
    assert (kl[flipped] >= threshold[flipped]).all()
    assert result["forward_kl"] == pytest.approx(float(kl.mean()), abs=1e-12)
    assert result["kl_min_flip_mean"] == pytest.approx(float(threshold.mean()), abs=1e-12)
    assert result["kl_min_flip_median"] == pytest.approx(float(torch.quantile(threshold, .5)), abs=1e-12)
    assert result["frac_kl_ge_min_flip"] == float((kl >= threshold).double().mean())
    assert result["greedy_flip_rate"] == float(flipped.double().mean())


def test_kl_flip_boundary_is_tight():
    # A tie picks class zero, just enough to flip the old winner.
    base = torch.tensor([[.2, .8]], dtype=torch.double).log()
    tie = torch.zeros_like(base)
    result = measure_kl_label_bridge(base, tie, [1])
    assert result["greedy_flip_rate"] == 1.
    assert result["forward_kl"] == pytest.approx(result["kl_min_flip_mean"], abs=1e-12)
    assert measure_kl_label_bridge(tie, base, [1])["kl_min_flip_mean"] == 0.


class QuadraticLM(nn.Module):
    """P(target=0|domain) = exp(-Q_domain), hence next-token NLL is exactly Q."""

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor([[.004], [-.002]], dtype=torch.double))
        self.register_buffer("centers", torch.tensor([[.001, .003], [-.002, -.004]], dtype=torch.double))
        self.register_buffer("hessians", torch.tensor([[[3., .5], [.5, 1.]], [[1., -.3], [-.3, 2.]]],
                                                       dtype=torch.double))

    def forward(self, ids):
        offset = self.weight[:, 0] - self.centers[ids]
        q = 0.5 * torch.einsum("...i,...ij,...j->...", offset, self.hessians[ids], offset)
        return torch.stack((torch.zeros_like(q), q.expm1().log()), dim=-1)


def test_quadratic_interference():
    model = QuadraticLM()
    w = model.weight.detach()[:, 0].clone()
    batches, factors, analytic_grads = {}, {}, {}
    for i, name in enumerate(("A", "B")):
        ids = torch.full((2, 3), i)
        batches[name] = [(ids, torch.zeros_like(ids))]
        r, u = torch.linalg.eigh(model.hessians[i])
        factors[name] = {"weight": (u, r, torch.ones(1, 1), torch.ones(1))}
        analytic_grads[name] = model.hessians[i] @ (w - model.centers[i])
    lr = .25
    result = measure_cross_domain_interference(model, torch.optim.SGD(model.parameters(), lr=lr),
                                               batches, batches, f_domain_factors=factors)
    for b, row in result["matrix"].items():
        delta = -lr * analytic_grads[b]
        for i, (a, cell) in enumerate(row.items()):
            linear = float(analytic_grads[a] @ delta)
            quad = float(.5 * delta @ model.hessians[i] @ delta)
            assert abs(cell["first_order"] - linear) < 1e-8
            assert abs(cell["second_order_sym"] - quad) < 1e-8
            assert abs(cell["second_order_exact"] - quad) < 1e-8
            assert abs(cell["second_order_fisher_kfac"] - quad) < 1e-8
            assert abs(cell["cubic_remainder"]) < 1e-10
            assert cell["grad_cosine"] == pytest.approx(float(analytic_grads[a] @ delta /
                                                              (analytic_grads[a].norm() * delta.norm())), abs=1e-6)
            assert cell["L_A_before"] == result["base_losses"][a]
    assert result["summary"]["mean_diag_gain"] > 0
    assert torch.equal(w, model.weight[:, 0])
    json.dumps(result, allow_nan=False)


def tiny_model():
    return ModernTransformer(MuPConfig(vocab_size=13, d_model=8, d_head=4, base_d_head=4,
                                       base_d_model=8, n_layers=1, readout_zero_init=False))


def test_data_kfac_factors_use_held_out_prefixes_and_preserve_model():
    model = tiny_model()
    model.norm.eval()
    modes = [m.training for m in model.modules()]
    for p in list(model.parameters())[::2]:
        p.grad = torch.randn_like(p)
    grads = [(p.grad, p.grad.clone() if p.grad is not None else None) for p in model.parameters()]
    ids = torch.randint(13, (2, 7))
    short = torch.tensor([[1, 2, 3]])
    padded = dict(input_ids=torch.tensor([[1, 2, 3, -1]]), attention_mask=torch.tensor([[1, 1, 1, 0]]))
    rng = torch.get_rng_state()
    seen, readout_dtypes = [], []
    with (model.register_forward_pre_hook(lambda _, args: seen.append(args[0].clone())),
          model.lm_head.register_forward_hook(lambda _, args, out: readout_dtypes.append(out.dtype))):
        factors = collect_data_kfac_factors(model, [ids, padded], seed=31)
    assert len(seen) == 2 and torch.equal(seen[0], ids) and torch.equal(seen[1], short)
    assert readout_dtypes == [torch.float32, torch.float32]
    assert torch.equal(torch.get_rng_state(), rng)
    assert [m.training for m in model.modules()] == modes
    for p, (original, saved) in zip(model.parameters(), grads, strict=True):
        assert p.grad is original
        if saved is not None:
            assert torch.equal(p.grad, saved)

    linears = target_linears(model)
    assert factors.keys() == linears.keys()
    for name, mod in linears.items():
        for side, size in (("L", mod.out_features), ("R", mod.in_features)):
            q, eig = factors[name]["Q_" + side], factors[name]["eig_" + side]
            assert q.device.type == eig.device.type == "cpu"
            assert q.dtype == torch.float16 and eig.dtype == torch.float32
            assert q.shape == (size, size) and eig.shape == (size,)
            assert (eig >= 0).all() and eig.sum() > 0
            torch.testing.assert_close(q.float().T @ q.float(), torch.eye(size), atol=1e-3, rtol=0.)

    # The first projection's activation Gram is token-weighted across batches.
    tokens = torch.cat((ids.flatten(), short.flatten()))
    x = model.layers[0].attn_norm(model.embed_tokens(tokens)).detach()
    f = factors["layers.0.attn.q_proj"]
    q = f["Q_R"].float()
    torch.testing.assert_close((q * f["eig_R"]) @ q.T, x.T @ x / len(tokens), atol=1e-3, rtol=1e-3)
    frozen = model.requires_grad_(False)
    assert_identical(factors, collect_data_kfac_factors(frozen, [ids, short], seed=31))


def assert_identical(a, b):
    if isinstance(a, torch.Tensor):
        assert (a.shape, a.dtype, a.device) == (b.shape, b.dtype, b.device)
        assert torch.equal(a.contiguous().reshape(-1).view(torch.uint8),
                           b.contiguous().reshape(-1).view(torch.uint8))
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            assert_identical(a[k], b[k])
    elif isinstance(a, (tuple, list)):
        for x, y in zip(a, b, strict=True):
            assert_identical(x, y)
    else:
        assert a == b


@pytest.mark.parametrize("name", ["adamw", "muon", "soap", "viveka"])
def test_interference_restores_live_optimizer_and_model(name, monkeypatch):
    model = tiny_model()
    kwargs = {"probe_rows": 2, "probe_len": 4, "gate_control": "shuffled"} if name == "viveka" else {}
    opt = build_optimizer(name, model, lr=.03, weight_decay=.08, **kwargs)
    batches = {d: [torch.randint(13, (2, 6)), torch.randint(13, (1, 3))] for d in ("web", "code", "math")}
    padded, short = batches["code"]
    mask = torch.tensor([[0, 1, 1, 1, 1, 1], [1, 1, 1, 0, 0, 0]])
    labels = padded.clone()
    labels[0, 3] = -100
    batches["code"][0] = dict(input_ids=padded, labels=labels, attention_mask=mask)
    update = _Updates(model, opt, torch.device("cpu"), False)
    update.step(iter(batches["web"]), 2, .2)
    if name == "viveka":
        opt.param_groups[0]["geo_drift"] = 1. + opt.param_groups[0]["refresh_geo_tol"]
        monkeypatch.setattr(opt, "_probe", lambda *_: pytest.fail("unexpected curvature refresh"))
    opt.param_groups[0]["lr"] *= .37
    model.norm.eval()
    model.register_buffer("train_calls", torch.tensor(10))

    def training_effects(mod, _args):
        if mod.training:
            torch.rand(())
            mod.train_calls.add_(1)

    model.register_forward_pre_hook(training_effects)
    weights, state = copy.deepcopy(model.state_dict()), copy.deepcopy(opt.state_dict())
    modes = [m.training for m in model.modules()]
    groups = list(opt.param_groups)
    rng = torch.get_rng_state()
    result = measure_cross_domain_interference(model, opt, batches, batches, max_grad_norm=.2)
    assert all(row.keys() == batches.keys() for row in result["matrix"].values())
    assert result["matrix"]["code"]["web"]["delta_l2_norm"] > 0
    assert_identical(model.state_dict(), weights)
    assert_identical(opt.state_dict(), state)
    assert all(a is b for a, b in zip(opt.param_groups, groups, strict=True))
    assert [m.training for m in model.modules()] == modes
    assert all(p.grad is None for p in model.parameters())
    assert torch.equal(torch.get_rng_state(), rng)

    with torch.no_grad():
        model.eval()
        lp = model(padded[:, :-1]).logits.double().log_softmax(-1)
        scores = lp.gather(-1, padded[:, 1:, None]).squeeze(-1)
        # Only columns predicting unmasked labels with a real preceding context count.
        chosen = torch.cat((scores[0, [1, 3, 4]], scores[1, :2]))
        lp = model(short[:, :-1]).logits.double().log_softmax(-1)
        chosen = torch.cat((chosen, lp.gather(-1, short[:, 1:, None]).flatten()))
        assert result["base_losses"]["code"] == pytest.approx(-float(chosen.mean()), abs=1e-12)

    # Independent real update from the checkpoint: masks, accumulation, LR, decay,
    # live moments and clipping must all yield the same actual displacement.
    if name == "viveka":
        opt.param_groups[0]["refresh_geo_tol"] = math.inf
    update.step(iter(batches["code"]), 2, .2)
    norm = math.sqrt(sum(float((p.detach().double() - weights[k]).square().sum())
                         for k, p in model.named_parameters()))
    assert result["matrix"]["code"]["web"]["delta_l2_norm"] == pytest.approx(norm, abs=1e-12)


def test_probe_failure_restores_after_step():
    model = tiny_model()
    opt = build_optimizer("adamw", model, lr=.01)
    ids = torch.randint(13, (2, 6))
    weights, state = copy.deepcopy(model.state_dict()), copy.deepcopy(opt.state_dict())
    model.eval()

    def fail_after_update(*_):
        raise RuntimeError("injected post-step failure")

    with opt.register_step_post_hook(fail_after_update), pytest.raises(RuntimeError, match="post-step"):
        measure_cross_domain_interference(model, opt, {"eval": [ids]}, {"step": [ids]})
    assert_identical(model.state_dict(), weights)
    assert_identical(opt.state_dict(), state)
    assert not any(m.training for m in model.modules())
    assert all(p.grad is None for p in model.parameters())


@pytest.mark.parametrize(("p", "slope"), [(0.5, 0.), (1., -1.)])
def test_proposition4_wiener_tail(p, slope):
    r = torch.logspace(-1, 6, 85, dtype=torch.double)
    # A common mu sets how soon the asymptotic gate dominates; c_i = 1 everywhere.
    mu = 3.
    gate = 1. / (1. + mu * r.pow(p))
    steps, factors = {}, {}
    for i, ix in enumerate((slice(None, None, 2), slice(1, None, 2))):
        u = torch.linalg.qr(torch.randn(len(r[ix]), len(r[ix]), dtype=torch.double))[0]
        steps[i] = u @ gate[ix, None]
        factors[i] = (u, r[ix], torch.ones(1, 1), torch.ones(1))
    result = measure_tail_kl_bins(steps, factors, 1.)
    assert abs(result["tail_log_slope"] - slope) < .05
    expected = float(.5 * r @ gate.square())
    assert abs(result["total_kl"] - expected) < 1e-9
    assert abs(sum(b["total_kl"] for b in result["bins"]) - expected) < 1e-9
    for b in result["bins"]:
        indices = (r >= b["lo"]) & (r < (b["hi"] or math.inf))
        assert b["count"] == int(indices.sum())
        if b["count"]:
            assert b["geom_mean_r"] == pytest.approx(float(r[indices].log().mean().exp()))
            assert b["mean_kl_per_mode"] == pytest.approx(float((.5*r*gate.square())[indices].mean()))
    json.dumps(result, allow_nan=False)


def test_tail_null_and_zero_modes():
    r = torch.tensor([0., .02, .08, 10.], dtype=torch.double)
    result = measure_tail_kl_bins({"x": torch.ones(4, 1)}, {"x": (torch.eye(4), r, torch.eye(1), torch.ones(1))}, 1.)
    assert result["bins"][0]["count"] == 3
    assert result["bins"][0]["geom_mean_r"] == pytest.approx(.04)
    assert result["tail_log_slope"] is None


def script(name):
    path = Path(__file__).resolve().parents[1] / "scripts" / (name + ".py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_ladder_checkpoints_preserve_training():
    ladder = script("run_pretrain_ladder")
    model = tiny_model()
    reference = copy.deepcopy(model)
    domains = {str(i): [torch.randint(13, (6,)) for _ in range(4)] for i in range(5)}
    train = domains["0"]
    for phase, steps in ((1, 4), (2, 2)):
        opts = [build_optimizer("adamw", m, lr=.01) for m in (model, reference)]
        kwargs = dict(phase=phase, result_path=None, device=torch.device("cpu"), bf16=True, total_steps=steps,
                      batch_size=2, eval_every=steps, warmup_steps=1, domain_val_bytes=dict.fromkeys(domains, 20))
        on = ladder._run_phase(model, opts[0], train, domains, interference_batches=(domains, domains), **kwargs)
        off = ladder._run_phase(reference, opts[1], train, domains, interference_batches=None, **kwargs)
        expected = {"early_phase1": 1, "mid_phase1": 2, "final_phase1": 4} if phase == 1 else {"final_phase2": 2}
        assert {k: v["step"] for k, v in on["cross_domain_interference"].items()} == expected
        for v in on["cross_domain_interference"].values():
            assert len(v["matrix"]) == 5 and all(len(row) == 5 for row in v["matrix"].values())
        assert on["history"] == off["history"]
        assert_identical(model.state_dict(), reference.state_dict())
        assert_identical(opts[0].state_dict(), opts[1].state_dict())


def test_controls_bin_the_same_step_as_theory_probes():
    controls = script("run_theory_controls")
    model = tiny_model()
    observer = build_optimizer("viveka", model, lr=.01, probe_rows=2, probe_len=4)
    observer.maybe_refresh()
    opt = build_optimizer("adamw", model, lr=.01)
    batches = [torch.randint(13, (2, 6))]
    stage = controls._train_with_tail_probe(model, opt, batches, steps=3, f0_factors=_base_factors(observer),
                                            f0_scale=observer.lambda_scale, probe_steps=[3], bf16=False)
    bins = stage["tail_kl_bins"]
    assert bins["step"] == 3
    assert bins["total_kl"] > 0
    assert bins["total_kl"] == pytest.approx(.5 * stage["theory_probes"][0]["fisher_energy"], abs=1e-12)
