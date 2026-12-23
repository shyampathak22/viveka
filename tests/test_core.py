import copy
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from scipy import stats
from torch import nn

from viveka.baselines import AdamW, Muon, OnlineFisherAnchor, SOAP
from viveka.metrics import (
    ContinualMatrix, compute_utf8_bytes, eval_lm_bpb_and_kl, paired_bootstrap_ci,
    paired_mcnemar, summarize_seeds,
)
from viveka.theory_probes import (
    measure_basis_leakage, measure_circuit_reclamation, measure_kfac_step_diagnostics,
    measure_noncommuting_gap, measure_theorem2_commuting,
)
from viveka.viveka import Viveka, _Probe, target_linears


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    prev = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(prev)


@pytest.fixture(autouse=True)
def reproducible():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(72)
        yield


class TinyLM(nn.Module):
    """One-head causal transformer, with a real prefix cache and μP-style readout multiplier."""
    def __init__(self, tied=False, vocab=13):
        super().__init__()
        self.embed = nn.Embedding(vocab, 6)
        self.attn = nn.Linear(6, 18, bias=False)
        self.proj = nn.Linear(6, 6)
        self.norm = nn.LayerNorm(6)
        self.readout = nn.Linear(6, vocab)
        if tied:
            self.readout.weight = self.embed.weight
        self.cache_calls = []

    def get_input_embeddings(self):
        return self.embed

    def get_output_embeddings(self):
        return self.readout

    def forward(self, input_ids, past_key_values=None, use_cache=False):
        x = self.embed(input_ids)
        q, k, v = self.attn(x).chunk(3, -1)
        offset = 0
        if past_key_values is not None:
            offset = past_key_values[0].shape[1]
            k = torch.cat((past_key_values[0], k), dim=1)
            v = torch.cat((past_key_values[1], v), dim=1)
        mask = torch.ones(q.shape[1], k.shape[1], device=x.device, dtype=torch.bool).tril(offset)
        weights = ((q @ k.mT) / math.sqrt(q.shape[-1])).masked_fill(~mask, -math.inf).softmax(-1)
        h = self.norm(x + self.proj(weights @ v))
        if use_cache:
            self.cache_calls.append((q.shape[1], offset))
        return SimpleNamespace(logits=self.readout(h) * .7, past_key_values=(k, v) if use_cache else None)


PROBE = dict(probe_rows=3, probe_batch_size=2, probe_len=5)
OPTIMIZERS = [Viveka, AdamW, Muon, SOAP, OnlineFisherAnchor]


def generator(seed):
    return torch.Generator().manual_seed(seed)


def new_opt(cls, model, **kwargs):
    return cls(model, **(PROBE if issubclass(cls, Viveka) else {}), **kwargs)


def groups(model):
    hidden = {m.weight for m in target_linears(model).values()}
    return [
        dict(kind="embed", params=[model.embed.weight], lr=.018, lr_scale=1.8, weight_decay=.01),
        dict(kind="norm", params=[p for p in model.parameters() if p.ndim == 1],
             lr=.02, lr_scale=2., weight_decay=0.),
        dict(kind="hidden_2d", params=list(dict.fromkeys(p for p in model.parameters() if p in hidden)),
             lr=.01, lr_scale=1., weight_decay=.04),
        dict(kind="readout", params=[] if model.readout.weight is model.embed.weight else [model.readout.weight],
             lr=.015, lr_scale=1.5, weight_decay=.1),
    ]


def loss(model):
    x = torch.arange(39).view(3, 13) % 13
    return F.cross_entropy(model(x).logits[:, :-1].reshape(-1, 13), x[:, 1:].flatten())


@pytest.mark.parametrize("cls", OPTIMIZERS)
@pytest.mark.parametrize("tied", [False, True])
def test_every_parameter_trains_and_groups_preserved(cls, tied):
    model = TinyLM(tied=tied)
    supplied = groups(model)
    opt = new_opt(cls, model, param_groups=supplied, lr=.01)
    assert [(g["kind"], g["lr"], g["lr_scale"], g["weight_decay"]) for g in supplied] == [
        (g["kind"], g["lr"], g["lr_scale"], g["weight_decay"]) for g in opt.param_groups]
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    loss(model).backward()
    grad = {p: (p.grad, p.grad.clone()) for p in model.parameters()}
    opt.step()
    for n, p in model.named_parameters():
        assert p.requires_grad and not torch.equal(before[n], p), n
        assert p.grad is grad[p][0] and torch.equal(p.grad, grad[p][1])
    factors = opt.precond_factors()
    assert factors.keys() == {"attn", "proj"}
    if cls is SOAP:
        assert {"eig_L", "Q_R", "eig_R", "Q_L", "exp_avg_sq"} <= factors["proj"].keys()
    if cls is AdamW:
        assert factors["attn"]["diag_v"] is opt.state[model.attn.weight]["exp_avg_sq"]
    if isinstance(opt, Viveka):
        assert opt.n_refreshes == 1
        assert all("lambda_diag" in opt.state[p] for p in model.parameters() if p.ndim == 1)
        assert (1, 1) in model.cache_calls


@pytest.mark.parametrize("cls", OPTIMIZERS)
def test_validate_parameter_partition(cls):
    model = TinyLM()
    gs = groups(model)
    with pytest.raises(ValueError, match="omit"):
        new_opt(cls, model, param_groups=gs[:-1])
    gs[-1]["params"].append(model.embed.weight)
    with pytest.raises(ValueError, match="exactly one"):
        new_opt(cls, model, param_groups=gs)


def test_default_groups_and_exact_custom_lr_wd():
    model = TinyLM()
    base = Viveka(model, aux_lr=.0001, weight_decay=.05)
    assert [g["kind"] for g in base.param_groups] == ["matrix", "aux_2d", "norm_1d"]
    assert base.param_groups[1]["lr"] == .0001
    assert base.param_groups[2]["lr"] == .0001
    assert base.param_groups[2]["weight_decay"] == 0.0
    assert base.param_groups[0]["weight_decay"] == .05
    gs = groups(model)
    gs[1].update(weight_decay=.4)
    gs[2].update(lr=0.)
    opt = new_opt(Viveka, model, param_groups=gs)
    for p in model.parameters():
        p.grad = torch.zeros_like(p)
    before = {p: p.clone() for p in model.parameters()}
    opt.step()
    for g in gs:
        for p in g["params"]:
            torch.testing.assert_close(p, before[p] * (1 - g["lr"]*g["weight_decay"]), rtol=0, atol=0)


def test_zero_initialized_readout_has_informative_gate():
    model = TinyLM()
    with torch.no_grad():
        model.readout.weight.zero_()
    opt = new_opt(Viveka, model)
    loss(model).backward()
    opt.step()
    assert opt.lambda_scale > 0
    assert model.readout.weight.abs().max() > 1e-6
    assert opt.geo_drift > 0


@pytest.mark.parametrize("family", ["Llama", "GPTNeoX", "Qwen3"])
def test_offline_transformers_architecture(family):
    # Pythia is GPTNeoX; SmolLM2 uses Llama. No pretrained files are needed.
    import transformers

    config = getattr(transformers, family+"Config")(vocab_size=23, hidden_size=16, intermediate_size=32,
                                                    num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                                                    head_dim=8, max_position_embeddings=24)
    model = getattr(transformers, family+"ForCausalLM")(config)
    opt = new_opt(Viveka, model, scale_mode="median")
    assert len(opt.matrices) == (4 if family == "GPTNeoX" else 7)
    assert model.get_output_embeddings().weight not in set(opt.matrices.values())
    opt.refresh_curvature(generator=generator(0))
    products = [opt._lambda(p).flatten() for p in opt.matrices.values()]
    assert opt.lambda_scale == float(torch.cat(products).median())
    assert len(opt.unigram) == 23 and opt.unigram.min() > 0


@pytest.mark.parametrize("tied", [False, True])
def test_exact_probe_diagonals_and_pooled_input(tied):
    # Cross the 4096-row head chunk boundary. Include a post-head logit scale.
    model = TinyLM(tied=tied, vocab=4103)
    norm = model.norm.weight
    probe = _Probe(model, {}, [norm], None, False)
    ids = torch.tensor([[1, 7, 3], [9, 10, 2]])
    saved = {}

    def capture(name):
        def hook(mod, args, out):
            saved[name] = out
        return hook

    with model.norm.register_forward_hook(capture("h")), model.embed.register_forward_hook(capture("e")):
        logp = model(ids).logits.flatten(0, 1).log_softmax(-1)
        p = logp.exp().detach()
        y = torch.multinomial(p, 1, generator=generator(4))
        gnorm, gembed = torch.autograd.grad(logp.gather(1, y).sum(), [norm, saved["e"]])
    q = torch.rand(len(model.embed.weight))
    q /= q.sum()
    head_diag = .7**2 * (p * (1 - p)).T @ saved["h"].detach().flatten(0, 1).square() / ids.numel()
    embed_diag = torch.outer(q, gembed.flatten(0, 1).square().mean(0))
    probe.collect(ids, q, 2, generator(4))
    torch.testing.assert_close(probe.diag[norm], gnorm.square() / ids.numel())
    torch.testing.assert_close(probe.diag[model.readout.weight], head_diag + (embed_diag if tied else 0))
    torch.testing.assert_close(probe.diag[model.embed.weight], embed_diag + (head_diag if tied else 0))


@pytest.mark.parametrize("ctrl", ["shuffled", "inverted", "random_basis"])
def test_geometry_controls_use_distribution_matched_gates(ctrl):
    model = TinyLM()
    base = new_opt(Viveka, model, lr=.02, fisher_mode="fixed")
    opt = new_opt(Viveka, model, lr=.02, fisher_mode="fixed", gate_control=ctrl, control_seed=43)
    base.refresh_curvature(generator=generator(2))
    opt.refresh_curvature(generator=generator(2))
    for param in model.parameters():
        a, b = base.gate_tensor(param).flatten(), opt.gate_tensor(param).flatten()
        assert torch.equal(a.sort().values, b.sort().values)
        if ctrl == "shuffled" and a.unique().numel() > 1:
            assert torch.equal(b, opt.gate_tensor(param).flatten())
            assert not torch.equal(a, b)
        if ctrl == "inverted":
            order = base._lambda(param).flatten().argsort(stable=True)
            assert torch.equal(b[order], a[order.flip([0])])
    for param in base.matrices.values():
        st, original = opt.state[param], base.state[param]
        for eig, basis in (("r", "Ur"), ("s", "Vs")):
            assert torch.equal(st[eig], original[eig])
            if ctrl == "random_basis":
                q = st[basis]
                assert (q.T @ q - torch.eye(len(q))).norm() < 1e-5
                assert not torch.equal(q, original[basis])
    # Oracle for the *applied* first update on every matrix and diagonal.
    loss(model).backward()
    expected = {}
    for param in model.parameters():
        st, g = opt.state[param], param.grad
        if "Ur" in st:
            g = st["Ur"].T @ g @ st["Vs"]
        d = g / ((g.square() + .5**2 * g.square().mean()).sqrt() + 1e-8) * opt.gate_tensor(param)
        if "Ur" in st:
            d = st["Ur"] @ d @ st["Vs"].T
        expected[param] = param.detach() - .02 * d
    opt.step()
    for p, target in expected.items():
        torch.testing.assert_close(p, target, rtol=1e-6, atol=2e-7)


@pytest.mark.parametrize("mode", ["fixed", "evolving", "accumulated"])
def test_fisher_evolution_formula_and_triggers(mode, monkeypatch):
    model = TinyLM()
    opt = new_opt(Viveka, model, fisher_mode=mode, tau_mem=.1, refresh_geo_tol=.03)
    # Deterministic disjoint curvature observations make persistent memory measurable.
    def probe(gen):
        index = opt.n_refreshes % 2

        def cov(n):
            return torch.diag(torch.eye(n)[index] * 4)

        a = {p: cov(p.shape[1]) for p in opt.matrices.values()}
        g = {p: cov(p.shape[0]) for p in opt.matrices.values()}
        diag = {p: torch.full_like(p, 1. + index) for p in model.parameters() if p not in a}
        return SimpleNamespace(A=a, G=g, diag=diag), torch.ones(13)/13

    monkeypatch.setattr(opt, "_probe", probe)
    assert opt.needs_refresh() and opt.maybe_refresh() and not opt.needs_refresh()
    opt.param_groups[0]["geo_drift"] = .2
    assert opt.needs_refresh() == (mode != "fixed")
    opt.refresh_curvature()
    expected = {"fixed": 1., "evolving": math.exp(-2), "accumulated": .5}[mode]
    assert opt.n_refreshes == (1 if mode == "fixed" else 2)
    for p in opt.matrices.values():
        for k in ("A", "G"):
            d = opt.state[p][k].diagonal()
            assert d[0].item() == pytest.approx(4*expected)
            assert d[1].item() == pytest.approx(4*(1-expected))
            assert opt.state[p][k].device.type == "cpu"
    assert opt.state[model.norm.weight]["lambda_diag"][0].item() == pytest.approx(2-expected)
    if mode == "accumulated":
        opt.refresh_curvature()  # Explicit refresh even with zero drift.
        assert opt.n_refreshes == 3
        assert opt.state[model.attn.weight]["A"][0, 0].item() == pytest.approx(8/3)


def assert_fisher_blend(opt, old, fresh, beta):
    for key, values in (("A", fresh.A), ("G", fresh.G), ("lambda_diag", fresh.diag)):
        for p, value in values.items():
            expected = beta * old[p][key] + (1 - beta) * value
            torch.testing.assert_close(opt.state[p][key], expected)


@pytest.mark.parametrize("beta", [.5, .25, None])
def test_forced_refresh_at_zero_drift(beta):
    model = TinyLM()
    opt = new_opt(Viveka, model)
    opt.refresh_curvature(generator=generator(1))
    opt.refresh_curvature(generator=generator(2))
    assert opt.n_refreshes == 1 and opt.geo_drift == 0
    old = {p: copy.deepcopy(opt.state[p]) for p in model.parameters()}
    fresh, q = opt._probe(generator(3))
    opt.refresh_curvature(force=True, beta=beta, generator=generator(3))
    assert opt.n_refreshes == 2 and opt.geo_drift == 0
    assert torch.equal(opt.unigram, q)
    assert_fisher_blend(opt, old, fresh, .5 if beta is None else beta)


@pytest.mark.parametrize("tied", [False, True])
def test_live_fisher_one_pass_and_training_state(tied):
    model = TinyLM(tied=tied)
    model.embed.padding_idx = 0
    model.norm.eval()
    loss(model).backward()
    model.norm.bias.grad = None
    modes = {m: m.training for m in model.modules()}
    grads = {p: (p.grad, p.grad.clone()) for p in model.parameters() if p.grad is not None}

    def assert_intact():
        assert all(m.training == mode for m, mode in modes.items())
        assert model.norm.bias.grad is None
        for p, (buf, value) in grads.items():
            assert p.grad is buf and torch.equal(p.grad, value)

    opt = new_opt(Viveka, model)
    opt.refresh_curvature(generator=generator(1))
    assert_intact()
    old = {p: copy.deepcopy(opt.state[p]) for p in model.parameters()}

    def stream():
        yield torch.tensor([[1, 0, 1, 2]])
        yield dict(input_ids=torch.tensor([[10, 2, 1, 3, 11, 12]]),
                   attention_mask=torch.tensor([[0, 1, 1, 1, 1, 0]]))
        pytest.fail("read beyond the live token budget")

    # The oracle sees only the two unpadded, budget-truncated contexts.
    ids = torch.tensor([[1, 1, 2], [2, 1, 3]])
    q = torch.bincount(ids.flatten(), minlength=13) / ids.numel()
    q.clamp_min_(torch.finfo(q.dtype).eps / len(q))
    q /= q.sum()
    fresh = _Probe(model, opt.linears, opt.direct, None, False)
    fresh.collect(ids, q, 1, generator(9))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        opt.refresh_from_batches(stream(), beta=.5, max_tokens=6, generator=generator(9))
    assert_intact()
    assert opt.n_refreshes == 2 and opt.geo_drift == 0 and opt.lambda_scale > 0
    assert torch.equal(opt.unigram, q) and opt.unigram.min() > 0
    assert_fisher_blend(opt, old, fresh, .5)
    for p in opt.matrices.values():
        for key in ("r", "s"):
            assert not torch.allclose(opt.state[p][key], old[p][key])


@pytest.mark.parametrize("mode,drift,beta", [
    ("fixed", 0., 1.), ("accumulated", 0., .5),
    ("evolving", 0., .7), ("evolving", .2, math.exp(-2)),
])
def test_live_refresh_defaults(mode, drift, beta):
    model = TinyLM()
    opt = new_opt(Viveka, model, fisher_mode=mode, tau_mem=.1)
    opt.refresh_from_batches([torch.tensor([[1, 1]])], generator=generator(4))
    opt.param_groups[0]["geo_drift"] = drift
    ids = torch.tensor([[2, 2]])
    stream = iter([ids])
    opt.refresh_from_batches(stream, generator=generator(5))
    if mode == "fixed":
        assert next(stream) is ids
        opt.refresh_curvature(force=True, beta=.5, generator=generator(6))
    assert opt.n_refreshes == (1 if mode == "fixed" else 2) and opt.geo_drift == 0
    a, b = model.embed.weight.detach()[1:3]
    expected = beta * torch.outer(a, a) + (1 - beta) * torch.outer(b, b)
    torch.testing.assert_close(opt.state[model.attn.weight]["A"], expected)


def test_refresh_validation():
    model = TinyLM()
    opt = new_opt(Viveka, model)
    for beta in (-.1, 1., math.nan):
        with pytest.raises(ValueError, match="beta"):
            opt.refresh_curvature(beta=beta)
        with pytest.raises(ValueError, match="beta"):
            opt.refresh_from_batches([], beta=beta)
    with pytest.raises(ValueError, match="max_tokens"):
        opt.refresh_from_batches([], max_tokens=0)
    with pytest.raises(ValueError, match="unmasked"):
        opt.refresh_from_batches([dict(input_ids=torch.tensor([[1]]), attention_mask=torch.tensor([[0]]))])
    assert model.training and opt.n_refreshes == 0 and opt.unigram is None


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_sub_ulp_path_and_low_precision_restore(dtype):
    model = TinyLM(tied=True).to(dtype)
    with torch.no_grad():
        # Zero itself has a much smaller ULP than a typical nonzero BF16 weight.
        model.norm.bias.fill_(1.)
    model.norm.eval()
    opt = new_opt(Viveka, model, lr=1e-13, probe_amp="bf16", park_basis_on_cpu=True)
    for p in model.parameters():
        p.grad = torch.ones_like(p)
    before = {p: p.clone() for p in model.parameters()}
    opt.step()
    assert opt.geo_drift == 0
    assert model.training and not model.norm.training
    assert all(torch.equal(p, before[p]) for p in model.parameters())
    clone = new_opt(Viveka, model)
    clone.load_state_dict(opt.state_dict())
    assert clone.n_refreshes == 1 and clone.geo_drift == 0.
    for p in model.parameters():
        for k, v in opt.state[p].items():
            if torch.is_tensor(v):
                assert torch.equal(clone.state[p][k], v) and clone.state[p][k].dtype == v.dtype
        assert clone.state[p]["exp_avg_sq"].dtype == torch.float32


def test_random_frame_drift_uses_actual_delta_and_true_fisher():
    model = TinyLM().to(torch.bfloat16)
    opt = new_opt(Viveka, model, lr=.024, weight_decay=.07, gate_control="random_basis")
    before = {}
    for p in model.parameters():
        p.grad = torch.randn_like(p)
        before[p] = p.detach().double()
    opt.step()
    energy = 0.
    for p in model.parameters():
        d = p.detach().double() - before[p]
        st = opt.state[p]
        if "Ur" in st:
            energy += ((st["G"].double() @ d @ st["A"].double()) * d).sum()
        else:
            energy += (st["lambda_diag"] * d.square()).sum()
    assert opt.geo_drift == pytest.approx(math.sqrt(float(energy)), rel=1e-5)


def test_anchor_closed_form_and_reanchoring():
    model = TinyLM()
    lr, beta = .015, 12.
    opt = new_opt(OnlineFisherAnchor, model, lr=lr, beta=beta)
    opt.update_anchor(generator=generator(8))
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p)*.03)
            p.grad = torch.randn_like(p)
    oracle = {}
    for p in model.parameters():
        st = opt.state[p]
        ref = st["theta_ref"]
        offset = (p.detach() - ref) - lr*p.grad / (p.grad.abs()+1e-8)
        fisher = (torch.kron(st["G"].double(), st["A"].double()) if "Ur" in st else
                  torch.diag(st["lambda_diag"].flatten().double()))
        oracle[p] = ref + torch.linalg.solve(torch.eye(p.numel()) + lr*beta*fisher, offset.double().flatten()
                                             ).reshape_as(p).float()
    opt.step()
    for p, expected in oracle.items():
        torch.testing.assert_close(p, expected, rtol=1e-5, atol=1e-6)
    opt.update_anchor(generator=generator(9))
    assert opt.n_refreshes == 2
    for p in model.parameters():
        assert torch.equal(opt.state[p]["theta_ref"], p)


def test_soap_covariance_qr_and_muon_aspect_scaling():
    model = TinyLM()
    opt = SOAP(model, precond_freq=2, betas=(.85, .61))
    p = model.attn.weight
    p.grad = torch.randn_like(p)
    cov = .39 * (p.grad @ p.grad.T)
    opt.step()
    q = opt.state[p]["Q_L"].clone()
    p.grad = torch.randn_like(p)
    cov = .61*cov + .39 * (p.grad @ p.grad.T)
    opt.step()
    torch.testing.assert_close(opt.state[p]["L"], cov)
    expected, _ = torch.linalg.qr(opt.state[p]["L"] @ q)
    torch.testing.assert_close(opt.state[p]["Q_L"].abs(), expected.abs())
    q = opt.state[p]["Q_L"].clone()
    opt.step()
    assert torch.equal(opt.state[p]["Q_L"], q) and not torch.equal(opt.state[p]["L"], cov)
    wide = torch.randn(4, 8)
    mu = Muon(model)
    a = mu._matrix_direction({}, wide, mu.param_groups[0])
    b = mu._matrix_direction({}, wide, dict(mu.param_groups[0], spectral_mup_scale=False))
    torch.testing.assert_close(a, b * math.sqrt(.5))


class ByteTokenizer:
    all_special_ids = [0, 12]

    def decode(self, ids, *, skip_special_tokens, clean_up_tokenization_spaces):
        assert skip_special_tokens and not clean_up_tokenization_spaces
        return b"".join({1: b"\xc3", 2: b"\xa9", 3: b"cat"}.get(i, b".") for i in ids).decode(errors="replace")


def test_exact_bpb_and_full_vocab_kl():
    model = TinyLM()
    ref = copy.deepcopy(model)
    tok = ByteTokenizer()
    ids = torch.tensor([[0, 1, 2, 3, 12], [0, 3, 4, 12, 12]])
    mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 1, 0]])
    assert compute_utf8_bytes(ids, tok) == len("écatcat.".encode())
    batch = dict(input_ids=ids, attention_mask=mask)
    result = eval_lm_bpb_and_kl(model, [batch], ref_model=ref, tokenizer=tok)
    assert result["kl"] == 0 and result["total_tokens"] == 7
    before = ref(ids).logits[:, :-1].log_softmax(-1)
    valid = mask[:, 1:].bool()
    expected = F.nll_loss(before[valid], ids[:, 1:][valid], reduction="sum").item()
    assert result["bpb"] == pytest.approx(expected/math.log(2)/9)
    assert result["ppl"] == pytest.approx(math.exp(expected/7))
    with torch.no_grad():
        model.readout.weight[11].add_(torch.randn(6))  # Not one of the labels.
    right = model(ids).logits[:, :-1].log_softmax(-1)
    oracle = (before.exp() * (before-right))[valid].sum(-1).mean().item()
    from_ref = eval_lm_bpb_and_kl(model, [batch], ref_model=ref)
    from_cache = eval_lm_bpb_and_kl(model, [batch], ref_logprobs=[before.detach()])
    split = [{k: v[i:i+1] for k, v in batch.items()} for i in range(2)]
    concatenated = eval_lm_bpb_and_kl(model, split, ref_logprobs=before.detach())
    assert oracle > 0 and from_ref["kl"] == pytest.approx(oracle, abs=1e-7)
    assert from_cache["kl"] == pytest.approx(oracle, abs=1e-7)
    assert concatenated["kl"] == from_cache["kl"]
    # More than one logits chunk. Check actual prefix reuse and prediction alignment.
    long = torch.randint(13, (1, 263))
    full = model(long).logits[:, :-1]
    oracle_nll = F.cross_entropy(full.flatten(0, 1), long[:, 1:].flatten()).item()
    assert eval_lm_bpb_and_kl(model, [long])["token_nll"] == pytest.approx(oracle_nll)
    assert (128, 128) in model.cache_calls


def test_continual_and_statistics():
    r = ContinualMatrix(3)
    for i, scores in enumerate([[.2, .3, .4], [.8, .45, .1], [.75, .9, .5], [.7, .6, 1.]]):
        r.record(i, scores, base_kl=.1*i, anchor_scores={"acc": .9})
    assert r.overall_performance() == pytest.approx(2.3/3)
    assert r.backward_transfer() == pytest.approx(-.2)
    assert r.forward_transfer() == pytest.approx(.125)
    assert r.per_task_retention(1) == [.3, .45, .9, .6]
    assert r.base_kl[-1] == pytest.approx(.3) and r.anchor_scores[1] == {"acc": .9}
    summary = summarize_seeds([2, 3, 4])
    assert summary == pytest.approx(dict(n=3, mean=3, std=1, sem=1/math.sqrt(3),
                                        ci_low=3-4.30265272975/math.sqrt(3), ci_high=3+4.30265272975/math.sqrt(3)))
    assert math.isnan(summarize_seeds([1])["ci_low"])
    assert paired_bootstrap_ci([3, 5, 2], [1, 3, 0]) == {"n": 3, "mean": 2., "ci_low": 2., "ci_high": 2.}
    a, b = [1]*6 + [0, 1], [0]*6 + [1, 1]
    out = paired_mcnemar(a, b)
    assert out == pytest.approx(dict(n10=6, n01=1, z=5/math.sqrt(7), p=.125))
    assert paired_mcnemar(a, a)["p"] == 1.


def orthogonal(n):
    return torch.linalg.qr(torch.randn(n, n, dtype=torch.float64))[0]


def test_dense_theory_identities_and_partial_leakage():
    n = 11
    u, q = orthogonal(n), orthogonal(n)
    lam, x = torch.rand(n, dtype=torch.double)+.02, torch.rand(n, dtype=torch.double)+.03
    f, p = (u*lam) @ u.T, (q*x) @ q.T
    g = torch.randn(n, dtype=torch.double)

    def R(d, progress):
        return float(d @ f @ d / (progress @ d)**2)

    c = measure_theorem2_commuting(lam, x, u.T @ g)
    ratio = R((u*x) @ u.T @ g, g)/R(g, g)
    assert c["ratio_lhs"] == pytest.approx(ratio, abs=1e-10)
    assert c["dispersion"]+c["cov_term"] == pytest.approx(ratio, abs=1e-10)
    assert c["spearman_rho"] == pytest.approx(stats.spearmanr(lam, x.square()).statistic)
    torch.testing.assert_close(c["pi"], (u.T @ g).square()/g.dot(g))
    gap = measure_noncommuting_gap(f, p, g)
    assert gap["ratio"] == pytest.approx(R(p @ g, g)/R(torch.linalg.solve(f, g), g), abs=1e-10)
    assert gap["ratio"] == pytest.approx(1+gap["cv_rho_sq"], abs=1e-10)
    leak = measure_basis_leakage(lam, u, p)
    for i, e in enumerate(u.T):
        assert leak["per_mode"][i] == pytest.approx(R(p @ e, e)/R(e, e), abs=1e-10)
    flat, stiff = leak["flat_modes"], leak["stiff_modes"]
    cross = u[:, stiff].T @ p @ u[:, flat]
    expected = (lam[stiff, None]*cross.square()).sum(0) / (lam[flat] * (u.T @ p @ u).diag()[flat].square())
    torch.testing.assert_close(leak["flat_to_stiff_per_mode"], expected)


def test_kfac_against_full_block_metric_and_rotation():
    tensors = {}
    gs, ds, f0, tasks, weighted = {}, {}, {}, {}, []
    for name, m, n in (("l1", 4, 3), ("l2", 2, 4)):
        u, v, q, w = orthogonal(m), orthogonal(n), orthogonal(m), orthogonal(n)
        r, s = torch.rand(m).double()+.1, torch.rand(n).double()+.1
        x = torch.rand(m, n).double()+.2
        gs[name] = torch.randn_like(x)
        ds[name] = q @ (x*(q.T @ gs[name] @ w)) @ w.T
        f0[name] = dict(Ur=u, Vs=v, r=r, s=s)
        tasks[name] = dict(Q_L=q, Q_R=w, v=x.reciprocal().square(), eps=0.)
        tensors[name] = torch.kron((u*r) @ u.T, (v*s) @ v.T)
        basis = torch.kron((u.T @ q).contiguous(), (v.T @ w).contiguous())
        dense = (basis*x.flatten()) @ basis.T
        lam = torch.outer(r, s).flatten()
        pi = (u.T @ gs[name] @ v).flatten().square()
        weighted.append((pi, lam, (dense @ dense).diag(), dense))
    stats_ = measure_kfac_step_diagnostics(gs, ds, f0, tasks)
    F0 = torch.block_diag(*tensors.values())
    g, d = [torch.cat([v.flatten() for v in dic.values()]) for dic in (gs, ds)]
    value = float((d @ F0 @ d)/(g @ d)**2)
    assert stats_["R_step"] == pytest.approx(value, abs=1e-10)
    assert stats_["ratio_to_raw"] == pytest.approx(float(value*(g @ g)**2/(g @ F0 @ g)), abs=1e-10)
    assert stats_["ratio_to_natural"] == pytest.approx(float(value*(g @ torch.linalg.solve(F0, g))), abs=1e-10)
    for name, (pi, lam, x2, dense) in zip(gs, weighted, strict=True):
        sub = stats_["layers"][name]
        energy = lam @ dense.square()
        normalizer = lam * dense.diag().square()
        expected = energy.sum()/normalizer.sum()
        assert sub["basis_leakage"]["weighted_mean"] == pytest.approx(float(expected), abs=1e-10)
        for unit in sub["basis_leakage"]["unit_modes"].values():
            i, j = unit["index"]
            k = i*gs[name].shape[1]+j
            assert unit["ratio"] == pytest.approx(float(energy[k]/normalizer[k]), abs=1e-10)
        w = pi/pi.sum()
        assert sub["cov_pi"] == pytest.approx(float(w @ ((lam-w.dot(lam))*(x2-w.dot(x2)))), abs=1e-10)
        # Independently compute weighted CDF midranks with pairwise comparisons.
        def ranks(a):
            return ((a[:, None] > a).double() + .5*(a[:, None] == a).double()) @ w
        ra, rb = ranks(lam), ranks(x2)
        cov = np.cov(ra.numpy(), rb.numpy(), aweights=w.numpy())
        assert sub["weighted_spearman"] == pytest.approx(cov[0, 1]/math.sqrt(cov[0, 0]*cov[1, 1]))


def test_circuit_reclamation_categories_and_rotating_frames():
    # Track the task frame even when later eigensystems reorder or change sign.
    snaps = []
    for r in ([1, 1, 1, 8], [5, 7, 5, 8], [4, 1, 1, 8], [4, 2, 5, 8]):
        diag = torch.tensor(r, dtype=torch.float)
        order = diag.argsort(descending=True)
        snaps.append({"proj": dict(r=diag[order], s=torch.ones(1), Ur_top=-torch.eye(4)[:, order],
                                   Vs_top=torch.ones(1, 1)),
                      "bias": dict(row_mean=diag)})
    result = measure_circuit_reclamation(snaps, 1, top_frac=.75)
    assert result["counts"] == dict(retained=2, reclaimed=2, re_sensitized=2)
    for layer in result["layers"].values():
        assert layer["trajectory"].shape == (4, 3)
        assert sorted(layer["trajectory"][-1].tolist()) == [2., 4., 5.]


def test_transformer_step_diagnostics_and_snapshots():
    model = TinyLM()
    fisher = new_opt(Viveka, model, fisher_mode="accumulated")
    fisher.refresh_curvature(generator=generator(0))
    soap = SOAP(model)
    snaps = [fisher.snapshot_fisher_stats(top_k=2)]
    for i in (1, 2):
        soap.zero_grad()
        loss(model).backward()
        gs = {n: p.grad.clone() for n, p in fisher.matrices.items()}
        before = {n: p.detach().clone() for n, p in fisher.matrices.items()}
        soap.step()
        steps = {n: p-before[n] for n, p in fisher.matrices.items()}
        result = measure_kfac_step_diagnostics(gs, steps, fisher.precond_factors(), soap.precond_factors())
        assert result["R_step"] > 0 and result["ratio_to_raw"] > 0
        assert all(math.isfinite(lay["basis_leakage"]["weighted_mean"]) for lay in result["layers"].values())
        fisher.refresh_curvature(generator=generator(i))
        snaps.append(fisher.snapshot_fisher_stats(top_k=2))
    assert snaps[0]["attn"]["n_refreshes"] == 1 and snaps[2]["attn"]["n_refreshes"] == 3
    assert not torch.equal(snaps[0]["attn"]["r"], snaps[-1]["attn"]["r"])
    assert "row_mean" in snaps[-1]["embed.weight"] and "row_mean" in snaps[-1]["norm.bias"]
    result = measure_circuit_reclamation(snaps, 1, .25)
    assert result["layers"]["attn"]["frame"] == "ordered_qr_modes"
    assert sum(result["counts"].values()) == sum(len(f["indices"]) for f in result["layers"].values())
