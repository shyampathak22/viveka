import json
import math
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from scripts import run_pretrain_audit as audit
from viveka.baselines import OnlineFisherAnchor
from viveka.data_mix import DOMAIN_MIX_SPEC, make_synthetic_domain_shards
from viveka.model_mup import ModernTransformer, MuPConfig
from viveka.viveka import Viveka


TINY = MuPConfig(vocab_size=16, d_model=8, base_d_model=8, d_head=4, base_d_head=4, n_layers=1)


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    threads = torch.get_num_threads()
    with torch.random.fork_rng(devices=[]):
        torch.set_num_threads(1)
        try:
            yield
        finally:
            torch.set_num_threads(threads)


@pytest.mark.parametrize("control", ["none", "random_basis"])
def test_refresh_transports_active_diagonal_covariance(control):
    torch.manual_seed(21)
    model = ModernTransformer(replace(TINY, readout_zero_init=False))
    opt = Viveka(model, gate_control=control, park_basis_on_cpu=True)
    assert opt.param_groups[0]["transport_v"] is True
    opt.refresh_from_batches(torch.randint(16, (4, 8)))
    p, norm = model.layers[0].attn.k_proj.weight, model.norm.weight
    p.grad, norm.grad = torch.randn_like(p), torch.randn_like(norm)
    opt.step()
    st = opt.state[p]
    old_u, old_v = st["Ur"], st["Vs"]
    old = st["exp_avg_sq"].clone()
    first, aux = st["exp_avg"].clone(), opt.state[norm]["exp_avg_sq"].clone()
    # Change the active random frame too, rather than testing only a fixed Haar draw.
    opt.param_groups[0]["control_seed"] += 1
    with torch.autocast("cpu", dtype=torch.bfloat16):
        opt.refresh_from_batches(torch.randint(16, (4, 8)), beta=0.)

    # Independent oracle: rotate the entire covariance of row-major vec(W).
    left = st["Ur"].double().T @ old_u.double()
    right = st["Vs"].double().T @ old_v.double()
    rotation = torch.kron(left.contiguous(), right.contiguous())
    cov = rotation @ torch.diag(old.double().flatten()) @ rotation.T
    actual = st["exp_avg_sq"]
    assert actual.dtype == torch.float32 and (actual >= 0).all()
    assert not torch.allclose(actual, old)
    torch.testing.assert_close(actual, cov.diag().view_as(p).float(), rtol=2e-6, atol=1e-8)
    torch.testing.assert_close(actual.sum(), old.sum(), rtol=2e-6, atol=0.)
    assert torch.equal(st["exp_avg"], first)
    assert torch.equal(opt.state[norm]["exp_avg_sq"], aux)


def _commit(opt, *, rotate=False):
    def diagonal(n):
        return torch.diag(torch.arange(n, 0, -1, dtype=torch.float32))

    def gram(n):
        # Positive-definite 2x2 Fisher blocks. One ordered QR sweep turns each
        # consecutive pair through atan(3/4), mixing occupied and empty rows.
        return torch.kron(torch.eye(n // 2), torch.tensor([[4., 3.], [3., 4.]])) if rotate else diagonal(n)

    hidden = opt.matrices.values()
    probe = SimpleNamespace(A={p: diagonal(p.shape[1]) for p in hidden},
                            G={p: gram(p.shape[0]) for p in hidden}, diag={})
    opt._commit_probe(probe, torch.ones(16) / 16, beta=0.)


def test_unchanged_basis_preserves_variance_exactly():
    opt = Viveka(ModernTransformer(TINY))
    _commit(opt)
    p = opt.model.layers[0].mlp.down_proj.weight
    p.grad = torch.randn_like(p)
    opt.step()
    before = opt.state[p]["exp_avg_sq"].clone()
    _commit(opt)
    assert torch.equal(opt.state[p]["exp_avg_sq"], before)


def _refresh_jump(transport):
    """Isolate carried momentum on step 3 without a new gradient or gate."""
    torch.manual_seed(0)
    opt = Viveka(ModernTransformer(TINY), lr=.00448, mu=0., v_floor=.1,
                 refresh_geo_tol=1e8, transport_v=transport)
    hidden = list(opt.matrices.values())
    _commit(opt)
    norms = []
    for step in (1, 2, 3):
        if step == 3:
            _commit(opt, rotate=True)
        for p in hidden:
            p.grad = torch.zeros_like(p)
            if step == 2:
                p.grad[::2] = 1.
        before = [p.detach().clone() for p in hidden]
        opt.step()
        delta = torch.cat([(p.detach() - b).flatten() for p, b in zip(hidden, before, strict=True)])
        norms.append(float(delta.double().norm()))
    return norms


def test_transport_eliminates_step_three_refresh_jump():
    stale, moved = _refresh_jump(False), _refresh_jump(True)
    print(f"step 2: {stale[1]:.12f}; step 3 stale: {stale[2]:.12f}; transported: {moved[2]:.12f}")
    assert stale[:2] == moved[:2] and moved[0] == 0.
    assert stale[2] / stale[1] == pytest.approx(6.7, abs=.02)
    assert .9 < moved[2] / moved[1] < 1.12


def test_reanchoring_does_not_transport_native_adam_variance():
    model = ModernTransformer(replace(TINY, readout_zero_init=False))
    opt = OnlineFisherAnchor(model, probe_rows=2, probe_len=4, probe_ctx_len=1)
    p = model.layers[0].attn.v_proj.weight
    p.grad = torch.randn_like(p)
    opt.step()
    before = opt.state[p]["exp_avg_sq"].clone()
    legacy = opt.state_dict()
    del legacy["param_groups"][0]["transport_v"]
    opt.load_state_dict(legacy)
    opt.update_anchor()
    assert torch.equal(opt.state[p]["exp_avg_sq"], before)


def test_audit_cli(tmp_path):
    args = audit.parse_args([])
    assert (args.stage, args.device, args.seeds) == ("all", "cuda:0", [0, 1, 2])
    assert (args.proxy_tokens, args.scale_tokens) == (20_000_000, 100_000_000)
    args = audit.parse_args(["--stage", "proxy", "--seeds", "4", "9"])
    assert args.stage == "proxy" and args.seeds == [4, 9]
    with pytest.raises(SystemExit):
        audit.parse_args(["--seeds", "0", "0"])
    with pytest.raises(FileNotFoundError, match="--stage proxy"):
        audit.main(["--device", "cpu", "--stage", "scale50m", "--out-dir", str(tmp_path)])


def test_tiny_audit_grid_transfer_diagnostics_and_resume(tmp_path, monkeypatch):
    data, out = tmp_path / "data", tmp_path / "out"
    make_synthetic_domain_shards(data, train_tokens=512, val_tokens_per_domain=20, seq_len=4, vocab_size=16)
    monkeypatch.setitem(audit.LADDER_PRESETS, "proxy_25m", TINY)
    monkeypatch.setitem(audit.LADDER_PRESETS, "scale_50m", replace(TINY, d_model=16, n_heads=4, n_kv_heads=2))
    monkeypatch.setattr(audit, "_trim_ram", lambda: None)
    argv = ["--device", "cpu", "--data-dir", str(data), "--out-dir", str(out), "--seeds", "2",
            "--seq-len", "4", "--proxy-tokens", "23", "--scale-tokens", "37", "--batch-size", "2",
            "--grad-accum", "2", "--sequences-per-domain", "5"]
    audit.main(argv)
    locked = json.loads((out / audit.LOCK).read_text())
    trials = [json.loads(path.read_text()) for path in (out / "proxy_25m").glob("*.json")]
    assert len(trials) == 45
    assert all(r["config"]["seed"] == 0 and r["train_tokens"] == 23 and "bio" not in r["per_domain_bpb"]
               for r in trials)
    for name in ("adamw", "muon", "soap", "viveka"):
        rows = [r for r in trials if r["config"]["optimizer"] == name]
        hidden = (.01, .03, .1) if name == "muon" else (.001, .003, .01, .03)
        assert {(r["config"]["hidden_lr"], r["config"]["aux_lr"]) for r in rows} == {
            (h, a) for h in hidden for a in (.001, .003, .01)}
        best = min((r["overall_bpb"], r["config"]["hidden_lr"], r["config"]["aux_lr"]) for r in rows)
        assert (locked[name]["val_bpb"], locked[name]["hidden_lr"], locked[name]["aux_lr"]) == best

    summary = json.loads((out / "summary_scale_50m.json").read_text())
    assert summary["seeds"] == [2] and set(summary["conditions"]) == set(audit.CONDITIONS)
    for condition in audit.CONDITIONS:
        path = out / "scale_50m" / f"{condition}_s2.json"
        rec = json.loads(path.read_text())
        cfg, groups = rec["config"], rec["groups"]
        rate = locked[cfg["optimizer"]]
        assert "bio" not in cfg["train_weights"] and rec["train_tokens"] == 37
        assert set(rec["per_domain_bpb"]) == set(DOMAIN_MIX_SPEC)
        metrics = rec["history"][-1]["per_domain"].values()
        assert rec["overall_bpb"] == pytest.approx(sum(m["total_nats"] for m in metrics)
                                                   / (math.log(2) * sum(m["total_utf8_bytes"] for m in metrics)))
        assert groups["hidden_2d"]["lr"] == pytest.approx(rate["hidden_lr"] / (1 if condition == "muon" else 2))
        assert groups["hidden_2d"]["lr_times_wd"] == pytest.approx(.1 * rate["hidden_lr"])
        assert groups["norm"]["weight_decay"] == 0
        for key in ("norm", "embed", "readout"):
            assert groups[key]["lr"] == pytest.approx(rate["aux_lr"])
        if condition.startswith("viveka"):
            extra = cfg["opt_kwargs"]
            assert extra["transport_v"] and extra["refresh_geo_tol"] == .15 and rec["refresh_count"] >= 1
            assert groups["hidden_2d"]["mu"] == (0 if condition == "viveka_mu0" else .05)
            assert extra["v_floor"] == (0 if condition == "viveka_vf0" else .1)
            assert all(groups[k]["mu"] == 0 for k in ("norm", "embed", "readout"))
        assert rec["throughput_tok_s"] > 0 and rec["optimizer_memory_bytes"]["cpu_state_bytes"] > 0
        matrix = torch.tensor(rec["cross_domain_interference"]["I"])
        assert matrix.shape == (5, 5) and torch.equal(matrix, matrix.T) and matrix.isfinite().all()
        analysis = rec["mech_interp"]
        assert "bio" not in analysis["trained_domains"] and "bio" in analysis["domains"]
        assert all(math.isfinite(analysis["layers"][0]["trained"][k]) for k in audit.REP_METRICS)
        state = torch.load(path.with_suffix(".pt"), map_location="cpu", weights_only=True)
        assert rec["max_norm_weight"] == max(float(t.abs().max()) for n, t in state.items() if n.endswith("norm.weight"))

    monkeypatch.setattr(audit, "_train", lambda *a: pytest.fail("retrained a completed run"))
    audit.main(argv)
    path.write_text("{")
    assert audit._cached(path, cfg) is None
