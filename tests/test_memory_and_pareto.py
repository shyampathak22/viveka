import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from scripts import run_mu0_ablation as mu0
from scripts import run_phase2_pareto as pareto
from viveka.baselines import AdamW, Muon, OnlineFisherAnchor, SOAP
from viveka.data_mix import make_synthetic_domain_shards
from viveka.metrics import optimizer_memory_bytes
from viveka.model_mup import ModernTransformer, MuPConfig
from viveka.viveka import Viveka


TINY = MuPConfig(vocab_size=16, d_model=8, base_d_model=8, d_head=4, base_d_head=4,
                 n_layers=1, d_ff=12, readout_zero_init=False)


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    threads = torch.get_num_threads()
    precision = torch.get_float32_matmul_precision()
    with torch.random.fork_rng(devices=[]):
        torch.set_num_threads(1)
        torch.manual_seed(15)
        yield
        torch.set_num_threads(threads)
        torch.set_float32_matmul_precision(precision)


@pytest.mark.parametrize("cls,park", [
    (AdamW, False), (Muon, False), (SOAP, False), (OnlineFisherAnchor, False),
    (Viveka, False), (Viveka, True),
])
def test_memory_after_step(cls, park):
    model = ModernTransformer(TINY)
    kwargs = {}
    if issubclass(cls, Viveka):
        kwargs.update(probe_rows=2, probe_len=4, probe_ctx_len=2, park_basis_on_cpu=park)
    opt = cls(model, **kwargs)
    assert optimizer_memory_bytes(opt)["total_state_bytes"] == 0
    model(torch.tensor([[1, 2, 3]])).logits.square().mean().backward()
    opt.step()
    result = optimizer_memory_bytes(opt)

    # Independent accounting from model dimensions; CPU factors/moments are FP32.
    total = sum(p.numel() for p in model.parameters())
    matrices = list(opt.matrices.values())
    hidden = sum(p.numel() for p in matrices)
    grams = sum(m*m + n*n for m, n in (p.shape for p in matrices))
    spectra = sum(sum(p.shape) for p in matrices)
    expected = 2 * total
    if cls is AdamW:
        expected += len(list(model.parameters()))  # tensor step counters
    elif cls is Muon:
        expected -= hidden  # one momentum buffer in place of two moments
    else:
        expected += 2 * grams + spectra
        if issubclass(cls, Viveka):
            expected += total - hidden + TINY.vocab_size  # auxiliary diagonal and unigram
        if cls is OnlineFisherAnchor:
            expected += total
    assert result["gpu_state_bytes"] == 0
    assert result["total_state_bytes"] == result["cpu_state_bytes"] == 4 * expected
    keys = result["by_key_bytes"]
    assert sum(v["cpu"] for v in keys.values()) == 4 * expected
    assert all(v["gpu"] == 0 for v in keys.values())
    assert keys["exp_avg"]["cpu"] == 4 * (total - hidden if cls is Muon else total)


def test_memory_counts_shared_storage_once_without_mutating_state():
    x = torch.ones(6, dtype=torch.float16)
    opt = SimpleNamespace(state={0: {"first": x, "ignored": 1},
                                 1: {"nested": [x[2:], {"clone": x.clone()}], "alias": x.view(2, 3)}})
    expected = {"gpu_state_bytes": 0, "cpu_state_bytes": 24, "total_state_bytes": 24,
                "by_key_bytes": {"first": {"cpu": 12, "gpu": 0}, "nested": {"cpu": 12, "gpu": 0}}}
    assert optimizer_memory_bytes(opt) == optimizer_memory_bytes(opt) == expected
    assert opt.state[0]["first"] is x and x.eq(1).all()


@pytest.mark.parametrize("script", [pareto, mu0])
def test_script_help(script, capsys):
    with pytest.raises(SystemExit) as exc:
        script.parse_args(["--help"])
    assert exc.value.code == 0 and "usage:" in capsys.readouterr().out


def test_pareto_grid_and_seed_matched_interpolation():
    args = pareto.parse_args(["--device", "cpu"])
    assert args.seeds == [0, 1, 2] and args.bases == ["muon", "viveka"]
    assert args.batch_size * args.grad_accum * pareto.SEQ_LEN == 32768
    config = dict(adamw=.1, soap=.03, muon={"lr": .2, "aux_lr_ratio": .25}, viveka=.01)
    grid = pareto.sweep_grid(args, config)
    assert len(grid) == 20
    assert grid["muon_lr0.01"]["lr"] == pytest.approx(.002)
    assert grid["muon_lr0.01"]["aux_lr_ratio"] == .25
    assert grid["viveka_mu10_lr1"]["lr"] == .01

    def point(seed, bpb, cost):
        return dict(config={"seed": seed}, shift_bpb=bpb, **dict.fromkeys(pareto.COSTS, cost))

    targets = [point(0, 1.5, .2), point(1, 1., .3), point(2, 1., .1)]
    curve = [point(0, 1., .5), point(0, 2., .1), point(1, 1., .5), point(2, 2., .4)]
    match = pareto.matched_costs(targets, curve)
    assert match["outside_range_seeds"] == [2]
    assert [p["interpolated"] for p in match["pairs"]] == [True, False]
    assert match["baseline_minus_viveka"]["old_4domain_kl"]["mean"] == pytest.approx(.15)


def test_tiny_pareto_rebuild_load_and_resume(tmp_path, monkeypatch):
    monkeypatch.setitem(pareto.LADDER_PRESETS, "scale_50m", TINY)
    monkeypatch.setattr(pareto, "SEQ_LEN", 8)
    monkeypatch.setattr(pareto.ladder, "_trim_ram", lambda: None)
    data, base, out = tmp_path / "data", tmp_path / "base", tmp_path / "out"
    make_synthetic_domain_shards(data, train_tokens=512, val_tokens_per_domain=8, seq_len=8, vocab_size=16)
    rates = tmp_path / "rates.json"
    rates.write_text(json.dumps(dict(adamw=.001, soap=.001, muon=.01, viveka=.001)))
    argv = ["--lr-config", str(rates), "--bases", "muon", "--device", "cpu", "--base-dir", str(base), "--out-dir", str(out),
            "--data-dir", str(data), "--baseline-lr-mults", ".01", "--viveka-mus", "1",
            "--viveka-lr-mults", ".3", "--shift-tokens", "16", "--base-tokens", "16",
            "--batch-size", "2", "--grad-accum", "1", "--no-interference", "--rebuild-missing-bases"]
    pareto.main([*argv, "--seeds", "0"])
    path = out / "scale_50m_p2_from_muon_by_adamw_lr0.01_s0.json"
    rec = json.loads(path.read_text())
    domains = rec["history"][-1]["per_domain"]
    assert rec["bio_bpb"] == domains["bio"]["bpb"]
    assert rec["old_4domain_kl"] == pytest.approx(sum(v["kl"] for d, v in domains.items() if d != "bio") / 4)
    assert rec["optimizer_memory_bytes"]["cpu_state_bytes"] > 0
    assert pareto.cached_run(path, dict(rec["config"], steps=2)) is None
    assert Path(rec["config"]["checkpoint"]).is_file()
    base.mkdir()
    torch.save(ModernTransformer(TINY).state_dict(), base / "scale_50m_p1_muon_s1_ckpt.pt")
    original = pareto._run_shift
    calls = []

    def count_runs(*args):
        calls.append(args[0])
        return original(*args)

    monkeypatch.setattr(pareto, "_run_shift", count_runs)
    path.write_text("{")  # an incomplete file is not a cache hit
    pareto.main([*argv, "--seeds", "0", "1"])
    assert calls[0] == path and len(calls) == 5
    assert all(p.name.endswith("_s1.json") for p in calls[1:])
    summary = json.loads((out / "summary_scale_50m_p2_pareto.json").read_text())
    assert all(v["n_seeds"] == 2 for v in summary["phase2_from_base"]["muon"].values())
    with pytest.raises(ValueError, match="Phase 1 settings differ"):
        pareto.main([*argv, "--seeds", "0", "--base-tokens", "32"])


def test_mu0_rotation_without_gates_and_resume(tmp_path, monkeypatch):
    args = mu0.parse_args(["--device", "cpu", "--out-dir", str(tmp_path)])
    assert args.seeds == list(range(5)) and args.steps == 150
    assert args.archs == ["smollm2-360m", "pythia-410m", "qwen3-0.6b"]
    assert mu0.optimizer_kwargs("qwen3-0.6b", 4)["park_basis_on_cpu"]
    arch = args.archs[0]
    opt = Viveka(ModernTransformer(TINY), **mu0.optimizer_kwargs(arch, 1))
    opt.refresh_curvature()
    opt.refresh_curvature(force=True)
    assert opt.n_refreshes == 1 and opt.precond_factors()
    assert all(opt.gate_tensor(p).eq(1).all() for p in opt.model.parameters())
    (tmp_path / arch).mkdir()
    for seed in args.seeds:
        (tmp_path / arch / f"{arch}_viveka_mu0_fixed_s{seed}.json").write_text("{}")
    monkeypatch.setattr(mu0.AutoTokenizer, "from_pretrained", lambda *a: pytest.fail("cached arch loaded"))
    mu0.run_arch(args, arch)


def test_mu0_tiny_frozen_control_with_independent_pricing(tmp_path, monkeypatch, posttrain_sweep):
    class TinyModel(ModernTransformer):
        def gradient_checkpointing_enable(self):
            self.gradient_checkpointing = True

        def gradient_checkpointing_disable(self):
            self.gradient_checkpointing = False

    tokenizer = SimpleNamespace(eos_token_id=0, pad_token_id=0, all_special_ids=[0],
                                encode=lambda text, **kw: [int(token) for token in text],
                                decode=lambda ids, **kw: "".join(map(str, ids)))
    monkeypatch.setattr(mu0, "AutoTokenizer", SimpleNamespace(from_pretrained=lambda repo: tokenizer))
    monkeypatch.setattr(mu0, "AutoModelForCausalLM", SimpleNamespace(from_pretrained=lambda *a, **kw: TinyModel(TINY)))
    monkeypatch.setattr(mu0.controls, "_trim_ram", lambda: None)
    ex = SimpleNamespace(prompt="12", answer="34", meta={"choices": ["34", "56"], "answer_index": 0})

    def suite(name):
        task = SimpleNamespace(name=name, train=[ex], test=[ex], score_fn=lambda *args: 1.)
        return SimpleNamespace(tasks=[task])

    monkeypatch.setattr(mu0, "load_suite_heterogeneous", lambda **kw: suite("FOMC"))
    monkeypatch.setattr(mu0, "load_suite_compositional", lambda **kw: suite("comp_arith"))
    anchors = dict.fromkeys(["arc_easy", "piqa", "sciq"], [ex])
    anchors["lambada_openai"] = [SimpleNamespace(prompt="", answer="87654")]
    monkeypatch.setattr(mu0, "load_general_anchors", lambda **kw: anchors)
    args = mu0.parse_args(["--device", "cpu", "--seeds", "2", "--steps", "1", "--out-dir", str(tmp_path),
                          "--lr-config", str(posttrain_sweep / "{arch}/lr_config_{arch}.json")])
    mu0.run_arch(args, "smollm2-360m")
    path = tmp_path / "smollm2-360m/smollm2-360m_viveka_mu0_fixed_s2.json"
    rec = json.loads(path.read_text())
    assert rec["refresh_count"] == 1 and rec["mu"] == 0
    assert rec["theory_probes"][-1]["step"] == rec["independent_f0_probe"]["step"] == 1
    assert rec["tail_kl_bins"]["step"] == 1 and "R_ratio" in rec["step_orthogonal_decomp"]
    assert rec["optimizer_memory_bytes"]["cpu_state_bytes"] > 0


def test_live_batches_respects_token_budget():
    from viveka.viveka import _live_batches

    # Four 512-token sequences with a 512-token probe budget must stream 1 row at a time
    # so live-stream boundary refreshes match self-probe peak activation VRAM.
    ids = torch.arange(4 * 512, dtype=torch.long).reshape(4, 512)
    chunks = list(_live_batches(ids, batch_rows=4, max_tokens=2048, pad_id=None, token_budget=512))
    assert [tuple(c.shape) for c in chunks] == [(1, 512)] * 4
    # Short 128-token sequences still pack up to batch_rows=4 (4 * 128 = 512).
    short = torch.arange(4 * 128, dtype=torch.long).reshape(4, 128)
    packed = list(_live_batches(short, batch_rows=4, max_tokens=512, pad_id=None, token_budget=512))
    assert [tuple(c.shape) for c in packed] == [(4, 128)]


def test_basis_handles_silent_nan_eigh_and_zero_gram(monkeypatch):
    from viveka.viveka import _basis

    # Zero Gram returns an orthonormal basis with zero eigenvalues (even if eigh fails)
    q0, e0 = _basis(torch.zeros(4, 4))
    assert torch.allclose(q0.T @ q0, torch.eye(4)) and torch.allclose(e0, torch.zeros(4))

    # Silent NaN from FP32 eigh must fall back to FP64 shifted eigh cleanly
    real_eigh = torch.linalg.eigh

    def flaky_eigh(mat):
        if mat.dtype == torch.float32:
            return torch.full((mat.shape[0],), float("nan")), torch.eye(mat.shape[0])
        return real_eigh(mat)

    monkeypatch.setattr(torch.linalg, "eigh", flaky_eigh)
    x = torch.tensor([[1.0, 2.0, 0.0, 0.0]], dtype=torch.float32)
    cov = x.T @ x * 1e-5
    q, eig = _basis(cov)
    assert torch.isfinite(q).all() and torch.isfinite(eig).all()
    assert abs(eig[0].item() - 5e-5) < 1e-7 and eig[1:].max().item() < 1e-9
