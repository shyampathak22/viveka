import json
import math
from dataclasses import asdict
from types import SimpleNamespace

import pytest
import torch
from torch.utils.data import DataLoader

from scripts import run_option_b1_continual_pretrain as b1
from scripts import run_option_b2_flop_scaling as b2
from scripts import run_pretrain_audit as audit
from viveka.data_mix import DOMAIN_MIX_SPEC, SingleDomainTokenDataset, make_synthetic_domain_shards
from viveka.model_mup import LADDER_PRESETS, ModernTransformer, MuPConfig, target_linear_modules
from viveka.trainer import run_pretrain_loop


TINY = MuPConfig(vocab_size=32, d_model=64, n_layers=2, base_d_model=32, d_head=16, base_d_head=16)
RATES = {"adamw": (.001, .01), "muon": (.1, .01), "soap": (.003, .01), "viveka": (.003, .01)}


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    threads = torch.get_num_threads()
    with torch.random.fork_rng(devices=[]):
        torch.set_num_threads(1)
        try:
            yield
        finally:
            torch.set_num_threads(threads)


@pytest.fixture
def tiny(tmp_path, monkeypatch):
    data, out, lock = tmp_path / "data", tmp_path / "results", tmp_path / "lock.json"
    make_synthetic_domain_shards(data, train_tokens=2048, val_tokens_per_domain=43, seq_len=8, vocab_size=32)
    monkeypatch.setitem(LADDER_PRESETS, "scale_50m", TINY)
    lock.write_text(json.dumps({name: dict(hidden_lr=h, aux_lr=a, aux_lr_ratio=a/h)
                                for name, (h, a) in RATES.items()}))
    argv = ["--device", "cpu", "--data-dir", str(data), "--out-dir", str(out), "--lr-lock", str(lock),
            "--seq-len", "8", "--batch-size", "2", "--grad-accum", "1"]
    return data, out, argv


def test_protocol_defaults_and_grid():
    args = b1.parse_args([])
    assert (args.phase1_tokens, args.eval_every_tokens, args.phase2_tokens) == (10**9, 10**8, 10**8)
    assert args.seeds == [0] and args.bases == args.optimizers == list(b2.OPTIMIZERS)
    grid = list(b1._shift_grid(args))
    assert len(grid) == len({key for key, *_ in grid}) == 15
    for _, name, mu, pair in grid:
        h, a = pair["hidden_lr"], pair["aux_lr"]
        if name == "viveka":
            assert mu in (1., 3., 10.) and (h, a) in ((.0003, .001), (.001, .003))
        elif name == "muon":
            assert (h, a) in ((.003, .001), (.01, .001), (.03, .003))
        else:
            assert (h, a) in ((.0001, .0003), (.0003, .001), (.001, .003))
    args = b2.parse_args(["--device", "cpu"])
    assert args.seeds == [0, 1, 2] and args.optimizers[-1] == "viveka_mu0"
    for preset, bs in zip(args.presets, (8, 4, 2), strict=True):
        for name in ("viveka", "soap"):
            cfg = b2._config(args, preset, 0, name, b2.BUDGETS[preset], dict(hidden_lr=.003, aux_lr=.01))
            assert cfg["batch_size"] == bs and bs * cfg["grad_accum"] * cfg["seq_len"] == 32768
            assert cfg["model"]["gradient_checkpointing"] == (bs == 2)
            assert cfg["opt_kwargs"]["park_basis_on_cpu"] == (bs == 2)


def _check_groups(rec, h, a):
    cfg, groups = rec["config"], rec["groups"]
    assert (cfg["hidden_lr"], cfg["aux_lr"]) == (h, a)
    assert cfg["independent_wd"] and set(groups) == {"hidden_2d", "embed", "readout", "norm"}
    for kind, group in groups.items():
        peak = h if kind == "hidden_2d" else a
        scale = TINY.width_mult if kind == "hidden_2d" and cfg["optimizer"] != "muon" else 1.
        assert group["lr"] == pytest.approx(peak / scale)
        assert group["lr"] * group["weight_decay"] == pytest.approx(0. if kind == "norm" else peak * .1)
        if cfg["optimizer"] == "viveka":
            ungated = cfg["ungated_aux"] and kind != "hidden_2d"
            assert group["mu"] == (0. if ungated else cfg["opt_kwargs"]["mu"])


def test_exact_intervals_and_no_bio_leakage(tiny):
    data, _, _ = tiny
    mix = audit._BudgetMix(data, 7, 8, 137, 4)
    assert set(mix.mix.domains) == {"web", "code", "math", "books"}
    assert all(mix.mix.domain_at(i) != "bio" for i in mix.indices)
    bio = SingleDomainTokenDataset(data, "bio", 8, split="train")
    val = SingleDomainTokenDataset(data, "bio", 8, split="val")
    assert bio.tokens.filename != val.tokens.filename
    for source in (mix, bio):
        ds, due = b1._intervals(source, [35, 70, 105, 137], 4)
        labels = []
        for step, batch in enumerate(DataLoader(ds, batch_size=4), 1):
            y = batch["labels"]
            labels.extend(y[y != -100].tolist())
            if step in due:
                assert len(labels) == due[step]
        original = torch.cat([source[i]["input_ids"][1:] for i in range(18)])
        assert labels == original[:137].tolist()


def test_phase1_and_paired_bio_shift(tiny, monkeypatch):
    data, out, argv = tiny
    argv += ["--optimizers", "viveka", "--bases", "viveka", "--phase1-tokens", "83",
             "--phase2-tokens", "63", "--eval-every-tokens", "31", "--sequences-per-domain", "5",
             "--viveka-mus", "1"]
    b1.main([*argv, "--stage", "phase1"])
    base = json.loads((out / "phase1_viveka_s0.json").read_text())
    _check_groups(base, *RATES["viveka"])
    assert base["config"]["ungated_aux"] and "bio" not in base["config"]["train_weights"]
    assert [r["train_tokens"] for r in base["history"]] == [31, 62, 83]
    for row in base["history"]:
        assert row["estimated_train_flops"] == 6 * base["n_non_embed_params"] * (
            row["train_tokens"] + row["n_refreshes"] * 8 * 8)
    matrix = torch.tensor(base["cross_domain_interference"]["I"])
    assert matrix.shape == (5, 5) and matrix.isfinite().all() and torch.equal(matrix, matrix.T)
    assert len(base["mech_interp"]["layers"]) == 2 and "bio" not in base["mech_interp"]["trained_domains"]
    state = torch.load(out / "bases/viveka_s0.pt", weights_only=True, map_location="cpu")
    assert all(t.dtype == torch.float32 for t in state.values())
    frozen = ModernTransformer(TINY).eval()
    frozen.load_state_dict(state)

    # Independent dense, unchunked KL oracle on the old shards, including their partial rows.
    original = b2._evaluate
    checked = []

    @torch.no_grad()
    def verify(model, val, batch_size, device, ref_model):
        metrics = original(model, val, batch_size, device, ref_model)
        assert not ref_model.training and not any(p.requires_grad for p in ref_model.parameters())
        if not checked and metrics["per_domain"]["web"]["kl"] > 0:
            for domain in audit.BASE_WEIGHTS:
                batch = next(iter(DataLoader(val[domain], batch_size=len(val[domain]))))
                x, use = batch["input_ids"][:, :-1], batch["labels"][:, 1:] != -100
                lp = frozen(x).logits[use].double().log_softmax(-1)
                lq = model(x).logits[use].double().log_softmax(-1)
                expected = (lp.exp() * (lp - lq)).sum(-1).mean().item()
                assert metrics["per_domain"][domain]["kl"] == pytest.approx(expected, abs=2e-7)
                checked.append(domain)
        return metrics

    monkeypatch.setattr(b2, "_evaluate", verify)
    for name in ("adamw", "viveka"):  # disjoint workers must merge their summaries
        b1.main([*argv, "--stage", "phase2", "--shift-optimizers", name])
    assert set(checked) == set(audit.BASE_WEIGHTS)
    runs = [json.loads(p.read_text()) for p in out.glob("phase2_from_*.json")]
    assert len(runs) == 5
    for rec in runs:
        cfg = rec["config"]
        assert cfg["train_weights"] == {"bio": 1.} and cfg["checkpoint_sha256"] == base["checkpoint_sha256"]
        _check_groups(rec, cfg["hidden_lr"], cfg["aux_lr"])
        if cfg["optimizer"] == "viveka":
            assert all(g["mu"] == 1. for g in rec["groups"].values())
            extra = cfg["opt_kwargs"]
            assert extra["scale_mode"] == "median" and extra["v_floor"] == .1 and extra["transport_v"]
            assert extra["refresh_geo_tol"] == extra["tau_mem"] == .05
        history = rec["history"]
        assert [r["train_tokens"] for r in history] == [0, 16, 32, 48, 63]
        assert history[0]["wall_s"] == history[0]["old_4domain_kl"] == 0
        assert history[0]["overall_bpb"] == base["overall_bpb"]
        assert history[-1]["old_4domain_kl"] > 0 and rec["optimizer_memory_bytes"]["cpu_state_bytes"] > 0
        for r in history:
            domains = r["per_domain"]
            assert r["old_4domain_kl"] == pytest.approx(sum(domains[d]["kl"] for d in audit.BASE_WEIGHTS) / 4)
            assert r["old_4domain_bpb"] == pytest.approx(sum(domains[d]["bpb"] for d in audit.BASE_WEIGHTS) / 4)
            assert r["bio_bpb"] == domains["bio"]["bpb"]
            assert r["overall_5domain_bpb"] == pytest.approx(
                sum(m["total_nats"] for m in domains.values()) /
                (math.log(2) * sum(m["total_utf8_bytes"] for m in domains.values())))
    summary = json.loads((out / "summary_phase2.json").read_text())
    assert len(summary["phase2_from_base"]["viveka"]) == 5
    matches = summary["matched_at_shift_bpb"]["viveka"]
    assert len(matches) == 2 and all("adamw" in m for m in matches.values())
    monkeypatch.setattr(b2, "_fit", lambda *a, **kw: pytest.fail("retrained completed run"))
    b1.main([*argv, "--stage", "all", "--shift-optimizers", "adamw", "viveka"])


def test_matched_pareto_excludes_other_seeds_and_outside_range():
    def point(seed, x, y):
        return dict(config=dict(seed=seed), shift_bpb=x, **dict.fromkeys(b1.COSTS, y))

    targets = [point(0, 1.5, .2), point(1, 1.5, .3)]
    curve = [point(0, 1., .6), point(0, 2., .2), point(1, 2., .9)]
    result = b1.matched_costs(targets, curve)
    assert result["outside_range_seeds"] == [1]
    assert result["pairs"][0]["interpolated"]
    assert result["baseline_minus_viveka"]["old_4domain_kl"]["mean"] == pytest.approx(.2)


def test_checkpoint_timing_and_update_equivalence(tiny, monkeypatch):
    data, out, argv = tiny
    args = b2.parse_args([*argv, "--optimizers", "adamw", "--tokens", "77"])
    cfg = b2._config(args, "scale_50m", 0, "adamw", 77, b2._locked_rates(args)["adamw"])
    train, val = audit._BudgetMix(data, 0, 8, 77, 2), b2._validation(args)
    torch.manual_seed(0)
    model = ModernTransformer(TINY)
    opt, _ = audit._optimizer(model, cfg)
    expected = run_pretrain_loop(model, opt, train, val, total_steps=5, batch_size=2,
                                 warmup_steps=1, eval_every=5, bf16=False, device="cpu")

    clock = 0
    evaluate, update = b2._evaluate, b2._Updates.step
    path = out / "scale_50m/adamw_s0.json"

    def slow_eval(*a, **kw):
        nonlocal clock
        clock += 1000
        if path.exists():
            progress = json.loads(path.read_text())
            assert progress["status"] == "running" and progress["history"]
        return evaluate(*a, **kw)

    def timed_update(*a, **kw):
        nonlocal clock
        clock += 2
        return update(*a, **kw)

    monkeypatch.setattr(b2, "time", SimpleNamespace(perf_counter=lambda: clock))
    monkeypatch.setattr(b2, "_evaluate", slow_eval)
    monkeypatch.setattr(b2._Updates, "step", timed_update)
    b2._run(path, cfg, train, val, torch.device("cpu"))
    rec = json.loads(path.read_text())
    assert [r["wall_s"] for r in rec["history"]] == [2, 4, 6, 8, 10]
    assert rec["overall_bpb"] == expected["history"][-1]["overall_bpb"]
    assert rec["train_token_nll"] == expected["train_token_nll"]


@pytest.mark.parametrize("axis", ["total_flops", "wall_s"])
def test_comparisons_use_common_support_and_paired_seeds(axis):
    def curve(start, end):
        return dict(history=[{axis: start, "overall_bpb": 3.}, {axis: end, "overall_bpb": 1.}])

    runs = {"muon": {0: curve(1, 5), 1: curve(1, 2)}, "soap": {0: curve(2, 6)}}
    matched = b2._matched(runs, axis)
    assert matched["seeds"] == [0]
    assert [p[axis] for p in matched["points"]] == [2., 2.75, 3.5, 4.25, 5.]
    assert matched["points"][0]["overall_bpb"]["muon"]["mean"] == 2.5
    runs["soap"][0] = curve(6, 8)
    assert b2._matched(runs, axis)["points"] == []


def test_scaling_costs_history_memory_and_resume(tiny, monkeypatch):
    _, out, argv = tiny
    argv += ["--presets", "scale_50m", "--tokens", "157", "--seeds", "0", "1"]
    b2.main(argv)
    model = ModernTransformer(TINY)
    n = sum(p.numel() for p in model.parameters()) - model.embed_tokens.weight.numel()
    shapes = [m.weight.shape for _, m in target_linear_modules(model)]
    qr = sum(4 * (m**3 + k**3) for m, k in shapes)
    ns = 5 * sum(2 * m * k * min(m, k) for m, k in shapes)
    records = [json.loads(p.read_text()) for p in (out / "scale_50m").glob("*.json")]
    assert len(records) == 10
    for rec in records:
        cfg, history = rec["config"], rec["history"]
        name = cfg["optimizer"]
        _check_groups(rec, *RATES[name])
        assert cfg["model"] == asdict(TINY) and rec["n_non_embed_params"] == n
        assert [r["train_tokens"] for r in history] == [32, 64, 96, 128, 157]
        assert all(a["wall_s"] < b["wall_s"] for a, b in zip(history, history[1:]))
        if name == "viveka":
            extra = cfg["opt_kwargs"]
            assert extra["mu"] == (0. if cfg["condition"] == "viveka_mu0" else .002)
            assert extra["probe_amp"] == "fp32" and extra["scale_mode"] == "median"
            assert extra["transport_v"] and extra["refresh_geo_tol"] == .15 and cfg["ungated_aux"]
        for r in history:
            assert set(r["per_domain_bpb"]) == set(DOMAIN_MIX_SPEC)
            assert r["ppl"] == pytest.approx(math.exp(r["token_nll"]))
            assert r["forward_backward_flops"] == 6 * n * r["train_tokens"]
            assert r["total_flops"] == r["forward_backward_flops"] + r["optimizer_flops"]
            assert r["optimizer_flops"] == r["probe_flops"] + r["qr_flops"] + r["ns_flops"]
            if name == "viveka":
                assert r["probe_flops"] == 6 * n * 64 * r["n_refreshes"] > 0
                assert r["qr_flops"] == qr * r["n_refreshes"] > 0
            elif name == "soap":
                assert r["optimizer_flops"] == qr * (1 + r["step"] // 10) > 0
            elif name == "muon":
                assert r["optimizer_flops"] == ns * r["step"] > 0
            else:
                assert r["optimizer_flops"] == 0
            mem = r["optimizer_memory_bytes"]
            assert mem["gpu_state_bytes"] == r["peak_gpu_vram_gb"] == 0
            assert mem["cpu_state_bytes"] == mem["total_state_bytes"] > 0
            assert sum(v["cpu"] for v in mem["by_key_bytes"].values()) == mem["total_state_bytes"]
    summary = json.loads((out / "summary_scale_50m.json").read_text())
    stats = summary["conditions"]["viveka"]["overall_bpb"]
    assert stats["n"] == 2 and stats["ci_high"] - stats["mean"] == pytest.approx(12.706204736 * stats["sem"])
    assert summary["matched_flops"]["seeds"] == summary["matched_wall_s"]["seeds"] == [0, 1]
    for point in summary["matched_flops"]["points"]:
        assert all(r["history"][0]["total_flops"] <= point["total_flops"] <= r["total_flops"] for r in records)
    monkeypatch.setattr(b2, "_fit", lambda *a, **kw: pytest.fail("retrained completed run"))
    b2.main(argv)
    with pytest.raises(ValueError, match="settings differ"):
        b2.main([*argv, "--tokens", "158"])
