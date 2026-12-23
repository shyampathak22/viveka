import copy
import json
import math
import sys
from collections import Counter
from itertools import chain
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from viveka.data_mix import (
    DOMAIN_MIX_SPEC, MixedTokenDataset, SingleDomainTokenDataset,
    make_synthetic_domain_shards, prepare_domain_mix_shards,
)
from viveka.model_mup import ModernTransformer, MuPConfig
from viveka.sweeps import (
    build_optimizer, log_lr_grid, make_cosine_scheduler, match_learning_frontier, select_best_lr,
)
from viveka.trainer import evaluate_generation_task, run_continual_sequence, run_pretrain_loop
from viveka.viveka import Viveka


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    threads = torch.get_num_threads()
    with torch.random.fork_rng(devices=[]):
        torch.set_num_threads(1)
        try:
            yield
        finally:
            torch.set_num_threads(threads)


class Alphabet:
    eos_token_id = pad_token_id = 0
    all_special_ids = [0]
    letters = "abcdefgé"

    def encode(self, text, add_special_tokens=False):
        return [self.letters.index(c) + 1 for c in text]

    def decode(self, ids, **kwargs):
        return "".join(self.letters[(i - 1) % len(self.letters)] for i in ids if i)


def tiny():
    return ModernTransformer(MuPConfig(vocab_size=16, d_model=8, base_d_model=4,
                                       d_head=4, base_d_head=4, n_layers=1, d_ff=12,
                                       readout_zero_init=False))


def probe_kwargs():
    return dict(probe_rows=2, probe_len=3, probe_ctx_len=2, probe_batch_size=2, refresh_geo_tol=1e-10)


def test_sweep_and_schedule():
    assert log_lr_grid(1e-5, 1e-2) == [1e-5, 3.16e-5, 1e-4, 3.16e-4, 1e-3, 3.16e-3, 1e-2]
    model = tiny()
    opt = build_optimizer("adamw", model, lr=.01, aux_lr_ratio=.25, mup=True)
    schedule = make_cosine_scheduler(opt, 7, warmup_steps=3, min_lr_ratio=.05)
    rates = []
    for _ in range(7):
        lrs = {g["kind"]: g["lr"] for g in opt.param_groups}
        assert lrs["hidden_2d"] / lrs["embed"] == pytest.approx(1 / (model.config.width_mult * .25))
        rates.append(lrs["embed"])
        opt.step()
        schedule.step()
    assert rates[0] < rates[1] < rates[2] > rates[3] > rates[-1]
    assert rates[-1] == pytest.approx(.01 * .25 * .05)
    records = [dict(lr=1e-3, val_bpb=9), dict(lr=1e-3, val_bpb=1), dict(lr=1e-4, val_bpb=4)]
    assert select_best_lr(records) == 1e-4
    with pytest.raises(ValueError, match="calibration"):
        select_best_lr([dict(lr=1e-3, val_bpb=1, split="test")])
    points = [dict(acc=.7, kl=.01), dict(acc=.9, kl=.05)]
    assert match_learning_frontier(points, "acc", .8, "kl") == pytest.approx(.03)
    with pytest.raises(ValueError, match="outside"):
        match_learning_frontier(points, "acc", 1., "kl")


@pytest.mark.parametrize("mup", [False, True])
@pytest.mark.parametrize("name", ["adamw", "muon", "soap", "anchor", "viveka"])
def test_optimizers_cover_all_groups(name, mup):
    model = tiny()
    opt = build_optimizer(name, model, lr=.012, aux_lr_ratio=.25, weight_decay=.2, mup=mup)
    params = [id(p) for group in opt.param_groups for p in group["params"]]
    assert sorted(params) == sorted(id(p) for p in model.parameters() if p.requires_grad)
    for group in opt.param_groups:
        if any(p.ndim == 1 for p in group["params"]):
            assert group["weight_decay"] == 0
        else:
            assert group["weight_decay"] > 0
        if group["kind"] == "hidden_2d":
            expected = .012 if name == "muon" else .012 / model.config.width_mult
        else:
            expected = .012 if group["kind"] == "matrix" else .003
        assert group["lr"] == pytest.approx(expected)


def test_offline_mix_is_budgeted_and_reproducible(tmp_path):
    make_synthetic_domain_shards(tmp_path, train_tokens=8000, val_tokens_per_domain=17, seq_len=4, seed=17)
    mix = MixedTokenDataset(tmp_path)
    proportions = Counter(mix.domain_at(i) for i in range(len(mix)))
    assert len(mix) == 2000
    for domain, spec in DOMAIN_MIX_SPEC.items():
        assert proportions[domain] / len(mix) == pytest.approx(spec["weight"])
    assert np.array_equal(mix.domain_ids, MixedTokenDataset(tmp_path).domain_ids)
    assert not np.array_equal(mix.domain_ids, MixedTokenDataset(tmp_path, seed=33).domain_ids)
    subset = MixedTokenDataset(tmp_path, weights={"bio": 1, "math": 1}, num_samples=120)
    assert Counter(subset.domain_at(i) for i in range(len(subset))) == {"bio": 60, "math": 60}
    for domain in DOMAIN_MIX_SPEC:
        val = SingleDomainTokenDataset(tmp_path, domain, split="val")
        scored = torch.cat([row["labels"][row["labels"] != -100] for row in val])
        np.testing.assert_array_equal(scored, val.tokens)
        assert val.meta == {"total_tokens": 17, "total_utf8_bytes": 16}


def test_stream_discards_validation_document_suffix(tmp_path, monkeypatch):
    tok = Alphabet()
    calls = []

    def load_dataset(dataset, config, *, split, streaming):
        calls.append((dataset, config, split, streaming))
        field = next(s["field"] for s in DOMAIN_MIX_SPEC.values() if s["dataset"] == dataset)
        return ({field: text} for text in ["a", "éégggg", "bc", "def"] * 8)

    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=load_dataset))
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda _: tok)))
    prepare_domain_mix_shards(tmp_path, train_tokens=20, val_tokens_per_domain=4, seq_len=3)
    for domain, spec in DOMAIN_MIX_SPEC.items():
        assert (spec["dataset"], spec["config"], "train", True) in calls
        val = SingleDomainTokenDataset(tmp_path, domain, split="val")
        assert val.tokens.dtype == np.uint32
        assert val.tokens.tolist() == [1, 0, 8, 8]
        assert val.meta == {"total_utf8_bytes": 5, "total_tokens": 4}
        train = np.load(tmp_path / f"train_{domain}.npy")
        assert train[:2].tolist() == [2, 3]


def test_left_padded_greedy_transformers_path():
    model, tok = tiny(), Alphabet()
    examples = [dict(prompt="a", answer="b", meta={"id": 1}), dict(prompt="cde", answer="b", meta={"id": 2})]

    def generate(input_ids, attention_mask, **kwargs):
        assert kwargs == dict(do_sample=False, use_cache=True, pad_token_id=0, eos_token_id=0, max_new_tokens=2)
        assert input_ids.tolist() == [[0, 0, 1], [3, 4, 5]]
        assert attention_mask.tolist() == [[0, 0, 1], [1, 1, 1]]
        return torch.cat([input_ids, torch.tensor([[2, 0], [1, 0]])], 1)

    model.generate = generate
    result = evaluate_generation_task(model, tok, examples, lambda p, a, m: float(p == a and m["id"] == 1),
                                      max_new_tokens=2)
    assert result == dict(score=.5, per_item=[1., 0.], n=2)
    assert model.training


def test_continual_real_probes_and_matrix(tmp_path):
    tok = Alphabet()
    tasks = []
    for i, char in enumerate("abc"):
        examples = [SimpleNamespace(prompt=p, answer=char, meta=dict(i=i)) for p in ("de", "f")]
        tasks.append(SimpleNamespace(name=char, train=examples, eval=examples,
                                     score_fn=lambda pred, answer, meta: pred == answer))
    result = run_continual_sequence(
        tiny, tok, SimpleNamespace(tasks=tasks, compositional_thread=[0]), opt_name="viveka",
        lr=.02, opt_kwargs=probe_kwargs(), steps_per_task=2, batch_size=2, grad_accum=1,
        max_seq_len=8, max_new_tokens=2, device="cpu", seed=31, bf16=False,
        eval_anchor_batches=[torch.tensor([[1, 2, 3, 4]])],
        collect_theory_probes=True, collect_fisher_snapshots=True, snapshot_top_k=2,
        result_path=tmp_path / "continual.json",
    )
    assert json.loads((tmp_path / "continual.json").read_text()) == result
    r = np.array(result["R"])
    assert r.shape == (4, 3)
    assert result["OP"] == pytest.approx(r[-1].mean())
    assert result["BWT"] == pytest.approx(np.mean([r[-1, 0] - r[1, 0], r[-1, 1] - r[2, 1]]))
    assert result["FWT"] == pytest.approx(np.mean([r[1, 1] - r[0, 1], r[2, 2] - r[0, 2]]))
    assert np.array(result["bpb_matrix"]).shape == (4, 3)
    assert np.isfinite(result["bpb_matrix"]).all()
    assert result["base_kl"][0] == 0.
    assert result["base_kl"][-1] > 0
    for stage in result["stages"]:
        for probe in stage["theory_probes"]:
            assert probe["R_step"] > 0
            assert math.isfinite(probe["cov_pi"]) and math.isfinite(probe["weighted_spearman"])
            assert any(layer.get("basis_leakage") for layer in probe["layers"].values())
    assert len(result["fisher_snapshots"]) == 4
    assert result["circuit_reclamation"]["1"]["task_idx"] == 1


@pytest.mark.parametrize("boundary_refresh", ["self_probe", "live_stream"])
def test_continual_boundary_refresh_and_cohorts(boundary_refresh, monkeypatch):
    tok = Alphabet()
    tasks = []
    for char in "ab":
        examples = [dict(prompt=p, answer=char) for p in ("de", "f")]
        tasks.append(dict(name=char, train=examples, eval=examples, max_new_tokens=1,
                          score_fn=lambda pred, answer, meta: pred == answer))
    anchors = {"tiny": [dict(prompt="d", meta=dict(choices=["a", "b"], answer_index=0))]}

    live_calls = []
    refresh_from_batches = Viveka.refresh_from_batches

    def observe_stream(opt, batches, *, generator, beta, max_tokens):
        batch = next(batches)
        # The last non-EOS token belongs to the current task, even with padding.
        idx = batch["attention_mask"].sum(1) - 2
        answers = batch["input_ids"][torch.arange(len(idx)), idx].tolist()
        live_calls.append((generator.initial_seed(), beta, max_tokens, answers))
        return refresh_from_batches(opt, chain([batch], batches), generator=generator, beta=beta, max_tokens=max_tokens)

    monkeypatch.setattr(Viveka, "refresh_from_batches", observe_stream)
    result = run_continual_sequence(
        tiny, tok, tasks, opt_name="viveka", lr=.05, opt_kwargs=dict(probe_kwargs(), refresh_geo_tol=100., mu=1.),
        steps_per_task=4, batch_size=2, grad_accum=1, device="cpu", seed=31, bf16=False,
        boundary_refresh=boundary_refresh, boundary_beta=.25, boundary_max_tokens=5,
        collect_fisher_snapshots=True, snapshot_top_k=2, compositional_thread=[0, 1], eval_mc_anchors=anchors,
    )
    expected = [(3101, .25, 5, [1, 1]), (3102, .25, 5, [2, 2])] if boundary_refresh == "live_stream" else []
    assert live_calls == expected
    assert result["total_refreshes"] == 3
    assert [stage["refresh_count"] for stage in result["stages"]] == [1, 1]
    snapshots = result["fisher_snapshots"]
    assert [{layer["n_refreshes"] for layer in snap.values()} for snap in snapshots] == [{1}, {2}, {3}]
    for task_idx in ("1", "2"):
        rec = result["circuit_reclamation"][task_idx]
        selected = sum(layer["n_selected"] for layer in rec["layers"].values())
        assert selected == sum(rec["counts"].values()) > 0
        for layer in rec["layers"].values():
            assert layer["n_selected"] == layer["retained"] + layer["reclaimed"] + layer["re_sensitized"]
            if layer["n_selected"]:
                assert len(layer["mean_trajectory"]) == len(snapshots)
                assert np.isfinite(layer["mean_trajectory"]).all()

    cohorts = result["cohorts"]
    n = len(tasks)
    assert cohorts["n_items"] == 4 and cohorts["anchor_items"] == 1
    assert cohorts["anchor_gained"] - cohorts["anchor_lost"] == cohorts["anchor_net_delta"]
    assert cohorts["bwt"] == result["BWT"]
    assert cohorts["after_mean"] == np.diag(np.array(result["R"])[1:]).mean()
    assert result["OP"] == cohorts["OP"] == cohorts["after_mean"] + (n - 1) / n * cohorts["bwt"]


def test_continual_invalid_boundary_refresh():
    with pytest.raises(ValueError, match="boundary_refresh"):
        run_continual_sequence(tiny, Alphabet(), [], opt_name="viveka", lr=.01, boundary_refresh="invalid")


@pytest.mark.parametrize("override", [None, 7])
def test_continual_generation_budgets(override):
    budgets = []

    def generate(input_ids, max_new_tokens, **kwargs):
        budgets.append(max_new_tokens)
        return torch.cat([input_ids, torch.zeros_like(input_ids[:, :1])], dim=1)

    model = tiny()
    model.generate = generate
    examples = [dict(prompt="a", answer="b")]
    tasks = [dict(name=str(n), train=examples, eval=examples, score_fn=lambda p, a, m: p == a, max_new_tokens=n)
             for n in (24, 128)]
    run_continual_sequence(lambda: model, Alphabet(), tasks, opt_name="adamw", lr=.01, steps_per_task=1,
                           batch_size=1, grad_accum=1, bf16=False, device="cpu", max_new_tokens=override)
    assert budgets == ([24, 128] if override is None else [override, override]) * 3


def test_cached_reference_resolves_near_base_drift():
    torch.manual_seed(183)
    model = tiny()
    x = torch.tensor([[1, 4, 2, 3], [2, 5, 6, 7]])
    with torch.no_grad():
        cached = model(x[:, :-1]).logits.double().log_softmax(-1)
    examples = [dict(prompt="a", answer="b", meta={})]
    task = dict(name="tiny", train=examples, eval=examples, score_fn=lambda p, a, m: p == a)
    result = run_continual_sequence(lambda: model, Alphabet(), [task], opt_name="adamw", lr=2e-5,
                                    steps_per_task=1, batch_size=1, grad_accum=1, bf16=False,
                                    max_new_tokens=1, eval_anchor_batches=[x], ref_logprobs=cached)
    with torch.no_grad():
        current = model(x[:, :-1]).logits.double().log_softmax(-1)
        expected = (cached.exp() * (cached - current)).sum().item() / 6
    assert 0 < expected < 1e-6
    assert result["base_kl"][0] == 0
    assert result["base_kl"][1] == pytest.approx(expected, rel=.001, abs=1e-14)


@pytest.mark.parametrize("name", ["adamw", "muon", "soap", "viveka"])
def test_pretrain_exact_scored_bytes_and_full_kl(name, tmp_path):
    torch.manual_seed(41)
    model = tiny()
    ref = copy.deepcopy(model).eval().requires_grad_(False)
    kwargs = probe_kwargs() if name == "viveka" else {}
    opt = build_optimizer(name, model, lr=.02, mup=True, **kwargs)
    make_synthetic_domain_shards(tmp_path, train_tokens=160, val_tokens_per_domain=7, seq_len=4, vocab_size=16)
    vals = {d: SingleDomainTokenDataset(tmp_path, d, split="val") for d in DOMAIN_MIX_SPEC}
    result = run_pretrain_loop(model, opt, MixedTokenDataset(tmp_path), vals, total_steps=2, batch_size=2,
                               grad_accum=2, eval_every=2, warmup_steps=1, bf16=False, ref_model=ref)
    json.dumps(result, allow_nan=False)
    final = result["history"][-1]
    nats = nbytes = 0
    for domain, dataset in vals.items():
        m = final["per_domain"][domain]
        assert m["total_tokens"] == 7
        assert m["bpb"] == pytest.approx(m["total_nats"] / (math.log(2) * dataset.meta["total_utf8_bytes"]))
        with torch.no_grad():
            exact = 0.
            for row in dataset:
                x = row["input_ids"][row["attention_mask"]][None, :-1]
                lp = torch.log_softmax(ref(x).logits.double(), -1)
                cur = torch.log_softmax(model(x).logits.double(), -1)
                exact += (lp.exp() * (lp - cur)).sum().item()
        assert m["kl"] == pytest.approx(exact / 7, abs=2e-7)
        assert m["kl"] >= 0
        nats += m["total_nats"]
        nbytes += m["total_utf8_bytes"]
    assert final["overall_bpb"] == pytest.approx(nats / (nbytes * math.log(2)))
    assert result["throughput_tok_s"] > 0 and result["peak_gpu_vram_bytes"] == 0
    assert (result["refresh_count"] > 0) == (name == "viveka")
    assert (result["probe_wall_time_s"] > 0) == (name == "viveka")
