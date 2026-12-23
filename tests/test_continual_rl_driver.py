"""CPU checks for the offline PrimeRL protocol, including real schema and DCP round trips."""

import json
import math
import os
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed.checkpoint as dcp
from transformers import AutoModelForCausalLM, Qwen3Config

from scripts.calibrate_rl_lrs import calibration_protocol, select_lrs
from scripts.run_continual_rl import (
    ARMS,
    CONFIG,
    PYTHON,
    ROOT,
    UPSTREAM,
    WORK,
    check_options,
    extract_prime_telemetry,
    load_boundary,
    load_lr_config,
    matrix_metrics,
    mc_metrics,
    read_toml,
    stage_config,
    verify_checkout,
)
from viveka.prime_rl_adapter import (
    CleanRLOptimConfig,
    HFViewPolicyAdapter,
    master_digest,
    rollout_contexts,
)
from viveka.rl_tasks import DOMAINS, MODEL_REV, prompt_hash, score, validate_splits


def test_continual_matrix():
    rows = [[.2, .2, .3], [.8, .4, .3], [.7, .7, .2], [.6, .65, .85]]
    metrics = matrix_metrics(rows)
    assert metrics["after_per_task"] == [.8, .7, .85]
    assert metrics["After"] == pytest.approx(2.35 / 3)
    assert metrics["OP"] == pytest.approx(.7)
    assert metrics["BWT"] == pytest.approx(-.125)
    assert metrics["FWT"] == pytest.approx(.05)
    with pytest.raises(ValueError):
        matrix_metrics(rows[1:])
    rows[2][2] = float("nan")
    with pytest.raises(ValueError, match="complete"):
        matrix_metrics(rows)


def test_single_domain_and_paired_mc():
    assert matrix_metrics([[.2], [.6]]) == {"After": .6, "after_per_task": [.6], "OP": .6}
    before = {"arc_easy": {"per_item": [1, 0]}, "piqa": {"per_item": [0, 1]}}
    after = {"piqa": {"per_item": [1, 1]}, "arc_easy": {"per_item": [0, 1]}}
    assert mc_metrics(before, after) == {"mc_avg": .75, "mc_lost": 1, "mc_gained": 2}
    after["piqa"]["per_item"].pop()
    with pytest.raises(ValueError):
        mc_metrics(before, after)


def test_extract_prime_telemetry(tmp_path):
    path = tmp_path / "monitors/file/metrics.jsonl"
    path.parent.mkdir(parents=True)
    events = [
        {"step": None, "perf/peak_memory": 99},
        {"step": 1, "train/agg/all/agent/reward/mean": .1},
        {"step": 2, "train/agg/all/agent/reward/mean": .25, "train/agg/effective/agent/reward/mean": .5,
         "staleness/rollout/max": 4, "staleness/rollout/mean": 2, "staleness/token/mean": 1.5,
         "staleness/token/masked": .05},
        {"step": 2, "optim/grad_norm": 1.1, "perf/peak_memory": 11.3},
        {"step": 2, "entropy/all/mean": 1.2, "ref_kl/all/mean": .07,
         "unmasked_mismatch_kl/mean": .01, "masked_mismatch_kl/mean": .03,
         "is_masked/mean": 0., "importance_ratio/all/mean": .99, "importance_ratio/accepted/mean": 1.,
         "importance_ratio/all/above_5/mean": .02, "importance_ratio/all/above_10/mean": .004},
    ]
    path.write_text("\n".join(map(json.dumps, events)))
    assert extract_prime_telemetry(tmp_path, 2, 2) == [
        dict(step=2, reward_mean=.25, entropy_mean=1.2, ref_kl=.07, grad_norm=1.1, peak_vram_gib=11.3,
             staleness_rollout_max=4, staleness_rollout_mean=2, staleness_token_mean=1.5, staleness_token_masked=.05,
             unmasked_mismatch_kl=.01, masked_mismatch_kl=.03, is_masked=0., importance_ratio_all_mean=.99,
             importance_ratio_accepted_mean=1., importance_ratio_above_5=.02, importance_ratio_above_10=.004)]
    with pytest.raises(ValueError, match="grad_norm"):
        extract_prime_telemetry(tmp_path)
    with pytest.raises(ValueError, match="step 3"):
        extract_prime_telemetry(tmp_path, 2, 3)


def test_option_a_and_lr_lock(tmp_path):
    p = read_toml(CONFIG / "protocol_option_a.toml")
    assert p["counts"] == dict(train=256, calibration=32, eval=64)
    assert p["domains"] == list(DOMAINS)
    assert (p["steps_per_task"], p["eval_samples"], p["anchor_examples"]) == (40, 4, 64)
    assert (p["group_size"], p["batch_size"], p["seq_len"], p["completion"]) == (8, 32, 512, 128)
    locked = select_lrs([
        dict(arm="viveka", lr=lr, mu=3., cal_reward=r, cal_lambada_kl=kl)
        for lr, r, kl in [(1e-6, .1, .001), (3e-6, .2, .2), (3e-5, .2, .1), (1e-5, .2, .1)]
    ] + [dict(arm="anchor", lr=3e-6, anchor_beta=2e5, cal_reward=.3, cal_lambada_kl=.1),
         dict(arm="adamw-kl", lr=1e-5, ref_kl_beta=.01, cal_reward=.2, cal_lambada_kl=.3),
         dict(arm="adamw-kl", lr=3e-6, ref_kl_beta=.08, cal_reward=.3, cal_lambada_kl=.2)])
    path = tmp_path / "lr_config_rl_cal.json"
    path.write_text(json.dumps(locked))
    p["lr_config"] = load_lr_config(path)
    manifest = dict(protocol=p, template=read_toml(CONFIG / "rl.toml"), model="test")

    def optim(arm):
        cfg = stage_config(manifest, {DOMAINS[0]: {}}, "hash", tmp_path, arm, 0, 0)
        return cfg["trainer"]["optim"]

    for arm in ("viveka", "viveka-rollout"):
        o = optim(arm)
        assert (o["lr"], o["mu"], o["scale_mode"], o["v_floor"], o["probe_amp"]) == (1e-5, 3., "median", .1, "bf16")
    assert optim("anchor")["anchor_beta"] == 2e5
    assert (optim("adamw-kl")["lr"], optim("adamw-kl")["ref_kl_beta"]) == (3e-6, .08)
    assert all("v_floor" not in optim(a) for a in ("adamw", "soap", "anchor"))
    path.write_text('{"viveka": {"lr": 1e-5, "mu": -1}}')
    with pytest.raises(ValueError, match="mu"):
        load_lr_config(path)


def test_calibration_does_not_open_gsm_test(monkeypatch):
    from viveka import rl_tasks

    def candidates(domain, root, cache, test):
        assert domain == "gsm8k" and not test
        for i in range(300):
            yield str(i), str(i), f"question {i}", str(i)

    monkeypatch.setattr(rl_tasks, "_candidates", candidates)
    p = calibration_protocol()
    rows = rl_tasks.make_splits("gsm8k", None, None, p["counts"], p["split_seed"], calibration_only=True)
    assert {k: len(v) for k, v in rows.items()} == {"train": 256, "calibration": 32}
    with pytest.raises(ValueError):
        validate_splits(rows)


def test_disjoint_manifest_even_for_different_ids():
    def row(i, prompt):
        return {"id": i, "key": str(i), "prompt": prompt, "prompt_hash": prompt_hash(prompt), "answer": "A"}

    a = {"train": [row(1, "Sort Å\n B")], "calibration": [row(2, "two")], "eval": [row(3, "three")]}
    assert validate_splits(a) == validate_splits(json.loads(json.dumps(a, sort_keys=True)))
    b = deepcopy(a)
    b["eval"][0]["answer"] = "B"
    assert validate_splits(a) != validate_splits(b)
    b["eval"] = [row(4, "  SORT A\u030a   b  ")]
    with pytest.raises(ValueError, match="overlapping prompt_hash"):
        validate_splits(b)
    b["eval"] = [row(5, "new instruction")]
    b["eval"][0]["key"] = "1"
    with pytest.raises(ValueError, match="overlapping key"):
        validate_splits(b)
    a["eval"][0]["prompt"] = "changed"
    with pytest.raises(ValueError, match="prompt hash mismatch"):
        validate_splits(a)


@pytest.mark.parametrize("domain,answer,reply", [
    ("reverse-text", "cba", "<reversed_text>cba</reversed_text>"),
    ("alphabet-sort", "Amy\nZoe", "<alphabetical_sorted>\nAMY\nZoe\n</alphabetical_sorted>"),
    ("gsm8k", "1234", "Calculation\n#### 1,234"),
])
def test_single_turn_scorers(domain, answer, reply):
    assert score(domain, answer, reply) == 1
    assert score(domain, answer, "no parsed answer") == 0
    assert score(domain, answer, reply[:-2]) < 1


def test_verify_checkout_matches_patch():
    if not (WORK / ".git").exists():
        pytest.skip("local PrimeRL checkout not installed")
    assert verify_checkout()["upstream"] == UPSTREAM
    patch = ROOT / "docs/prime_rl_clean_optim.patch"
    assert patch.read_bytes() == subprocess.check_output(["git", "diff", "HEAD"], cwd=WORK)


def test_patch_applies_to_pinned_reference_without_mutation(tmp_path):
    ref = ROOT / "external/prime-rl"
    if not (ref / ".git").exists():
        pytest.skip("local PrimeRL reference not installed")
    patch = ROOT / "docs/prime_rl_clean_optim.patch"
    assert subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ref, text=True).strip() == UPSTREAM
    # Apply to a throwaway index, including every hunk; leave both worktrees untouched.
    env = dict(os.environ, GIT_INDEX_FILE=str(tmp_path / "index"),
               GIT_OBJECT_DIRECTORY=str(tmp_path / "objects"),
               GIT_ALTERNATE_OBJECT_DIRECTORIES=str(ref / ".git/objects"))
    (tmp_path / "objects").mkdir()
    subprocess.run(["git", "read-tree", "HEAD"], cwd=ref, env=env, check=True)
    subprocess.run(["git", "apply", "--cached", "--whitespace=error", str(patch)], cwd=ref, env=env, check=True)
    if (WORK / ".git").exists():
        paths = subprocess.check_output(["git", "diff", "--cached", "--name-only"], cwd=ref, env=env, text=True)
        for path in paths.splitlines():
            patched = subprocess.check_output(["git", "show", f":{path}"], cwd=ref, env=env)
            assert (WORK / path).read_bytes() == patched


def test_dry_run_real_prime_schema_all_arms(tmp_path):
    if not (WORK / ".git").exists() or not PYTHON.exists() or not (ROOT / "data/continual_rl/reverse-text.parquet").exists():
        pytest.skip("requires the offline PrimeRL integration checkout and data")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1")
    subprocess.run([sys.executable, "scripts/run_continual_rl.py", "--dry-run", "--arm", "all",
                    "--output", str(tmp_path), "--steps-per-task", "2"], cwd=ROOT, env=env, check=True)
    assert not (tmp_path / "prime").exists()
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert list(manifest["splits"]) == list(DOMAINS)
    assert set(manifest["anchors"]) == {"arc_easy", "lambada_openai", "piqa", "sciq"}
    assert len(list(tmp_path.glob("*.toml"))) == len(ARMS) * len(DOMAINS)
    for arm in ARMS:
        for index, domain in enumerate(DOMAINS):
            cfg = read_toml(tmp_path / f"{arm}-{index+1}-{domain}.toml")
            assert cfg["max_steps"] == (index + 1) * 2
            assert cfg.get("resume", {}).get("step", 0) == index * 2
            assert set(cfg["orchestrator"]["concurrency"].values()) == {16}
            optim = cfg["trainer"]["optim"]
            assert optim["refresh_source"] == ("rollout" if arm in ("viveka-rollout", "viveka-stream") else "self_probe")
            assert optim["method"] == arm.split("-")[0]
            assert optim.get("ref_kl_beta", 0.0) == (.04 if arm == "adamw-kl" else 0.0)
            source, = cfg["orchestrator"]["train"]["source"]
            rows = json.loads(Path(source["env"]["taskset"]["manifest"]).read_text())["rows"]
            assert rows == manifest["splits"][domain]["train"]
            assert not {r["prompt_hash"] for r in rows} & {
                r["prompt_hash"] for r in manifest["splits"][domain]["eval"]}
            assert len(rows) == read_toml(CONFIG / "protocol.toml")["counts"]["train"]


def test_adamw_kl_task_zero_reference_real_schema(tmp_path):
    if not (WORK / ".git").exists() or not PYTHON.exists() or not (ROOT / "data/continual_rl/reverse-text.parquet").exists():
        pytest.skip("requires the offline PrimeRL integration checkout and data")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1")
    subprocess.run([sys.executable, "scripts/run_continual_rl.py", "--dry-run", "--arm", "adamw-kl",
                    "--protocol", str(CONFIG / "protocol_option_a.toml"), "--output", str(tmp_path),
                    "--ref-kl-beta", "0.08"], cwd=ROOT, env=env, check=True)
    base = json.loads((tmp_path / "manifest.json").read_text())["model"]
    assert Path(base).parts[-2:] == ("snapshots", MODEL_REV)
    for index, domain in enumerate(DOMAINS):
        cfg = read_toml(tmp_path / f"adamw-kl-{index+1}-{domain}.toml")
        assert cfg["model"]["name"] == base
        assert cfg.get("resume", {}).get("step", 0) == index * 40
        optim = cfg["trainer"]["optim"]
        assert (optim["method"], optim["ref_kl_beta"]) == ("adamw", .08)


def test_option_a_async_fp8_real_schema(tmp_path):
    if not (WORK / ".git").exists() or not PYTHON.exists() or not (ROOT / "data/continual_rl/reverse-text.parquet").exists():
        pytest.skip("requires the offline PrimeRL integration checkout and data")
    settings = tmp_path / "lr.json"
    settings.write_text('{"viveka": {"lr": 3e-5, "mu": 2}}')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1")
    subprocess.run([sys.executable, "scripts/run_continual_rl.py", "--dry-run", "--arm", "viveka-rollout",
                    "--protocol", str(CONFIG / "protocol_option_a.toml"), "--output", str(tmp_path),
                    "--domains", "gsm8k", "--vllm-quantization", "fp8_per_tensor", "--max-staleness", "4",
                    "--lr-config", str(settings), "--mu", "5"], cwd=ROOT, env=env, check=True)
    cfg = read_toml(tmp_path / "viveka-rollout-1-gsm8k.toml")
    assert list(json.loads((tmp_path / "manifest.json").read_text())["splits"]) == ["gsm8k"]
    orch, inference, trainer = cfg["orchestrator"], cfg["inference"], cfg["trainer"]
    assert orch["max_staleness"] == 4 and not orch["strict_staleness"]
    assert set(orch["concurrency"].values()) == {32}
    assert not inference["enable_fp32_lm_head"] and inference["vllm"]["max_num_seqs"] == 32
    assert inference["vllm"]["quantization"] == "online"
    assert inference["vllm"]["quantization_config"] == {"linear": "fp8_per_tensor"}
    assert trainer["model"]["optimization_dtype"] == "float32"
    assert (trainer["optim"]["mu"], trainer["optim"]["lr"]) == (5., 3e-5)


def test_mixed_calibration_real_schema(tmp_path):
    if not (WORK / ".git").exists() or not PYTHON.exists() or not (ROOT / "data/continual_rl/reverse-text.parquet").exists():
        pytest.skip("requires the offline PrimeRL integration checkout and data")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1")
    subprocess.run([sys.executable, "scripts/calibrate_rl_lrs.py", "--dry-run", "--output", str(tmp_path),
                    "--arms", "anchor", "adamw-kl", "--lrs", "1e-5", "3e-6",
                    "--anchor-betas", "1e4", "1e5", "--ref-kl-betas", ".01", ".04"],
                   cwd=ROOT, env=env, check=True)
    manifest = json.loads((tmp_path / "data/manifest.json").read_text())
    assert manifest["calibration_only"]
    assert {k: len(v) for k, v in manifest["anchors"].items()} == {"lambada_openai": 32}
    configs = [read_toml(path) for path in tmp_path.glob("*/mixed.toml")]
    assert len(configs) == 8
    opts = [c["trainer"]["optim"] for c in configs]
    for method, key, betas in [("anchor", "anchor_beta", (1e4, 1e5)), ("adamw", "ref_kl_beta", (.01, .04))]:
        assert {(o["lr"], o[key]) for o in opts if o["method"] == method} == {
            (lr, beta) for lr in (1e-5, 3e-6) for beta in betas}
    for cfg in configs:
        assert cfg["max_steps"] == 20
        assert set(cfg["orchestrator"]["concurrency"].values()) == {32}
        sources = cfg["orchestrator"]["train"]["source"]
        assert [s["name"] for s in sources] == list(DOMAINS)
        for source in sources:
            splits = manifest["splits"][source["name"]]
            assert {k: len(v) for k, v in splits.items()} == {"train": 256, "calibration": 32}
            train = json.loads(Path(source["env"]["taskset"]["manifest"]).read_text())
            assert train["rows"] == splits["train"]
    assert not (tmp_path / "lr_config_rl_cal.json").exists()


def test_ref_kl_beta_validation():
    assert CleanRLOptimConfig("adamw").ref_kl_beta == 0.0
    check_options({"ref_kl_beta": 0.0})
    for beta in (-.01, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="ref_kl_beta"):
            CleanRLOptimConfig("adamw", ref_kl_beta=beta)
        with pytest.raises(ValueError, match="ref_kl_beta"):
            check_options({"ref_kl_beta": beta})


@pytest.mark.parametrize("weighted", [False, True])
def test_reference_kl_loss_and_gradient(weighted):
    pytest.importorskip("prime_rl")
    from prime_rl.trainer.rl.train import _reference_kl_loss

    trainer = torch.full((1, 5), -2., dtype=torch.float64, requires_grad=True)
    ref = torch.tensor([[-2., -2. + math.log(2), -2. - math.log(2), -1., -3.]], dtype=torch.float64)
    mask = torch.tensor([[True, True, True, False, True]])
    weights = torch.tensor([[1., .5, 2., 1., 0.]]) if weighted else None
    loss, k3, accepted = _reference_kl_loss(trainer, ref, mask, weights, beta=.04, rl_scale=.25)
    assert accepted.tolist() == [[True, True, True, False, not weighted]]
    assert k3[0, 0].item() == 0.0 and (k3[0, 1:] > 0).all()
    # For ref/policy ratios 2 and 1/2 the two log terms cancel.
    assert loss.item() == pytest.approx(.04 * (.5 + (0 if weighted else math.exp(-1))) / .25)
    loss.backward()
    assert trainer.grad[0, :4].tolist() == pytest.approx([0., -.16, .08, 0.])
    assert trainer.grad[0, 4].item() == pytest.approx(0. if weighted else .16 * (1 - math.exp(-1)))
    assert _reference_kl_loss(trainer, trainer.detach(), mask, weights, .04, .25)[0].item() == 0.


def tiny(attn_implementation="eager"):
    config = Qwen3Config(vocab_size=19, hidden_size=8, intermediate_size=12, num_hidden_layers=1,
                         num_attention_heads=2, num_key_value_heads=1, head_dim=4, tie_word_embeddings=True)
    return AutoModelForCausalLM.from_config(config, attn_implementation=attn_implementation)


@pytest.mark.parametrize("lengths,pad_token_id", [([5, 3], 7), ([3, 1, 4], None)])
@torch.no_grad()
def test_ref_packed_logprobs_match_independent_sequences(lengths, pad_token_id):
    pytest.importorskip("prime_rl")
    from prime_rl.trainer.rl.train import _ref_packed_logprobs, _reference_kl_loss

    model = tiny("sdpa").eval()
    ids = torch.tensor([[7, 2, 9, 3, 4, 6, 0, 8]])
    temps = torch.tensor([[.7, 1.2, .9, 1.5, .5, 1.1, .8, 1.]])
    pad = -math.log(model.config.vocab_size)
    with patch.object(model, "forward", wraps=model.forward) as forward:
        packed = _ref_packed_logprobs(model, ids, temps, lengths, pad_token_id, pad)
    forward.assert_called_once()
    batch = forward.call_args.kwargs
    assert batch["input_ids"].shape == (len(lengths), max(lengths))
    assert batch["attention_mask"].tolist() == [[i < n for i in range(max(lengths))] for n in lengths]

    expected = []
    for seq, temp in zip(ids.split(lengths, dim=1), temps.split(lengths, dim=1), strict=True):
        logits = model(input_ids=seq, use_cache=False).logits[:, :-1].float()
        dist = (logits / temp[:, :-1, None]).log_softmax(dim=-1)
        scores = dist.gather(-1, seq[:, 1:, None]).squeeze(-1)
        expected.extend([temps.new_full((1, 1), pad), scores])
    assert packed.shape == ids.shape
    assert (packed - torch.cat(expected, dim=1)).abs().max().item() < 1e-5
    loss, k3, _ = _reference_kl_loss(packed.clone(), packed, torch.ones_like(ids, dtype=torch.bool), None, .04, 1.)
    assert loss.item() == 0. and torch.count_nonzero(k3).item() == 0


def test_rollout_probe_unpacks_and_uses_current_batch(monkeypatch, tmp_path):
    batch = {"input_ids": torch.tensor([[1, 2, 3, 4, 5, 6, 7, 0, 0]]), "sequence_lengths": [3, 4, 2],
             "loss_mask": torch.tensor([[0, 1, 1, 0, 0, 1, 1, 0, 0]], dtype=torch.bool), "padding": 0}
    assert [r["input_ids"].tolist() for r in rollout_contexts([batch], 4)] == [[[1, 2, 3]], [[4, 5, 6, 7]]]
    batch.update(sequence_lengths=[3, 6], padding=2)
    assert [r["input_ids"].tolist() for r in rollout_contexts([batch], 3)] == [[[1, 2, 3]], [[5, 6, 7]]]
    model = tiny()
    opt = HFViewPolicyAdapter(model, CleanRLOptimConfig("viveka", refresh_source="rollout",
                                                        probe_rows=2, probe_len=4, lr=.001))
    monkeypatch.setattr(opt.inner, "refresh_curvature", lambda *a, **kw: pytest.fail("unexpected self probe"))
    with pytest.raises(ValueError, match="current on-policy"):
        opt.pre_step_refresh()
    model(batch["input_ids"]).logits.sum().backward()
    opt.step_with_policy(model, micro_batches=[batch])
    assert opt.inner.n_refreshes == 1
    assert all(p.grad is None for p in model.parameters())
    opt.inner.param_groups[0]["geo_drift"] = 0.
    opt.start_task(model, 1)
    path = tmp_path / "clean_optim.pt"
    opt.save_sidecar(path, meta={"step": 1})
    restored = HFViewPolicyAdapter(deepcopy(model), opt.config)
    restored.load_sidecar(path, expected_meta={"step": 1})
    assert restored.pre_step_refresh(micro_batches=[batch])
    assert opt.pre_step_refresh(micro_batches=[batch])
    assert torch.equal(restored.probe_rng.get_state(), opt.probe_rng.get_state())
    assert restored.inner.n_refreshes == opt.inner.n_refreshes
    opt.start_task(model, 1)
    assert not opt.pre_step_refresh(micro_batches=[batch])
    assert opt.inner.n_refreshes == 2


def test_fp32_dcp_boundary_and_sidecar_identity(tmp_path):
    model = tiny()
    adapter = HFViewPolicyAdapter(model, CleanRLOptimConfig("adamw", lr=.003))
    adapter.scheduler = torch.optim.lr_scheduler.LambdaLR(adapter.inner, lambda step: 1.)
    base = deepcopy(model)
    model(torch.tensor([[1, 2, 3]])).logits.sum().backward()
    adapter.step_with_policy(model)
    adapter.scheduler.step()
    boundary = tmp_path / "checkpoints/step_1"
    trainer = boundary / "trainer"
    (boundary / "orchestrator").mkdir(parents=True)
    meta = {"step": 1, "run": str(tmp_path.resolve()), "protocol_hash": "plan"}
    adapter.save_sidecar(trainer / "clean_optim.pt", meta=meta)
    progress = {"step": 1, "total_tokens": 3, "total_samples": 1}
    dcp.save({"app": {"model": model.state_dict(), "progress": progress}}, checkpoint_id=trainer, no_dist=True)
    with pytest.raises(ValueError, match="incomplete"):
        load_boundary(base, tmp_path, 1, 0, "plan")
    (boundary / "orchestrator/progress.pt").touch()
    with pytest.raises(ValueError, match="protocol"):
        load_boundary(base, tmp_path, 1, 0, "other")
    assert master_digest(base) != master_digest(model)
    assert load_boundary(base, tmp_path, 1, 0, "plan")["total_tokens"] == 3
    assert master_digest(base) == master_digest(model)
