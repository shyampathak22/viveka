"""Phase 5B: one PrimeRL run, with a full evaluation between sources.

Use external/prime-rl-work/.venv/bin/python scripts/run_continual_rl.py --dry-run.
Each ``rl`` process ends at a committed boundary; the next resumes its DCP and
sidecar with a new, finite source. No inference engine is live during evaluation.
"""

import argparse
import json
import math
import multiprocessing
import os
import re
import signal
import subprocess
import sys
import time
import tomllib
from copy import deepcopy
from dataclasses import asdict
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "external/prime-rl-work"
CONFIG = ROOT / "configs/continual_rl"
PYTHON = WORK / ".venv/bin/python"
UPSTREAM = "66f1b57568d37c18355e1125e49ca5ab57225133"
ARMS = ("adamw", "soap", "anchor", "viveka", "viveka-rollout", "viveka-stream", "adamw-kl")
DEFAULT_REF_KL_BETA = 0.04
QUANTIZATION = ("none", "fp8", "fp8_per_tensor", "fp8_per_block", "mxfp8")
OPT_FIELDS = ("lr", "aux_lr_ratio", "mu", "v_floor", "scale_mode", "anchor_beta", "ref_kl_beta",
              "refresh_geo_tol", "tau_mem", "probe_amp", "boundary_beta", "rollout_boundary")
RUNTIME = ("vllm", "flash-attn", "torchao", "deep-select", "flashinfer-cubin",
           "flashinfer-jit-cache", "modelexpress-server", "nixl-cu13",
           *(f"flashinfer-jit-cache-sm{sm}" for sm in ("80", "89", "90a", "100a", "103a", "120f")))


def read_toml(path):
    with path.open("rb") as f:
        return tomllib.load(f)


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    tmp.replace(path)


def matrix_metrics(rows):
    import numpy as np

    from viveka.metrics import ContinualMatrix

    m = ContinualMatrix(R=rows)
    if not np.isfinite(m.R).all():
        raise ValueError("expected a complete finite matrix")
    after = m.R[1:].diagonal()
    metrics = {"After": float(after.mean()), "after_per_task": after.tolist(), "OP": m.overall_performance()}
    if m.n_tasks > 1:
        metrics.update(BWT=m.backward_transfer(), FWT=m.forward_transfer())
    return metrics


def check_options(options):
    for key in OPT_FIELDS:
        if key not in options:
            continue
        value = options[key]
        if key == "scale_mode":
            valid = value in ("mean", "median")
        elif key == "probe_amp":
            valid = value in ("bf16", "fp32")
        elif key == "rollout_boundary":
            valid = value in ("start", "end")
        elif key == "boundary_beta":
            valid = value is None or (type(value) in (int, float) and math.isfinite(value) and 0 <= value < 1)
        else:
            valid = (type(value) in (int, float) and math.isfinite(value)
                     and (value >= 0 if key in ("mu", "v_floor", "anchor_beta", "ref_kl_beta") else value > 0))
        if not valid:
            raise ValueError(f"invalid {key}: {value!r}")


def load_lr_config(path):
    arms = json.loads(path.read_text())
    if not isinstance(arms, dict) or not arms or set(arms) - set(ARMS):
        raise ValueError(f"expected LR settings keyed by {ARMS}")
    for arm, settings in arms.items():
        if not isinstance(settings, dict) or "lr" not in settings:
            raise ValueError(f"{arm}: expected an object containing lr")
        for key in settings:
            if key not in OPT_FIELDS and not key.startswith("cal_"):
                raise ValueError(f"{arm}: unknown optimizer option {key}")
        check_options(settings)
    return arms


def verify_checkout():
    from viveka.rl_tasks import file_sha

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=WORK, text=True).strip()

    patch = ROOT / "docs/prime_rl_clean_optim.patch"
    if git("rev-parse", "HEAD") != UPSTREAM:
        raise ValueError(f"expected PrimeRL at {UPSTREAM}")
    git("apply", "--reverse", "--check", str(patch))
    git("diff", "--exit-code", "HEAD", "--", "uv.lock", "pyproject.toml")
    deps = {}
    for name in ("prime-envs", "verifiers", "renderers", "pydantic-config"):
        dep = f"deps/{name}"
        deps[name] = git("rev-parse", f"HEAD:{dep}")
        if git("-C", dep, "rev-parse", "HEAD") != deps[name] or git("-C", dep, "status", "--porcelain"):
            raise ValueError(f"unexpected submodule state: {dep}")
    return {"upstream": UPSTREAM, "deps": deps, "patch": file_sha(patch), "lock": file_sha(WORK / "uv.lock")}


def tokenizer_and_renderer(model):
    from renderers.configs import Qwen3RendererConfig
    from renderers.qwen3 import Qwen3Renderer
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
    return tok, Qwen3Renderer(tok, Qwen3RendererConfig(enable_thinking=False))


def render(renderer, prompt):
    return renderer.render_ids([{"role": "user", "content": prompt}], add_generation_prompt=True)


def prepare(directory, protocol, cache, *, calibration_only=False):
    """Materialize immutable splits and validate actual rendered lengths, including the prefix."""
    from viveka.rl_tasks import (
        DOMAINS,
        MODEL,
        MODEL_REV,
        digest,
        file_sha,
        make_splits,
        validate_splits,
    )
    from viveka.suites import load_general_anchors

    pins = protocol["sha256"]
    domains = protocol["domains"]
    if not domains or len(set(domains)) != len(domains) or not set(domains) <= set(DOMAINS):
        raise ValueError(f"expected a nonempty, unique subset of {DOMAINS}")
    model = cache / ("models--" + MODEL.replace("/", "--")) / "snapshots" / MODEL_REV
    for name in ("model", "config", "generation_config", "tokenizer", "tokenizer_config"):
        filename = "model.safetensors" if name == "model" else f"{name}.json"
        if file_sha(model / filename) != pins[name]:
            raise ValueError(f"{name} hash mismatch")
    tok, renderer = tokenizer_and_renderer(model)
    splits, payloads, seen = {}, {}, set()
    for name in protocol["domains"]:
        rows = make_splits(name, ROOT, cache, protocol["counts"], protocol["split_seed"],
                           calibration_only=calibration_only)
        if validate_splits(rows, calibration_only=calibration_only) != pins[name]:
            raise ValueError(f"{name} manifest hash mismatch")
        for part in rows.values():
            for row in part:
                ids = render(renderer, row["prompt"])
                if len(ids) + protocol["completion"] > protocol["seq_len"]:
                    raise ValueError(f"prompt exceeds budget: {row['id']}")
                if row["prompt_hash"] in seen:
                    raise ValueError("repeated cross-domain prompt")
                seen.add(row["prompt_hash"])
                row["input_ids"] = ids
        splits[name] = rows
        train = {"domain": name, "split": "train", "rows": rows["train"]}
        path = directory / f"{name}.train.json"
        write_json(path, train)
        payloads[name] = {"manifest": str(path), "checksum": digest(train)}
    anchors = load_general_anchors(protocol["anchor_examples"], seed=protocol["split_seed"], cache_dir=cache,
                                   split_role="calibration" if calibration_only else "eval")
    if calibration_only:
        anchors = {"lambada_openai": anchors["lambada_openai"]}
    anchor_rows = {k: [asdict(e) for e in ex] for k, ex in anchors.items()}
    if digest(anchor_rows) != pins["anchors"]:
        raise ValueError("anchor manifest hash mismatch")
    for rows in anchor_rows.values():
        for row in rows:
            prefix = tok.encode(row["prompt"], add_special_tokens=False)
            target = tok.encode(row["answer"], add_special_tokens=False)
            row.update(input_ids=prefix + target, labels=[-100] * len(prefix) + target)
            if len(target) < (1 if prefix else 2):
                raise ValueError("empty anchor target")
    sources = ("scripts/run_continual_rl.py", "src/continual_tasks.py", "src/viveka/rl_tasks.py",
               "src/viveka/prime_rl_adapter.py", "src/viveka/viveka.py", "src/viveka/baselines.py",
               "src/viveka/sweeps.py", "src/viveka/metrics.py", "src/viveka/trainer.py", "src/viveka/suites.py")
    if calibration_only:
        sources += ("scripts/calibrate_rl_lrs.py",)
    manifest = {"model": str(model), "revision": MODEL_REV, "splits": splits, "anchors": anchor_rows,
                "source": verify_checkout(), "protocol": protocol, "template": read_toml(CONFIG / "rl.toml"),
                "code": {name: file_sha(ROOT / name) for name in sources}}
    if calibration_only:
        manifest["calibration_only"] = True
    write_json(directory / "manifest.json", manifest)
    return manifest, payloads, digest(manifest)


def stage_config(manifest, payloads, plan_hash, output, arm, seed, index):
    cfg = deepcopy(manifest["template"])
    p = manifest["protocol"]
    method = arm.split("-")[0]
    overrides = p.get("lr_config", {})
    p = p | overrides.get(arm, overrides.get(method, {}))
    check_options(p)
    domains = p["domains"] if manifest.get("calibration_only") else [p["domains"][index]]
    steps = p["steps_per_task"]
    cfg.update(output_dir=str(output), run={"name": f"{arm}-s{seed}"}, model={"name": manifest["model"]},
               max_steps=(index + 1) * steps, seq_len=p["seq_len"])
    if index:
        cfg["resume"] = {"step": index * steps}
    orchestrator = cfg["orchestrator"]
    staleness = p.get("max_staleness", 0)
    # PrimeRL counts episode permits and requires capacity for at least one whole group.
    inflight = min(32, max(16, p["batch_size"])) if not staleness else min(32, max(16, p["group_size"] * (staleness + 1)))
    orchestrator.update(batch_size=p["batch_size"], max_staleness=staleness, strict_staleness=False)
    orchestrator["concurrency"].update(initial_inflight=inflight, min_inflight=inflight, max_inflight=inflight)
    training = orchestrator["train"]
    training.update(group_size=p["group_size"], select={"shuffle": True, "seed": seed})
    training["sampling"]["max_completion_tokens"] = p["completion"]
    template, = training["source"]
    training["source"] = []
    for domain in domains:
        source = deepcopy(template)
        source["name"] = domain
        source["env"]["taskset"].update(payloads[domain])
        training["source"].append(source)
    vllm = cfg["inference"]["vllm"]
    vllm.update(max_model_len=p["seq_len"], seed=seed, max_num_seqs=max(16, inflight))
    quantization = p.get("vllm_quantization", "none")
    if quantization not in QUANTIZATION:
        raise ValueError(f"unknown inference quantization: {quantization}")
    if quantization != "none":
        cfg["inference"]["enable_fp32_lm_head"] = False
        if quantization in ("fp8", "fp8_per_tensor"):
            # PrimeRL accepts per-tensor FP8 via the online scheme for dense layers.
            vllm.update(quantization="online", quantization_config={"linear": "fp8_per_tensor"})
        else:
            vllm["quantization"] = quantization
    is_rollout = arm in ("viveka-rollout", "viveka-stream")
    optim = cfg["trainer"]["optim"]
    optim.update(
        method=method, refresh_source="rollout" if is_rollout else "self_probe",
        lr=p["lr"], aux_lr_ratio=p["aux_lr_ratio"], mu=p["mu"], seed=seed + 10_000, steps_per_task=steps,
        initial_hash=p["sha256"]["fp32_masters"], protocol_hash=plan_hash)
    if method in ("viveka", "anchor"):
        optim.update(refresh_geo_tol=p.get("refresh_geo_tol", .05), tau_mem=p.get("tau_mem", .05),
                     probe_amp=p.get("probe_amp", "bf16"))
    if method == "viveka":
        optim.update(scale_mode=p.get("scale_mode", "median"), v_floor=p.get("v_floor", .1))
    if method == "anchor":
        optim["anchor_beta"] = p.get("anchor_beta", 1e5)
    if arm == "adamw-kl":
        optim["ref_kl_beta"] = p.get("ref_kl_beta", DEFAULT_REF_KL_BETA)
    if is_rollout:
        # The longest training prompt plus all actions fits in 256 tokens.
        # Preserve complete causal contexts, with the same 2048-token refresh ceiling.
        optim.update(probe_rows=8, probe_len=256)
    if arm == "viveka-stream":
        optim.update(
            rollout_boundary=p.get("rollout_boundary", "end"),
            boundary_beta=p.get("boundary_beta", 0.7),
        )
    return cfg


def validate_stage(path, expected, stage, *, max_staleness=0, vllm_quantization="none"):
    """Use the same CLI parser and component expansion the local launcher uses."""
    from prime_rl.configs.entrypoints.rl import RLConfig
    from prime_rl.utils.config import check_mode, cli
    from verifiers.v1.utils.loaders import load_taskset

    from viveka.prime_rl_adapter import CleanRLOptimConfig, HFViewPolicyAdapter

    args = ["@", str(path)]
    check_mode("rl", args)
    config = cli(RLConfig, args=args)
    components = config.components()
    for key, component in components.items():
        if type(component).model_validate(component.model_dump(mode="json")) != component:
            raise ValueError(f"{key} config did not round-trip: {path}")
    trainer = components["trainer"]
    model = trainer.model
    orch = components["orchestrator"]
    i, name, steps = stage
    sources = orch.train.source
    if isinstance(name, str):
        expected = {name: expected}
    elif list(expected) != name:
        raise ValueError("unexpected mixed training domains")
    expected_resume = i * steps if i else None
    if ((trainer.resume.step if trainer.resume else None) != expected_resume
            or (orch.resume.step if orch.resume else None) != expected_resume
            or trainer.output_dir != config.run_dir or orch.output_dir != config.run_dir
            or [s.name for s in sources] != list(expected) or trainer.max_steps != (i + 1) * steps
            or orch.max_steps != trainer.max_steps or trainer.optim.steps_per_task != steps
            or model.seq_len != orch.seq_len or orch.seq_len != config.inference.vllm.max_model_len
            or any(s.env.agent.harness.id != "null" or s.env.agent.runtime.type != "subprocess" for s in sources)):
        raise ValueError(f"unmatched boundary, environment or token budget: {path}")
    if (config.deployment.num_infer_gpus != 1 or config.deployment.num_train_gpus != 1
            or trainer.optim.type != "clean_single_rank" or trainer.warmup or model.compile or model.fusions.enabled
            or model.lora or model.vlm or model.quantization or model.offload != "none" or model.cp != 1
            or model.dp_replicate != 1 or model.ep not in (1, "auto") or model.optimization_dtype != "float32"
            or model.reduce_dtype != "float32" or trainer.ckpt.async_save or trainer.ckpt.skip_optimizer
            or trainer.ckpt.remote or orch.ckpt.rollouts or trainer.scheduler.type != "constant"
            or trainer.weight_broadcast.type != "filesystem" or orch.max_staleness != max_staleness or orch.strict_staleness
            or any(s.algo.type != "grpo" or s.group_size < 2 or orch.batch_size % s.group_size
                   or s.ratio != 1.0 for s in sources)
            or orch.renderer.name != "qwen3" or orch.renderer.enable_thinking):
        raise ValueError(f"unsafe continual RL settings: {path}")
    vllm = config.inference.vllm
    per_tensor = vllm_quantization in ("fp8", "fp8_per_tensor")
    scheme = None if vllm_quantization == "none" else vllm_quantization
    if (vllm.quantization != ("online" if per_tensor else scheme)
            or vllm.quantization_config != ({"linear": "fp8_per_tensor"} if per_tensor else None)
            or config.inference.enable_fp32_lm_head != (scheme is None)):
        raise ValueError(f"unexpected inference precision: {path}")
    settings = trainer.optim.model_dump(exclude={"type", "max_norm", "steps_per_task", "protocol_hash", "initial_hash"})
    CleanRLOptimConfig(**settings)
    if not callable(HFViewPolicyAdapter.step_with_policy):
        raise TypeError("missing clean optimizer step")
    for source in sources:
        rows = expected[source.name]
        if (trainer.optim.refresh_source == "rollout" and
                max(len(r["input_ids"]) for r in rows) + source.sampling.max_completion_tokens > trainer.optim.probe_len):
            raise ValueError("rollout probe would discard part of the prompt")
        tasks = load_taskset(source.env.taskset).select(source.select)
        if sorted((t.data.id, t.data.domain, t.data.prompt, t.data.answer) for t in tasks) != sorted(
                (r["id"], source.name, r["prompt"], r["answer"]) for r in rows):
            raise ValueError("Prime taskset differs from pinned training rows")


def write_stage(path, manifest, payloads, plan_hash, arm, seed, index):
    import tomli_w

    from viveka.rl_tasks import file_sha

    p = manifest["protocol"]
    cfg = stage_config(manifest, payloads, plan_hash, path.parent / "prime", arm, seed, index)
    text = tomli_w.dumps(cfg)
    if manifest.get("calibration_only") and path.exists() and path.read_text() != text:
        raise ValueError(f"calibration stage changed: {path}")
    path.write_text(text)
    if manifest.get("calibration_only"):
        name = p["domains"]
        expected = {d: manifest["splits"][d]["train"] for d in name}
    else:
        name = p["domains"][index]
        expected = manifest["splits"][name]["train"]
    validate_stage(path, expected, (index, name, p["steps_per_task"]),
                   max_staleness=p.get("max_staleness", 0), vllm_quantization=p.get("vllm_quantization", "none"))
    return path, file_sha(path)


def build_plan(directory, protocol, cache, arms, seed):
    from viveka.rl_tasks import digest

    directory.mkdir(parents=True, exist_ok=True)
    manifest, payloads, plan_hash = prepare(directory, protocol, cache)
    if digest(json.loads((directory / "manifest.json").read_text())) != plan_hash:
        raise ValueError("manifest did not round-trip")
    stages = {}
    for arm in arms:
        paths = []
        for i, name in enumerate(protocol["domains"]):
            path = directory / f"{arm}-{i+1}-{name}.toml"
            paths.append(write_stage(path, manifest, payloads, plan_hash, arm, seed, i))
        stages[arm] = paths
    return manifest, plan_hash, stages


def load_boundary(model, run, step, index, plan_hash):
    """Restore the DCP masters and counters, verifying them against the trainer sidecar."""
    import torch
    import torch.distributed.checkpoint as dcp

    from viveka.prime_rl_adapter import master_digest
    from viveka.rl_tasks import file_sha

    directory = run / "checkpoints" / f"step_{step}"
    trainer = directory / "trainer"
    if not (trainer / ".metadata").is_file() or not (directory / "orchestrator/progress.pt").is_file():
        raise ValueError(f"incomplete PrimeRL checkpoint: {directory}")
    sidecar = trainer / "clean_optim.pt"
    if file_sha(sidecar) != (trainer / "clean_optim.pt.sha256").read_text():
        raise ValueError("optimizer checksum mismatch")
    saved = torch.load(sidecar, map_location="cpu", weights_only=True, mmap=True)
    meta = saved["meta"]
    if (meta["step"] != step or meta["run"] != str(run.resolve()) or meta["protocol_hash"] != plan_hash
            or saved["task_index"] != index or saved["scheduler"]["last_epoch"] != step):
        raise ValueError("wrong run, step, task, schedule or evaluation protocol")
    tensors = {n: p.detach() for n, p in model.named_parameters()}
    state = {"app": {"model": tensors, "progress": {"step": 0, "total_tokens": 0}}}
    dcp.load(state, checkpoint_id=trainer, no_dist=True)
    progress = state["app"]["progress"]
    if progress["step"] != step:
        raise ValueError("DCP step differs from the optimizer sidecar")
    if master_digest(model) != saved["manifest"]["model_hash"]:
        raise ValueError("DCP masters differ from the live trainer")
    groups = saved["optimizer"]["param_groups"]
    return {**progress, "masters": saved["manifest"]["model_hash"], "refreshes": groups[0].get("n_refreshes"),
            "geo_drift": groups[0].get("geo_drift"), "lrs": [group["lr"] for group in groups]}


def check_orchestrator(run, step, domain):
    """At normal shutdown PrimeRL saves the last shipped step and its source."""
    import torch
    from prime_rl.orchestrator.types import Progress

    path = run / "checkpoints" / f"step_{step}" / "orchestrator/progress.pt"
    with torch.serialization.safe_globals([Progress]):
        saved = torch.load(path, map_location="cpu", weights_only=True)
    domains = {domain} if isinstance(domain, str) else set(domain)
    if saved["progress"].step != step or set(saved["train_source"]["envs"]) != domains:
        raise ValueError("orchestrator step or training source differs from the planned boundary")


TELEMETRY = {
    "reward_mean": "train/agg/all/agent/reward/mean",
    "entropy_mean": "entropy/all/mean",
    "grad_norm": "optim/grad_norm",
    "unmasked_mismatch_kl": "unmasked_mismatch_kl/mean",
    "masked_mismatch_kl": "masked_mismatch_kl/mean",
    "is_masked": "is_masked/mean",
    "importance_ratio_all_mean": "importance_ratio/all/mean",
    "importance_ratio_accepted_mean": "importance_ratio/accepted/mean",
    "importance_ratio_above_5": "importance_ratio/all/above_5/mean",
    "importance_ratio_above_10": "importance_ratio/all/above_10/mean",
    "staleness_rollout_max": "staleness/rollout/max",
    "staleness_rollout_mean": "staleness/rollout/mean",
    "staleness_token_mean": "staleness/token/mean",
    "staleness_token_masked": "staleness/token/masked",
    "peak_vram_gib": "perf/peak_memory",
}
ALL_TELEMETRY = TELEMETRY | {"ref_kl": "ref_kl/all/mean"}  # Only present with a frozen reference.


def extract_prime_telemetry(run, start_step=1, end_step=None):
    """Join trainer and orchestrator events by global step, ignoring unstepped engine polls."""
    rows = {}
    with (run / "monitors/file/metrics.jsonl").open() as f:
        for line in f:
            event = json.loads(line)
            step = event.get("step")
            if step is None or step < start_step or (end_step is not None and step > end_step):
                continue
            row = rows.setdefault(step, {"step": step})
            for name, key in ALL_TELEMETRY.items():
                if key in event:
                    row[name] = event[key]
    if end_step is None:
        end_step = max(rows, default=start_step - 1)
    if not rows:
        raise ValueError(f"no PrimeRL telemetry for {run}")
    for step in range(start_step, end_step + 1):
        row = rows.get(step, {})
        invalid = [k for k in TELEMETRY if type(row.get(k)) not in (int, float) or not math.isfinite(row[k])]
        if invalid:
            raise ValueError(f"missing or nonfinite PrimeRL telemetry at step {step}: {invalid}")
    return [rows[s] for s in sorted(rows)]


def mc_metrics(base, current):
    """Counts are paired flips against t=0, pooled over all MC items."""
    from statistics import fmean

    def outcomes(anchors):
        return {name: a["per_item"] for name, a in anchors.items() if name != "lambada_openai"}

    before, after = outcomes(base), outcomes(current)
    if before.keys() != after.keys():
        raise ValueError("MC benchmarks changed between boundaries")
    pairs = [(x, y) for name in before for x, y in zip(before[name], after[name], strict=True)]
    if not pairs or any(x not in (0, 1) or y not in (0, 1) for x, y in pairs):
        raise ValueError("expected paired binary MC outcomes")
    return {"mc_avg": fmean(y for _, y in pairs), "mc_lost": sum(x > y for x, y in pairs),
            "mc_gained": sum(x < y for x, y in pairs)}


def sample_groups(model, tok, renderer, rows, domain, *, seed, samples, completion):
    """One generator stream per prompt, paired across arms and policy boundaries."""
    import torch

    from viveka.rl_tasks import digest, score

    device = next(model.parameters()).device
    results = []
    stops = renderer.get_stop_token_ids()
    for row in rows:
        prompt = row["input_ids"]
        x = torch.tensor([prompt], device=device)
        local_seed = int(digest([seed, row["id"]])[:15], 16)
        if device.type == "cpu":
            torch.default_generator.manual_seed(local_seed)
        else:
            torch.cuda.manual_seed(local_seed)
        sequences = model.generate(
            x, attention_mask=torch.ones_like(x), max_new_tokens=completion, num_return_sequences=samples,
            do_sample=True, temperature=1., top_k=0, top_p=1., repetition_penalty=1.,
            pad_token_id=tok.pad_token_id, eos_token_id=stops)
        rewards, truncated = [], 0
        for ids in sequences[:, len(prompt):].tolist():
            n = next((i + 1 for i, token in enumerate(ids) if token in stops), None)
            truncated += int(n is None)
            text = renderer.parse_response(ids[:n], prompt_ids=prompt).content
            rewards.append(score(domain, row["answer"], text or ""))
        results.append({"id": row["id"], "seed": local_seed, "rewards": rewards, "truncated": truncated})
    return results


def evaluate(model, base, tok, renderer, manifest, seed):
    from statistics import fmean

    from viveka.metrics import eval_lm_bpb_and_kl
    from viveka.trainer import evaluate_mc_anchor_task

    p = manifest["protocol"]
    groups, scores, anchors = {}, [], {}
    split = "calibration" if manifest.get("calibration_only") else "eval"
    for name in p["domains"]:
        groups[name] = sample_groups(model, tok, renderer, manifest["splits"][name][split], name,
                                     seed=seed, samples=p["eval_samples"], completion=p["completion"])
        scores.append(fmean(fmean(group["rewards"]) for group in groups[name]))
    for name, rows in manifest["anchors"].items():
        metrics = eval_lm_bpb_and_kl(model, rows, ref_model=base, tokenizer=tok)
        if name != "lambada_openai":
            metrics.update(evaluate_mc_anchor_task(model, tok, rows, next(model.parameters()).device))
        anchors[name] = metrics
    return {"scores": scores, "groups": groups, "anchors": anchors}


def calibrate_cpu(manifest, seed, directory):
    """Model-only signal check on reserved calibration prompts. No inference server."""
    import torch
    from transformers import AutoModelForCausalLM

    p = manifest["protocol"]
    tok, renderer = tokenizer_and_renderer(manifest["model"])
    model = AutoModelForCausalLM.from_pretrained(manifest["model"], local_files_only=True,
                                               dtype=torch.bfloat16).eval()
    data = {}
    for domain in p["domains"]:
        groups = sample_groups(model, tok, renderer, manifest["splits"][domain]["calibration"], domain,
                               seed=seed, samples=p["group_size"], completion=p["completion"])
        varied = sum(len(set(g["rewards"])) > 1 for g in groups)
        data[domain] = {"groups": groups, "varied": varied}
        print(f"{domain}: {varied}/{len(groups)} groups with nonzero reward variance", flush=True)
    write_json(directory / f"calibration-s{seed}.json", data)
    if not all(d["varied"] for d in data.values()):
        raise ValueError("a domain has no within-group calibration signal")


def boundary_job(path, run, plan_hash, seed, t):
    import torch
    from transformers import AutoModelForCausalLM

    from viveka.prime_rl_adapter import master_digest
    from viveka.rl_tasks import digest

    manifest = json.loads((path.parent / "manifest.json").read_text())
    if digest(manifest) != plan_hash:
        raise ValueError("protocol changed during training")
    p = manifest["protocol"]
    tok, renderer = tokenizer_and_renderer(manifest["model"])

    def load_base():
        return AutoModelForCausalLM.from_pretrained(manifest["model"], local_files_only=True,
                                                   dtype=torch.float32, attn_implementation="sdpa").eval()

    base = load_base()
    if master_digest(base) != p["sha256"]["fp32_masters"]:
        raise ValueError("base masters differ from the pinned model")
    if t:
        step = t * p["steps_per_task"]
        check_orchestrator(run, step, p["domains"] if manifest.get("calibration_only") else p["domains"][t - 1])
        policy = deepcopy(base)
        state = load_boundary(policy, run, step, t - 1, plan_hash)
    else:
        policy = load_base()
        state = {"step": 0, "total_tokens": 0, "masters": master_digest(policy)}
        if state["masters"] != p["sha256"]["fp32_masters"]:
            raise ValueError("starting policy differs from the pinned model")
    row = evaluate(policy.to("cuda:0"), base.to("cuda:0"), tok, renderer, manifest, seed)
    if not t and any(abs(a["kl"]) > 1e-6 for a in row["anchors"].values()):
        raise ValueError("base-vs-base KL check failed")
    write_json(path, dict(**state, **row))


class PolicyCollapsedError(RuntimeError):
    """Raised when an RL policy collapses to zero reward signal or stalls past its stage budget."""

    def __init__(self, reason, *, step=None, telemetry=None):
        super().__init__(reason)
        self.reason = reason
        self.step = step
        self.telemetry = telemetry or []


_SOLVED_NONE_RE = re.compile(r"solved none=(\d+)")
_STEP_RE = re.compile(r"Step\s+(\d+)\s+(?:collecting|shipping|\|)")


def _partial_telemetry(run, start_step=1):
    path = run / "monitors/file/metrics.jsonl"
    if not path.is_file():
        return []
    rows = {}
    with path.open() as f:
        for line in f:
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            step = event.get("step")
            if step is None or step < start_step:
                continue
            row = rows.setdefault(step, {"step": step})
            for name, key in ALL_TELEMETRY.items():
                if key in event and type(event[key]) in (int, float) and math.isfinite(event[key]):
                    row[name] = event[key]
    return [rows[s] for s in sorted(rows)]


def _check_orch_collapse(run, max_zero_signal):
    logs = sorted((run / "logs").glob("attempt_*/orchestrator.log")) if (run / "logs").is_dir() else []
    if not logs:
        return None, None
    try:
        data = logs[-1].read_bytes()
    except OSError:
        return None, None
    tail = data[-32768:].decode("utf-8", errors="ignore")
    steps = _STEP_RE.findall(tail)
    last_step = int(steps[-1]) if steps else None
    hits = _SOLVED_NONE_RE.findall(tail)
    if hits and int(hits[-1]) >= max_zero_signal:
        return f"policy collapsed: solved none={hits[-1]}", last_step
    return None, last_step


def _terminate_tree(proc):
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait(timeout=10)
    time.sleep(2)


def train_stage(stage, checksum, manifest, *, run=None, start_step=1, max_zero_signal=1600, timeout_s=None):
    from viveka.rl_tasks import file_sha

    if file_sha(stage) != checksum or any(file_sha(ROOT / k) != h for k, h in manifest["code"].items()):
        raise ValueError(f"training code or stage config changed: {stage}")
    cfg = read_toml(stage)
    if run is None:
        run = Path(cfg["output_dir"]) / cfg["run"]["name"]
    if timeout_s is None:
        steps = manifest["protocol"]["steps_per_task"]
        timeout_s = max(900, steps * 45)
    env = dict(os.environ, PATH=f"{WORK / '.venv/bin'}:{os.environ.get('PATH', '')}")
    proc = subprocess.Popen(
        [str(WORK / ".venv/bin/rl"), "@", str(stage)],
        cwd=WORK, env=env, start_new_session=True,
    )
    deadline = time.monotonic() + timeout_s
    try:
        while True:
            rc = proc.poll()
            if rc is not None:
                if rc != 0:
                    raise subprocess.CalledProcessError(rc, proc.args)
                return
            reason, last_step = _check_orch_collapse(run, max_zero_signal)
            if reason is not None:
                print(f"[COLLAPSE GUARD] {run.name}: {reason} (step={last_step}) — terminating stage", flush=True)
                _terminate_tree(proc)
                raise PolicyCollapsedError(reason, step=last_step, telemetry=_partial_telemetry(run, start_step))
            if time.monotonic() > deadline:
                reason = f"stage timeout after {timeout_s}s"
                print(f"[COLLAPSE GUARD] {run.name}: {reason} (step={last_step}) — terminating stage", flush=True)
                _terminate_tree(proc)
                raise PolicyCollapsedError(reason, step=last_step, telemetry=_partial_telemetry(run, start_step))
            time.sleep(5)
    except BaseException:
        if proc.poll() is None:
            _terminate_tree(proc)
        raise


def evaluate_boundary(path, run, plan_hash, seed, t):
    # Release even the evaluation CUDA context before the next vLLM launch.
    child = multiprocessing.get_context("spawn").Process(
        target=boundary_job, args=(path, run, plan_hash, seed, t))
    child.start()
    child.join()
    if child.exitcode:
        raise RuntimeError(f"evaluation failed for {run.name} t={t} (exit {child.exitcode})")
    return json.loads(path.read_text())


def run_arm(directory, manifest, plan_hash, arm, seed, stages):
    p = manifest["protocol"]
    name = f"{arm}-s{seed}"
    run = directory / "prime" / name
    result = directory / f"{name}.json"
    if run.exists() or result.exists():
        raise FileExistsError(f"choose a fresh --output for {name}")
    report = {"arm": arm, "seed": seed, "domains": p["domains"], "protocol_hash": plan_hash,
              "status": "ok", "R": [], "boundaries": [], "telemetry": [], "mc_avg": [], "mc_lost": [], "mc_gained": []}
    for t in range(len(stages) + 1):
        if t:
            steps = p["steps_per_task"]
            try:
                train_stage(*stages[t - 1], manifest, run=run, start_step=(t - 1) * steps + 1)
            except PolicyCollapsedError as exc:
                report["status"] = "collapsed"
                report["collapsed_stage"] = t
                report["collapsed_at_step"] = exc.step
                report["collapse_reason"] = exc.reason
                report["telemetry"].extend(exc.telemetry)
                write_json(result, report)
                print(f"{name} COLLAPSED at stage {t} (step={exc.step}): {exc.reason}", flush=True)
                return
            report["telemetry"].extend(extract_prime_telemetry(run, (t - 1) * steps + 1, t * steps))
        path = directory / f"{name}-t{t}.json"
        row = evaluate_boundary(path, run, plan_hash, seed, t)
        base = report["boundaries"][0] if t else row
        for metric, value in mc_metrics(base["anchors"], row["anchors"]).items():
            report[metric].append(value)
            row[metric] = value
        report["R"].append(row.pop("scores"))
        report["boundaries"].append(row)
        if t == len(stages):
            report.update(matrix_metrics(report["R"]))
        write_json(result, report)
        print(f"{name} t={t}: {report['R'][-1]}", flush=True)


def setup_runtime(parser, args):
    if args.seed < 0:
        parser.error("expected a nonnegative seed")
    if args.dry_run:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    elif os.environ.get("CUDA_VISIBLE_DEVICES") != "0,1":
        parser.error("training requires CUDA_VISIBLE_DEVICES=0,1")
    os.environ.update(
        HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
        UV_OFFLINE="1", WANDB_MODE="disabled", VLLM_NO_USAGE_STATS="1", DO_NOT_TRACK="1",
        TOKENIZERS_PARALLELISM="false", LITELLM_LOCAL_MODEL_COST_MAP="True",
        PYTHONPATH=str(ROOT / "src"), VIRTUAL_ENV=str(WORK / ".venv"),
    )
    if not PYTHON.is_file():
        parser.error("install the PrimeRL environment as described in configs/continual_rl/README.md")
    if Path(sys.prefix) != WORK / ".venv":
        os.execv(PYTHON, [str(PYTHON), str(Path(sys.argv[0]).resolve()), *sys.argv[1:]])
    sys.path.insert(0, str(ROOT / "src"))
    os.environ["PATH"] = str(PYTHON.parent) + os.pathsep + os.environ["PATH"]
    missing = []
    for package in RUNTIME:
        try:
            metadata.version(package)
        except metadata.PackageNotFoundError:
            missing.append(package)
    if missing:
        message = "GPU runtime incomplete: " + ", ".join(missing)
        if not args.dry_run:
            raise SystemExit(message)
        print(message)
    return Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache/huggingface/hub"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--calibrate-cpu", action="store_true", help="also probe the calibration split on CPU")
    parser.add_argument("--arm", choices=(*ARMS, "all"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--protocol", type=Path, default=CONFIG / "protocol.toml")
    parser.add_argument("--domains", nargs="+", help="ordered subset, space or comma separated")
    parser.add_argument("--steps-per-task", type=int)
    parser.add_argument("--lr-config", type=Path, help="per-arm JSON overrides; explicit CLI settings take priority")
    parser.add_argument("--lr", type=float)
    parser.add_argument("--mu", type=float)
    parser.add_argument("--v-floor", type=float)
    parser.add_argument("--scale-mode", choices=("mean", "median"))
    parser.add_argument("--anchor-beta", type=float)
    parser.add_argument("--ref-kl-beta", type=float, help="frozen Task-0 KL coefficient for adamw-kl")
    parser.add_argument("--refresh-geo-tol", type=float)
    parser.add_argument("--tau-mem", type=float)
    parser.add_argument("--probe-amp", choices=("bf16", "fp32"))
    parser.add_argument("--vllm-quantization", choices=QUANTIZATION, default="none")
    parser.add_argument("--max-staleness", type=int, default=0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.calibrate_cpu:
        args.dry_run = True
    args.arm = args.arm or ("all" if args.dry_run else "adamw")
    cache = setup_runtime(parser, args)
    p = read_toml(args.protocol)
    if args.domains:
        domains = [d.strip() for group in args.domains for d in group.split(",")]
        if len(set(domains)) != len(domains) or not set(domains) <= set(p["domains"]):
            parser.error(f"expected a unique subset of {p['domains']}")
        p["domains"] = domains
    if args.steps_per_task is not None:
        p["steps_per_task"] = args.steps_per_task
    if p["steps_per_task"] <= 0 or args.max_staleness < 0:
        parser.error("expected positive steps and nonnegative max staleness")
    p.update(max_staleness=args.max_staleness,
             vllm_quantization="fp8_per_tensor" if args.vllm_quantization == "fp8" else args.vllm_quantization)
    explicit = {k: v for k, v in vars(args).items() if k in OPT_FIELDS and v is not None}
    p.update(explicit)
    try:
        check_options(p)
        if args.lr_config:
            p["lr_config"] = {arm: opts | explicit for arm, opts in load_lr_config(args.lr_config).items()}
    except ValueError as e:
        parser.error(str(e))
    directory = (args.output or ROOT / "results/tmp/phase5b" /
                 ("dry-run" if args.dry_run else f"{args.arm}-s{args.seed}")).resolve()
    if (directory / "prime").exists() or (not args.dry_run and directory.exists() and any(directory.iterdir())):
        parser.error("provide a fresh --output; refusing to overwrite a run")
    arms = ARMS if args.arm == "all" else (args.arm,)
    manifest, plan_hash, stages = build_plan(directory, p, cache, arms, args.seed)
    print(f"Validated {sum(map(len, stages.values()))} PrimeRL configs; {directory} ({plan_hash})", flush=True)
    if args.calibrate_cpu:
        calibrate_cpu(manifest, args.seed, directory)
    if not args.dry_run:
        for arm, paths in stages.items():
            run_arm(directory, manifest, plan_hash, arm, args.seed, paths)


if __name__ == "__main__":
    main()
