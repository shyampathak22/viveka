"""Single-rank PrimeRL bridge. Only the policy participates in RL forward/backward and DCP."""

import hashlib
import json
import os
import random
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal

import numpy as np
import torch
from torch import nn
from torch.distributed.tensor import DTensor
from torch.utils._pytree import tree_map_only
from transformers import AutoModelForCausalLM

from .baselines import OnlineFisherAnchor
from .metrics import eval_lm_bpb_and_kl
from .sweeps import build_optimizer
from .viveka import Viveka


@dataclass(frozen=True)
class CleanRLOptimConfig:
    method: Literal["adamw", "muon", "soap", "anchor", "viveka"]
    lr: float = 1e-6
    aux_lr_ratio: float = 1.
    weight_decay: float = 0.
    seed: int = 0
    mu: float = 10.
    v_floor: float | None = None  # Native defaults: SOAP 0, Viveka .5
    tau_mem: float = .05
    refresh_geo_tol: float = .05
    scale_mode: Literal["mean", "median"] = "mean"
    probe_rows: int = 16
    probe_len: int = 128
    probe_ctx_len: int = 16
    probe_batch_size: int = 1
    probe_amp: Literal["bf16", "fp32"] | None = None
    park_basis_on_cpu: bool = True
    fisher_mode: Literal["evolving", "fixed", "accumulated"] = "evolving"
    anchor_beta: float = 1.
    refresh_source: Literal["self_probe", "rollout"] = "self_probe"
    rollout_boundary: Literal["start", "end"] = "start"
    boundary_beta: float | None = None
    ref_kl_beta: float = 0.0

    def __post_init__(self):
        if not 0 <= self.ref_kl_beta < float("inf"):
            raise ValueError("ref_kl_beta must be finite and nonnegative")

    def build(self, model):
        if self.refresh_source not in ("self_probe", "rollout") or (
                self.refresh_source == "rollout" and (self.method != "viveka" or self.fisher_mode != "evolving")):
            raise ValueError("rollout refresh requires evolving Viveka")
        if self.rollout_boundary not in ("start", "end"):
            raise ValueError("rollout_boundary must be 'start' or 'end'")
        if self.boundary_beta is not None and not 0 <= self.boundary_beta < 1:
            raise ValueError("boundary_beta must be in [0, 1)")
        if self.aux_lr_ratio <= 0 or self.method not in ("adamw", "muon", "soap", "anchor", "viveka"):
            raise ValueError("expected a clean optimizer and a positive auxiliary LR ratio")
        kwargs = {}
        if self.method in ("soap", "anchor", "viveka"):
            kwargs["park_basis_on_cpu"] = self.park_basis_on_cpu
            if self.v_floor is not None:
                kwargs["v_floor"] = self.v_floor
        if self.method in ("anchor", "viveka"):
            kwargs.update(mu=self.mu, tau_mem=self.tau_mem, refresh_geo_tol=self.refresh_geo_tol,
                          scale_mode=self.scale_mode, probe_rows=self.probe_rows, probe_len=self.probe_len,
                          probe_ctx_len=self.probe_ctx_len, probe_batch_size=self.probe_batch_size,
                          probe_amp=self.probe_amp)
            if self.method == "anchor":
                kwargs["beta"] = self.anchor_beta  # OnlineFisherAnchor fixes its own Fisher.
            else:
                kwargs["fisher_mode"] = self.fisher_mode
        return build_optimizer(self.method, model, lr=self.lr, aux_lr_ratio=self.aux_lr_ratio,
                               weight_decay=self.weight_decay, mup=False, **kwargs)


_WRAPPERS = {"_orig_mod", "_checkpoint_wrapped_module", "_fsdp_wrapped_module"}
_GROUPS = {"matrix": "hidden_2d", "aux_2d": "vocab", "norm_1d": "1d_norm_bias"}


def normalize_policy_param_name(name: str) -> str:
    *modules, field = name.split(".")
    return ".".join([m for m in modules if m not in _WRAPPERS] + [field])


def _policy_params(policy):
    if not all(p.requires_grad for p in policy.parameters()):
        raise ValueError("all policy parameters must be trainable (found a frozen parameter)")
    params = {}
    for raw, p in policy.named_parameters(remove_duplicate=False):
        name = normalize_policy_param_name(raw)
        if name in params:
            raise ValueError(f"duplicate normalized policy name: {name}")
        params[name] = p
    if not params or {id(p) for p in params.values()} != {id(p) for p in policy.parameters()}:
        raise ValueError("policy parameter enumeration is incomplete")
    return params


def _local(tensor, name):
    if isinstance(tensor, DTensor) and tensor.device_mesh.size() != 1:
        raise ValueError(f"{name}: expected a single-rank device mesh")
    local = tensor.to_local() if hasattr(tensor, "to_local") else tensor
    if isinstance(local, DTensor) or not isinstance(local, torch.Tensor):
        raise TypeError(f"{name}: expected an ordinary local tensor, not a DTensor")
    if local.dtype != torch.float32 or tensor.dtype != torch.float32:
        raise ValueError(f"{name}: expected FP32 masters and gradients")
    if local.is_meta or local.shape != tensor.shape or local.device != tensor.device:
        raise ValueError(f"{name}: partial shard or offloaded tensor")
    return local.detach()


def _storage(t):
    return t.data_ptr(), t.storage_offset(), t.shape, t.stride(), t.device, t.dtype


def _atomic_write(path, write):
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            write(f)
            f.flush()
            os.fsync(f.fileno())
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def _checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def master_digest(model):
    """The same ordered, unique FP32 weights must reach evaluation and the next task."""
    h = hashlib.sha256()
    for p in model.parameters():
        if isinstance(p, DTensor) or p.dtype != torch.float32:
            raise ValueError("expected ordinary FP32 master weights")
        h.update(p.detach().cpu().contiguous().numpy())
    return h.hexdigest()


def rollout_contexts(micro_batches, max_length):
    """Unpack the current Prime batch without joining prompts or including padded tails."""
    for batch in micro_batches:
        lengths = list(batch["sequence_lengths"])
        inputs = batch["input_ids"].split(lengths, dim=1)
        masks = batch["loss_mask"].split(lengths, dim=1)
        lengths[-1] -= batch["padding"]
        for ids, mask, n in zip(inputs, masks, lengths, strict=True):
            if n <= 0 or not mask[:, :n].any():
                continue
            # Keep sampled completions and their local prefix when a row exceeds the probe budget.
            ids = ids[:, max(0, n - max_length):n]
            yield {"input_ids": ids, "attention_mask": torch.ones_like(ids, dtype=torch.bool)}


class HFViewPolicyAdapter:
    """Stable ordinary leaves over live local masters. Attach Prime's scheduler to ``scheduler``."""

    def __init__(self, policy: nn.Module, config: CleanRLOptimConfig, *, hf_config=None):
        params = _policy_params(policy)
        if torch.distributed.is_initialized() and torch.distributed.get_world_size() != 1:
            raise ValueError("clean optimization requires one trainer rank")
        self.config = config
        self.device = next(policy.parameters()).device
        hf_config = deepcopy(policy.config if hf_config is None else hf_config)
        if hf_config.model_type not in ("llama", "qwen3") or getattr(hf_config, "quantization_config", None):
            raise ValueError("expected an unquantized dense Llama or Qwen3 policy")
        attention = "eager" if hf_config._attn_implementation == "eager" else "sdpa"
        # Real CPU initialization supplies RoPE buffers without perturbing the trainer's RNG.
        with torch.device("cpu"), torch.random.fork_rng(devices=[]):
            self.hf_view = AutoModelForCausalLM.from_config(
                hf_config, attn_implementation=attention, dtype=torch.float32)
        for module in self.hf_view.modules():
            for key, buf in module.named_buffers(recurse=False, remove_duplicate=False):
                if key not in module._non_persistent_buffers_set:
                    raise ValueError(f"unexpected persistent HF buffer: {key}")
                setattr(module, key, buf.to(self.device))

        names = {id(p): n for n, p in self.hf_view.named_parameters()}
        self._aliases = {n: names[id(p)] for n, p in self.hf_view.named_parameters(remove_duplicate=False)}
        self._spec = {n: (p.shape, p.stride()) for n, p in self.hf_view.named_parameters()}
        self._check_names(params)
        self._leaves = {}
        for name, canonical in self._aliases.items():
            if canonical not in self._leaves:
                self._leaves[canonical] = nn.Parameter(_local(params[canonical], canonical))
            parent, _, field = name.rpartition(".")
            setattr(self.hf_view.get_submodule(parent), field, self._leaves[canonical])
        self.bind_masters_and_grads(policy)
        self.inner = config.build(self.hf_view)
        self.scheduler = None
        self.probe_rng = torch.Generator(device=self.device).manual_seed(config.seed)
        self.task_index = 0
        self.pending_rollout = False
        self._last_rollout_batches = None

        groups = self.inner.param_groups
        grouped = [p for g in groups for p in g["params"]]
        if len(grouped) != len(self._leaves) or set(grouped) != set(self._leaves.values()):
            raise ValueError("optimizer must cover every unique master exactly once")
        self.group_counts = {
            _GROUPS[g["kind"]]: dict(tensors=len(g["params"]), numel=sum(p.numel() for p in g["params"]))
            for g in groups
        }

    def _check_names(self, params):
        if params.keys() != self._aliases.keys():
            raise ValueError(f"policy/HF name mismatch: {sorted(params.keys() ^ self._aliases.keys())}")
        if len({id(p) for p in params.values()}) != len(self._spec) or any(
                params[n] is not params[target] for n, target in self._aliases.items()):
            raise ValueError("policy/HF parameter ties differ")

    @torch.no_grad()
    def _check_storage(self, params):
        spans = []
        for name, leaf in self._leaves.items():
            p = params[name]
            if _storage(leaf) != _storage(_local(p, name)):
                raise RuntimeError(f"{name}: HF leaf does not share live master storage")
            if p.grad is not None and (leaf.grad is None or _storage(leaf.grad) != _storage(_local(p.grad, name))):
                raise RuntimeError(f"{name}: HF leaf does not share the current task gradient")
            spans.append((leaf.data_ptr(), leaf.data_ptr() + leaf.numel() * leaf.element_size()))
        spans.sort()
        if any(end > start for (_, end), (start, _) in zip(spans, spans[1:])):
            raise ValueError("distinct policy parameters have overlapping storage")

    @torch.no_grad()
    def bind_masters_and_grads(self, policy):
        """Run after loading or resharding; never retain an old local gradient."""
        params = _policy_params(policy)
        self._check_names(params)
        for name, leaf in self._leaves.items():
            p = params[name]
            master = _local(p, name)
            if (master.shape, master.stride()) != self._spec[name] or master.device != self.device:
                raise ValueError(f"{name}: unexpected master shape, stride or device")
            if _storage(leaf) != _storage(master):
                leaf.set_(master)
            leaf.grad = None if p.grad is None else _local(p.grad, name)
        self._check_storage(params)

    def start_task(self, policy, task_index: int):
        """Task zero anchors lazily. A repeated boundary after resume is a no-op."""
        if task_index == self.task_index:
            return
        if task_index != self.task_index + 1:
            raise ValueError("task boundaries must be consecutive")
        self.bind_masters_and_grads(policy)
        if isinstance(self.inner, OnlineFisherAnchor):
            self.inner.update_anchor(generator=self.probe_rng)
        self.task_index = task_index
        # In start-boundary mode wait for the incoming task's first accepted GRPO batch;
        # in end-boundary mode finish_task() already refreshed on the finishing task's final batch.
        self.pending_rollout = (
            self.config.refresh_source == "rollout" and self.config.rollout_boundary == "start"
        )

    def pre_step_refresh(self, probe_rng=None, *, micro_batches=None):
        if probe_rng is not None:
            self.probe_rng = probe_rng
        # Viveka probes use autograd.grad, leaving the bound task gradients intact.
        if self.config.refresh_source == "rollout":
            if not self.pending_rollout and not self.inner.needs_refresh():
                return False
            if micro_batches is None:
                raise ValueError("rollout refresh requires the current on-policy batch")
            beta = self.config.boundary_beta if self.pending_rollout else None
            self.inner.refresh_from_batches(
                rollout_contexts(micro_batches, self.config.probe_len), generator=self.probe_rng,
                beta=beta, max_tokens=self.config.probe_rows * self.config.probe_len)
            self.pending_rollout = False
            return True
        return isinstance(self.inner, Viveka) and self.inner.maybe_refresh(generator=self.probe_rng)

    def finish_task(self, policy, probe_rng=None) -> bool:
        """At task end, consolidate the finishing task's last live rollout batch (no cross-task replay)."""
        if probe_rng is not None:
            self.probe_rng = probe_rng
        if (self.config.refresh_source != "rollout" or self.config.rollout_boundary != "end"
                or not self._last_rollout_batches):
            return False
        self.bind_masters_and_grads(policy)
        self.inner.refresh_from_batches(
            self._last_rollout_batches, generator=self.probe_rng,
            beta=self.config.boundary_beta,
            max_tokens=self.config.probe_rows * self.config.probe_len,
        )
        self._last_rollout_batches = None
        return True

    def step_with_policy(self, policy, probe_rng=None, *, micro_batches=None):
        self.bind_masters_and_grads(policy)
        self.pre_step_refresh(probe_rng, micro_batches=micro_batches)
        if (self.config.refresh_source == "rollout" and self.config.rollout_boundary == "end"
                and micro_batches is not None):
            self._last_rollout_batches = [
                {k: v.detach().cpu() for k, v in batch.items()}
                for batch in rollout_contexts(micro_batches, self.config.probe_len)
            ]
        self.inner.step()
        self._check_storage(_policy_params(policy))
        self.inner.zero_grad(set_to_none=True)
        policy.zero_grad(set_to_none=True)

    def _manifest(self):
        # The source path can become step_N on resume. Hash the actual DCP masters
        # one tensor at a time, not the path or a reduced-precision publication.
        hf = self.hf_view.config.to_dict()
        hf.pop("_name_or_path", None)
        hf["attention"] = self.hf_view.config._attn_implementation
        names = {p: n for n, p in self._leaves.items()}
        groups = [(g["kind"], [names[p] for p in g["params"]]) for g in self.inner.param_groups]
        optim = asdict(self.config)
        if self.config.ref_kl_beta == 0.0:
            del optim["ref_kl_beta"]  # Preserve the original sidecar identity for unregularized runs.
        return dict(version=1, method=self.config.method, optim=optim,
                    config_hash=hashlib.sha256(json.dumps(hf, sort_keys=True).encode()).hexdigest(),
                    model_hash=master_digest(self.hf_view), names=list(self._aliases.items()), groups=groups,
                    scheduler=type(self.scheduler).__qualname__ if self.scheduler is not None else None)

    def save_sidecar(self, path, *, meta):
        """Synchronous save to step_N/trainer/clean_optim.pt before DCP commits .metadata."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        kind, keys, *rest = np.random.get_state()
        rng = dict(probe=self.probe_rng.get_state(), torch=torch.get_rng_state(),
                   python=random.getstate(), numpy=(kind, keys.tolist(), *rest))
        if self.device.type == "cuda":
            rng["cuda"] = torch.cuda.get_rng_state(self.device)
        payload = dict(meta=meta, manifest=self._manifest(), task_index=self.task_index, rng=rng,
                       pending_rollout=self.pending_rollout,
                       optimizer=self.inner.state_dict(),
                       scheduler=None if self.scheduler is None else self.scheduler.state_dict())
        payload = tree_map_only(torch.Tensor, lambda t: t.detach().cpu(), payload)
        _atomic_write(path, lambda f: torch.save(payload, f))
        checksum = _checksum(path).encode()
        _atomic_write(path.with_name(path.name + ".sha256"), lambda f: f.write(checksum))

    def load_sidecar(self, path, *, expected_meta):
        """Load only after DCP restored the policy and bind_masters_and_grads ran."""
        path = Path(path)
        if path.with_name(path.name + ".sha256").read_text() != _checksum(path):
            raise ValueError("clean optimizer sidecar checksum mismatch")
        data = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if data["meta"] != expected_meta or data["manifest"] != self._manifest():
            raise ValueError("clean optimizer metadata or manifest mismatch")
        groups = data["optimizer"]["param_groups"]
        if self.scheduler is not None:
            schedule = data["scheduler"]
            if (schedule["base_lrs"] != self.scheduler.base_lrs
                    or schedule["_last_lr"] != [g["lr"] for g in groups]):
                raise ValueError("inconsistent clean scheduler and optimizer group LRs")
        self.inner.load_state_dict(data["optimizer"])
        if self.scheduler is not None:
            self.scheduler.load_state_dict(data["scheduler"])
        self.task_index = data["task_index"]
        self.pending_rollout = data.get("pending_rollout", False)
        rng = data["rng"]
        self.probe_rng.set_state(rng["probe"])
        torch.set_rng_state(rng["torch"])
        random.setstate(rng["python"])
        np.random.set_state(rng["numpy"])
        if self.device.type == "cuda":
            torch.cuda.set_rng_state(rng["cuda"], self.device)


def evaluate_exact_base_kl(hf_view, base_model_cpu_or_device, eval_batches) -> float:
    """Token-weighted full-vocabulary KL(base || live FP32 policy), in nats."""
    if any(p.dtype != torch.float32 or isinstance(p, DTensor) for p in hf_view.parameters()):
        raise ValueError("exact KL requires ordinary FP32 training masters")
    return eval_lm_bpb_and_kl(hf_view, eval_batches, ref_model=base_model_cpu_or_device)["kl"]
