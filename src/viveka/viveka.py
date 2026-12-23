"""Single-device, displacement-triggered self-Fisher optimization for causal LMs."""

import ctypes
import math
from collections.abc import Mapping
from contextlib import ExitStack, contextmanager
from inspect import signature
from typing import Literal

import gc
import numpy as np
import torch
from torch import nn

_LIBC = None
try:
    _LIBC = ctypes.CDLL("libc.so.6")
except OSError:
    pass


def target_linears(model):
    """Hidden dense projections, named as in model.named_modules()."""
    excluded = {model.get_input_embeddings().weight, model.get_output_embeddings().weight}
    return {name: mod for name, mod in model.named_modules()
            if isinstance(mod, nn.Linear) and mod.weight not in excluded
            and name.rsplit(".", 1)[-1] not in ("lm_head", "embed_out")}


def _groups(model, lr, aux_lr, param_groups):
    matrices = {n: m.weight for n, m in target_linears(model).items() if m.weight.requires_grad}
    hidden = set(matrices.values())
    trainable = {p for p in model.parameters() if p.requires_grad}
    if not trainable:
        raise ValueError("model has no trainable parameters")
    if param_groups is None:
        aux_lr = lr if aux_lr is None else aux_lr
        aux_2d = [p for p in model.parameters() if p.requires_grad and p not in hidden and p.ndim >= 2]
        norm_1d = [p for p in model.parameters() if p.requires_grad and p not in hidden and p.ndim < 2]
        param_groups = [
            dict(name="matrix", kind="matrix", params=list(dict.fromkeys(matrices.values())), lr=lr),
        ]
        if aux_2d:
            param_groups.append(dict(name="aux_2d", kind="aux_2d", params=aux_2d, lr=aux_lr))
        if norm_1d:
            param_groups.append(dict(name="norm_1d", kind="norm_1d", params=norm_1d, lr=aux_lr, weight_decay=0.0))
    groups = []
    seen = set()
    for spec in param_groups:
        group = dict(spec, params=list(spec["params"]))
        group.setdefault("lr", lr * group.get("lr_scale", 1.0))
        group.setdefault("lr_scale", group["lr"] / lr if lr else 1.0)
        if not math.isfinite(group["lr"]) or group["lr"] < 0:
            raise ValueError("group lr must be finite and nonnegative")
        if "weight_decay" in group and not (0 <= group["weight_decay"] < math.inf):
            raise ValueError("invalid group weight_decay")
        for p in group["params"]:
            if p in seen or p not in trainable:
                raise ValueError("each trainable model parameter must appear in exactly one group")
            seen.add(p)
        groups.append(group)
    if seen != trainable:
        raise ValueError("parameter groups omit trainable parameters")
    return matrices, groups


@contextmanager
def _ieee(device):
    """Exclude outer AMP and reduced-precision FP32 matmul modes."""
    with ExitStack() as stack:
        stack.enter_context(torch.autocast(device.type, enabled=False))
        if device.type in ("cuda", "cpu"):
            backend = torch.backends.cuda if device.type == "cuda" else torch.backends.mkldnn
            matmul = getattr(backend, "matmul", None)
            if hasattr(matmul, "fp32_precision"):
                old = matmul.fp32_precision
                if old != "ieee":
                    matmul.fp32_precision = "ieee"
                    stack.callback(setattr, matmul, "fp32_precision", old)
            elif device.type == "cuda":
                old = torch.backends.cuda.matmul.allow_tf32
                torch.backends.cuda.matmul.allow_tf32 = False
                stack.callback(setattr, torch.backends.cuda.matmul, "allow_tf32", old)
        yield


def _basis(cov, previous=None):
    if previous is None:
        cov = 0.5 * (cov + cov.T)
        try:
            eig, q = torch.linalg.eigh(cov)
            ok = bool(torch.isfinite(eig).all() and torch.isfinite(q).all())
        except torch._C._LinAlgError:
            ok = False
        if not ok:
            # Rank-deficient or tiny-scale Grams can fail FP32 eigh or emit silent NaNs.
            c_cpu = cov.detach().to("cpu", torch.float64)
            c_cpu = 0.5 * (c_cpu + c_cpu.T)
            scale = float(c_cpu.diagonal().abs().max())
            if not math.isfinite(scale) or scale == 0.0:
                q = torch.eye(cov.shape[0], dtype=cov.dtype, device=cov.device)
                return q, torch.zeros(cov.shape[0], dtype=cov.dtype, device=cov.device)
            eps = max(scale * 1e-6, 1e-12)
            eig, q = torch.linalg.eigh(c_cpu + eps * torch.eye(c_cpu.shape[0], dtype=torch.float64))
            eig = (eig - eps).clamp_min_(0).to(cov)
            q = q.to(cov)
        return q.flip([1]), eig.flip([0]).clamp_min_(0)
    q, _ = torch.linalg.qr(cov @ previous.to(cov))
    eig = (q * (cov @ q)).sum(0).clamp_min_(0)
    if not (torch.isfinite(q).all() and torch.isfinite(eig).all()):
        return _basis(cov, None)
    return q, eig


def _median_product(factors):
    """Lower median over all Kronecker products without materializing them.

    Products of two FP32 eigenvalues are exactly representable in float64.
    Binary-search positive IEEE bit patterns (ordered like the real values)
    for the rank threshold, then round once to the gate's FP32 precision.
    """
    pairs = [(f["r"].detach().cpu().double().numpy(), np.sort(f["s"].detach().cpu().double().numpy()))
             for f in factors]
    size = sum(len(r)*len(s) for r, s in pairs)
    zero_count = sum(np.count_nonzero(r == 0)*len(s) for r, s in pairs)
    pairs = [(r[r > 0], s) for r, s in pairs if np.any(r > 0)]
    if zero_count > (size-1)//2:
        return 0.
    lo = 0
    hi = int(np.float64(max(r.max()*s[-1] for r, s in pairs)).view(np.uint64))
    while lo < hi:
        mid = (lo+hi)//2
        value = np.uint64(mid).view(np.float64)
        count = zero_count + sum(np.searchsorted(s, value/r, side="right").sum() for r, s in pairs)
        if count > (size-1)//2:
            hi = mid
        else:
            lo = mid+1
    return float(np.float32(np.uint64(lo).view(np.float64)))


def _logits(out):
    if isinstance(out, torch.Tensor):
        return out
    return out["logits"] if isinstance(out, dict) else out.logits


def _flat(tensor):
    return tensor.detach().reshape(-1, tensor.shape[-1]).float()


def _smoothed_unigram(total):
    q = (total / total.sum()).clamp_min_(torch.finfo(total.dtype).eps / len(total))
    return q.div_(q.sum())


def _live_batches(batches, batch_rows, max_tokens, pad_id, token_budget=None):
    """Compact valid tokens per sequence, never joining separate causal contexts."""
    if isinstance(batches, (torch.Tensor, Mapping)):
        batches = (batches,)
    for batch in batches:
        ids = batch["input_ids"] if isinstance(batch, Mapping) else batch
        mask = batch.get("attention_mask") if isinstance(batch, Mapping) else None
        if not isinstance(ids, torch.Tensor) or ids.ndim != 2 or ids.is_floating_point():
            raise ValueError("expected [batch, length] integer token IDs")
        if mask is not None:
            if mask.shape != ids.shape:
                raise ValueError("attention_mask must match input_ids")
            mask = mask.to(device=ids.device, dtype=torch.bool)
        elif pad_id is not None:
            mask = ids != pad_id

        # Only group rows of equal valid length. Padding must not contribute
        # even to the forward activation Grams, or to the sampled labels.
        rows = []
        for i, row in enumerate(ids):
            if mask is not None:
                row = row[mask[i]]
            row = row[:max_tokens]
            if not row.numel():
                continue
            over_budget = token_budget is not None and (len(rows) + 1) * len(row) > token_budget
            if rows and (len(rows) == batch_rows or len(rows[0]) != len(row) or over_budget):
                yield torch.stack(rows)
                rows.clear()
            rows.append(row)
            max_tokens -= row.numel()
            if not max_tokens:
                break
        if rows:
            yield torch.stack(rows)
        if not max_tokens:
            return


class _Probe:
    def __init__(self, model, linears, direct, amp, park):
        self.model, self.linears, self.direct = model, linears, direct
        self.embed, self.head = model.get_input_embeddings(), model.get_output_embeddings()
        self.amp = amp
        self.vocab = self.head.weight.shape[0]
        self.device = self.head.weight.device
        size = sum(4 * (m.out_features**2 + m.in_features**2) for m in linears.values())
        cov_device = "cpu" if park or size > 16 * 1024**3 else self.device
        self.A = {m.weight: torch.zeros(m.in_features, m.in_features, dtype=torch.float32, device=cov_device)
                  for m in linears.values()}
        self.G = {m.weight: torch.zeros(m.out_features, m.out_features, dtype=torch.float32, device=cov_device)
                  for m in linears.values()}
        self.diag = {p: torch.zeros_like(p, dtype=torch.float32) for p in direct}
        if self.head.weight.requires_grad:
            self.diag[self.head.weight] = torch.zeros_like(self.head.weight, dtype=torch.float32)
        if self.embed.weight.requires_grad:
            self.embed_g2 = torch.zeros(self.embed.weight.shape[1], dtype=torch.float32, device=self.device)
        self.overrides = {n: t.detach().float().requires_grad_(t.requires_grad)
                          for n, t in (*model.named_parameters(), *model.named_buffers())
                          if t.is_floating_point() and t.dtype != torch.float32}
        names = {p: n for n, p in model.named_parameters()}
        self.inputs = [self.overrides.get(names[p], p) for p in direct]
        args = signature(model.forward).parameters
        self.cache = "past_key_values" in args and "use_cache" in args
        self.kwargs = {"use_cache": False} if "use_cache" in args else {}

    def forward(self, ids, **kwargs):
        with ExitStack() as stack:
            if self.amp == "bf16":
                stack.enter_context(torch.autocast(self.device.type, dtype=torch.bfloat16))

                def head_fp32(_mod, args):
                    stack.enter_context(torch.autocast(self.device.type, enabled=False))
                    return (args[0].float(), *args[1:])

                stack.enter_context(self.head.register_forward_pre_hook(head_fp32, prepend=True))
            if self.overrides:
                return torch.func.functional_call(self.model, self.overrides, (ids,), kwargs)
            return self.model(ids, **kwargs)

    def logits(self, ids):
        z = _logits(self.forward(ids, **self.kwargs))
        if z.shape != (*ids.shape, self.vocab):
            raise ValueError("expected one full-vocabulary prediction per input token")
        return z.float()

    @torch.no_grad()
    def unigram(self, prior, rows, length, gen):
        q = prior
        for _ in range(3 if prior is None else 1):
            if q is None:
                q = torch.full((self.vocab,), 1 / self.vocab, device=self.device, dtype=torch.float32)
            ids = torch.multinomial(q, rows * length, True, generator=gen).view(rows, length)
            z = self.logits(ids)
            bulk = z[:, 1:] if length > 1 else z
            total = torch.zeros_like(q)
            for chunk in bulk.reshape(-1, self.vocab).split(256):
                total.add_(chunk.softmax(-1).sum(0))
            q = _smoothed_unigram(total)
        return q

    @torch.no_grad()
    def sample(self, q, rows, length, ctx, gen):
        ctx = min(ctx, length)
        segments = torch.empty((math.ceil(rows * length / ctx), ctx), device=self.device, dtype=torch.long)
        segments[:, 0] = torch.multinomial(q, len(segments), True, generator=gen)
        for batch in segments.split(64):
            past = None
            for pos in range(1, ctx):
                if self.cache:
                    ids = batch[:, :pos] if past is None else batch[:, pos-1:pos]
                    out = self.forward(ids, past_key_values=past, use_cache=True)
                    past = out.get("past_key_values") if isinstance(out, dict) else getattr(out, "past_key_values", None)
                else:
                    out = self.forward(batch[:, :pos], **self.kwargs)
                probs = _logits(out)[:, -1].float().softmax(-1)
                batch[:, pos:pos+1] = torch.multinomial(probs, 1, generator=gen)
                del out, probs
        return segments.flatten()[:rows * length].reshape(rows, length)

    @staticmethod
    def gram(acc, value):
        x = _flat(value)
        with torch.autocast(x.device.type, enabled=False):
            active = acc.to(x.device)
            active.addmm_(x.T, x)
            if active is not acc:
                acc.copy_(active)

    def linear_hook(self, param):
        def hook(_mod, args, out):
            self.gram(self.A[param], args[0])
            self.activations.append((param, out))
        return hook

    def head_hook(self, _mod, args, out):
        self.h, self.raw = _flat(args[0]), out

    @torch.enable_grad()
    def batch(self, ids, gen):
        self.activations = []
        z = self.logits(ids)
        logp = z.reshape(-1, self.vocab).log_softmax(-1)
        if self.head.weight.requires_grad:
            # For pointwise transformations after the head (e.g. a μP
            # multiplier or tanh soft-cap), include their local Jacobian.
            jac = None if z is self.raw else torch.autograd.grad(z.sum(), self.raw, retain_graph=True)[0].detach()
            with torch.no_grad():
                h2 = self.h.square()
                diag = self.diag[self.head.weight]
                for start in range(0, self.vocab, 4096):
                    cols = slice(start, start + 4096)
                    p = logp[:, cols].exp()
                    variance = p * (1 - p)
                    if jac is not None:
                        variance.mul_(jac.reshape_as(logp)[:, cols].square())
                    diag[cols].addmm_(variance.T, h2)
        labels = torch.cat([torch.multinomial(v.exp(), 1, generator=gen) for v in logp.detach().split(256)])
        targets = [value for _, value in self.activations] + self.inputs
        if targets:
            grads = torch.autograd.grad(logp.gather(1, labels).sum(), targets, allow_unused=True)
            for (param, _), grad in zip(self.activations, grads):
                if grad is None:
                    continue
                if param is None:
                    self.embed_g2.add_(_flat(grad).square().sum(0))
                else:
                    self.gram(self.G[param], grad)
            for param, grad in zip(self.direct, grads[len(self.activations):], strict=True):
                if grad is not None:
                    self.diag[param].addcmul_(grad.float(), grad.float())
        self.activations.clear()
        self.raw = None

    def collect(self, ids, q, batch_rows, gen):
        self.collect_batches(ids.split(batch_rows), gen, q)

    def collect_batches(self, batches, gen, q=None):
        """Accumulate one pass, estimating the input unigram when not supplied."""
        tokens = 0
        if q is None:
            counts = torch.zeros(self.vocab, dtype=torch.float32, device=self.device)
        with ExitStack() as hooks:
            for mod in self.linears.values():
                hooks.enter_context(mod.register_forward_hook(self.linear_hook(mod.weight)))
            if self.embed.weight.requires_grad:
                hooks.enter_context(self.embed.register_forward_hook(
                    lambda mod, args, out: self.activations.append((None, out))))
            if self.head.weight.requires_grad:
                hooks.enter_context(self.head.register_forward_hook(self.head_hook))
            for batch in batches:
                if q is None:
                    batch = batch.to(device=self.device, dtype=torch.long)
                    counts.index_add_(0, batch.flatten(), counts.new_ones(batch.numel()))
                self.batch(batch, gen)
                tokens += batch.numel()
        if not tokens:
            raise ValueError("Fisher refresh requires at least one unmasked token")
        if q is None:
            q = _smoothed_unigram(counts)
        for acc in (self.A, self.G, self.diag):
            for value in acc.values():
                value.div_(tokens)
        if self.embed.weight.requires_grad:
            g2 = self.embed_g2.div_(tokens)
            if self.embed.weight in self.diag:
                self.diag[self.embed.weight].addr_(q, g2)
            else:
                self.diag[self.embed.weight] = torch.outer(q, g2)
        return q


class Viveka(torch.optim.Optimizer):
    """Rotated Adam with self-Fisher gates. ``step`` checks the path trigger.

    The default probe draws independent ancestral segments of up to 16 tokens
    (cached when supported); ctx_len=1 selects the IID control. ``lr`` in an
    explicit group is the effective LR; ``lr_scale`` is scheduler metadata.
    ``transport_v`` carries diagonal second moments into each new active frame;
    the first moment already lives in parameter coordinates.
    """

    _compact_basis = True

    def __init__(self, model, lr=1e-3, *, param_groups=None, aux_lr=None, weight_decay=0.0,
                 beta1=0.9, beta2=0.95, eps=1e-8, v_floor=0.5, mu=10.0, p=1.0,
                 tau_mem=0.05, refresh_geo_tol=0.05, scale_mode="mean",
                 probe_rows=16, probe_len=128, probe_ctx_len=16, probe_batch_size=4,
                 probe_sampler=None, probe_amp=None, park_basis_on_cpu=False,
                 fisher_mode: Literal["evolving", "fixed", "accumulated"] = "evolving",
                 gate_control: Literal["none", "shuffled", "inverted", "random_basis"] = "none",
                 control_seed: int = 0, transport_v: bool = True):
        if fisher_mode not in ("evolving", "fixed", "accumulated"):
            raise ValueError("unknown fisher_mode")
        if gate_control not in ("none", "shuffled", "inverted", "random_basis"):
            raise ValueError("unknown gate_control")
        if probe_amp not in (None, "bf16", "fp32") or scale_mode not in ("mean", "median"):
            raise ValueError("unknown probe precision or scale mode")
        if not all(0 <= v < math.inf for v in (lr, v_floor, mu, p, weight_decay)):
            raise ValueError("invalid learning rate, gate or regularization setting")
        if not (0 <= beta1 < 1 and 0 <= beta2 < 1 and all(0 < v < math.inf for v in (eps, tau_mem, refresh_geo_tol))):
            raise ValueError("invalid moment or refresh setting")
        if not all(isinstance(n, int) and n > 0 for n in (probe_len, probe_rows, probe_batch_size, probe_ctx_len)):
            raise ValueError("probe sizes must be positive integers")
        self.model, self.probe_sampler = model, probe_sampler
        if len({p.device for p in model.parameters()}) != 1:
            raise ValueError("Viveka requires a single-device model")
        self.matrices, groups = _groups(model, lr, aux_lr, param_groups)
        self.linears = {n: m for n, m in target_linears(model).items() if n in self.matrices}
        embed, head = model.get_input_embeddings().weight, model.get_output_embeddings().weight
        if len(embed) != len(head):
            raise ValueError("input and output token vocabularies must match")
        special = {*self.matrices.values(), embed, head}
        self.direct = {p: n for n, p in model.named_parameters() if p.requires_grad and p not in special}
        self._indices = {p: i for i, p in enumerate(model.parameters()) if p.requires_grad}
        self._first = next(iter(self._indices))
        groups[0].update(geo_drift=0., n_refreshes=0, lambda_scale=None, tau_mem=tau_mem,
                         refresh_geo_tol=refresh_geo_tol, fisher_mode=fisher_mode, gate_control=gate_control,
                         control_seed=control_seed, probe_len=probe_len, probe_rows=probe_rows, probe_amp=probe_amp,
                         probe_batch_size=probe_batch_size, probe_ctx_len=probe_ctx_len, scale_mode=scale_mode,
                         park_basis_on_cpu=park_basis_on_cpu, transport_v=transport_v)
        super().__init__(groups, dict(lr=lr, weight_decay=weight_decay, beta1=beta1, beta2=beta2, eps=eps,
                                      v_floor=v_floor, mu=mu, p=p))
        self._gate_cache = {}

    @property
    def lambda_scale(self):
        return self.param_groups[0]["lambda_scale"]

    @property
    def geo_drift(self):
        return self.param_groups[0]["geo_drift"]

    @property
    def n_refreshes(self):
        return self.param_groups[0]["n_refreshes"]

    @property
    def unigram(self):
        return self.state.get(self._first, {}).get("unigram")

    def needs_refresh(self):
        cfg = self.param_groups[0]
        return not self.n_refreshes or (cfg["fisher_mode"] != "fixed" and self.geo_drift >= cfg["refresh_geo_tol"])

    def maybe_refresh(self, model=None, *, generator=None):
        if self.needs_refresh():
            self.refresh_curvature(model, generator=generator)
            return True
        return False

    def _probe(self, generator, *, batches=None, max_tokens=None):
        cfg = self.param_groups[0]
        rows, length, batch = cfg["probe_rows"], cfg["probe_len"], cfg["probe_batch_size"]
        modes = [(m, m.training) for m in self.model.modules()]
        try:
            self.model.eval()
            probe = _Probe(self.model, self.linears, self.direct, cfg["probe_amp"], cfg["park_basis_on_cpu"])
            if max_tokens is not None:
                pad_id = getattr(probe.embed, "padding_idx", None)
                if pad_id is None:
                    pad_id = getattr(getattr(self.model, "config", None), "pad_token_id", None)
                stream = _live_batches(batches, batch, max_tokens, pad_id, token_budget=batch * length)
                return probe, probe.collect_batches(stream, generator)
            q = probe.unigram(self.unigram, min(rows, batch), length, generator)
            if self.probe_sampler is None:
                ids = probe.sample(q, rows, length, cfg["probe_ctx_len"], generator)
            else:
                ids = self.probe_sampler(self.model, q, rows, length, generator)
                if ids.shape != (rows, length) or ids.dtype != torch.long or ids.device != q.device:
                    raise ValueError("probe_sampler must return [rows, length] long IDs on the model device")
            probe.collect(ids, q, batch, generator)
        finally:
            for mod, mode in modes:
                mod.training = mode
        return probe, q

    def _refresh_beta(self, beta, zero_drift):
        """Return the old-factor weight, or None to skip the probe."""
        if beta is not None and not 0 <= beta < 1:
            raise ValueError("beta must be in [0, 1)")
        cfg = self.param_groups[0]
        if not self.n_refreshes:
            return 0.
        if cfg["fisher_mode"] == "fixed":
            return None
        if beta is not None:
            return beta
        if cfg["fisher_mode"] == "accumulated":
            return self.n_refreshes / (self.n_refreshes + 1)
        decay = math.exp(-self.geo_drift / cfg["tau_mem"])
        return zero_drift if decay == 1 else decay

    @torch.no_grad()
    def refresh_curvature(self, model=None, *, generator=None, beta=None, force=False):
        """Self-probe with optional old-factor weight ``beta`` in [0, 1).

        Without an override, accumulated mode averages observations equally;
        evolving mode uses exp(-geo_drift / tau_mem) and skips zero drift
        unless forced, in which case it retains half the old factors.
        Fixed geometry never refreshes after initialization.
        """
        if model is not None and model is not self.model:
            raise ValueError("optimizer and probe must use the same model")
        beta = self._refresh_beta(beta, .5 if force else None)
        if beta is not None:
            self._refresh(beta, generator)

    @torch.no_grad()
    def refresh_from_batches(self, batches, *, generator=None, beta=None, max_tokens=2048):
        """Estimate true Fisher on up to ``max_tokens`` live tokens, without replay.

        Consume [B, L] ID tensors or mappings with input_ids and optional
        attention_mask once. An explicit mask takes precedence over padding IDs.
        Only factors and a smoothed empirical unigram survive the pass.
        ``beta`` weights the old factors; defaults are equal observation weights
        in accumulated mode and exp(-geo_drift / tau_mem) in evolving mode
        (0.7 at zero drift). An initialized fixed Fisher consumes no batches.
        """
        if not isinstance(max_tokens, int) or max_tokens <= 0:
            raise ValueError("max_tokens must be a positive integer")
        beta = self._refresh_beta(beta, .7)
        if beta is not None:
            self._refresh(beta, generator, batches=batches, max_tokens=max_tokens)

    def _refresh(self, beta, generator, **probe_kwargs):
        with _ieee(self._first.device):
            # Release stale control gates before allocating probe covariances.
            self._gate_cache.clear()
            self._commit_probe(*self._probe(generator, **probe_kwargs), beta)

    def _commit_probe(self, probe, q, beta):
        """Update live geometry layer-by-layer to keep peak host RAM bounded."""
        cfg = self.param_groups[0]
        transport = cfg.get("transport_v", True)
        linear_factors = []
        diag_params = []
        for param in list(probe.A):
            a = probe.A.pop(param).to(param.device, torch.float32)
            g = probe.G.pop(param).to(param.device, torch.float32)
            st = self.state[param]
            if beta and "A" in st:
                a.lerp_(st.pop("A").to(a), beta)
                g.lerp_(st.pop("G").to(g), beta)
            else:
                st.pop("A", None)
                st.pop("G", None)
            # Ordered QR tracks the Fisher frame. Adam uses the active frame,
            # which can be different under the random-basis control.
            prev_u, prev_v = st.pop("Ur", None), st.pop("Vs", None)
            u, r = _basis(g, st.pop("true_Ur", prev_u))
            v, s = _basis(a, st.pop("true_Vs", prev_v))
            dest = "cpu" if cfg["park_basis_on_cpu"] else param.device
            # FP16 round-trips break orthogonality and hence variance conservation.
            compact = self._compact_basis and (not transport or cfg["fisher_mode"] == "fixed")
            dtype = torch.float16 if param.is_cuda and compact else torch.float32
            st["r"], st["s"] = r.to(dest), s.to(dest)
            if cfg["fisher_mode"] != "fixed" or not param.is_cuda:
                cov_dtype = torch.bfloat16 if param.is_cuda else torch.float32
                st["A"], st["G"] = a.to("cpu", cov_dtype), g.to("cpu", cov_dtype)
            del a, g
            if cfg["gate_control"] == "random_basis":
                st["true_Ur"], st["true_Vs"] = u.to(dest, dtype), v.to(dest, dtype)
                gen = torch.Generator(device=param.device).manual_seed(cfg["control_seed"] + self._indices[param])
                u, v = self._haar(u, gen), self._haar(v, gen)
            if transport and "exp_avg_sq" in st and prev_u is not None and prev_v is not None:
                # The diagonal of the rotated diagonal covariance, without
                # materializing its Kronecker change of basis. _refresh is IEEE FP32.
                left = (u.T @ prev_u.to(u)).square_()
                right = (v.T @ prev_v.to(v)).square_()
                second = st["exp_avg_sq"]
                second.copy_((left @ second @ right.T).clamp_min_(0))
                del left, right, second
            del prev_u, prev_v
            st["Ur"], st["Vs"] = u.to(dest, dtype), v.to(dest, dtype)
            del u, v
            linear_factors.append(st)
        for param in list(probe.diag):
            diag = probe.diag.pop(param)
            st = self.state[param]
            old = st.pop("lambda_diag", None)
            if beta and old is not None:
                diag.lerp_(old, beta)
            del old
            st["lambda_diag"] = diag
            diag_params.append((param, st))
        del probe
        if linear_factors and cfg["scale_mode"] == "mean":
            trace = sum(float(f["r"].double().sum() * f["s"].double().sum()) for f in linear_factors)
            scale = trace / sum(f["r"].numel() * f["s"].numel() for f in linear_factors)
        elif linear_factors:
            scale = _median_product(linear_factors)
        else:
            diagonals = [st["lambda_diag"].flatten() for _, st in diag_params]
            scale = (float(torch.cat(diagonals).median()) if cfg["scale_mode"] == "median" else
                     sum(float(d.sum(dtype=torch.float64)) for d in diagonals) / sum(d.numel() for d in diagonals))
        if scale == 0:
            active_trace = 0.0
            active_numel = 0
            for f in linear_factors:
                t = float(f["r"].double().sum() * f["s"].double().sum())
                if t > 0:
                    active_trace += t
                    active_numel += f["r"].numel() * f["s"].numel()
            for p, st in diag_params:
                t = float(st["lambda_diag"].sum(dtype=torch.float64))
                if t > 0:
                    active_trace += t
                    active_numel += p.numel()
            scale = active_trace / active_numel if active_numel else 1.0
        if not math.isfinite(scale):
            raise FloatingPointError("nonfinite Fisher scale")
        self.state[self._first]["unigram"] = q
        cfg.update(lambda_scale=scale, geo_drift=0., n_refreshes=self.n_refreshes + 1)
        self._gate_cache.clear()
        if cfg["park_basis_on_cpu"]:
            gc.collect()
            if _LIBC is not None:
                _LIBC.malloc_trim(0)

    @staticmethod
    def _haar(example, gen):
        q, r = torch.linalg.qr(torch.randn(example.shape, device=example.device, dtype=torch.float32, generator=gen))
        return q * torch.where(r.diagonal() < 0, -1, 1)

    def _lambda(self, param):
        st = self.state[param]
        if "lambda_diag" in st:
            return st["lambda_diag"]
        return torch.outer(st["r"].to(param.device), st["s"].to(param.device))

    def _gate(self, lam, group):
        if group["mu"] == 0:
            return torch.ones_like(lam)
        return (1 + group["mu"] * (lam / max(self.lambda_scale, 1e-30)).pow(group["p"])).reciprocal()

    def gate_tensor(self, param):
        """Full coordinate gate (including the requested alignment control)."""
        group = next(g for g in self.param_groups if any(p is param for p in g["params"]))
        return self._controlled_gate(param, group)

    def _controlled_gate(self, param, group):
        cfg = self.param_groups[0]
        kind = cfg["gate_control"]
        key = (param, kind, cfg["control_seed"], group["mu"], group["p"])
        if key in self._gate_cache:
            return self._gate_cache[key]
        park = cfg["park_basis_on_cpu"]
        lam = self._lambda(param)
        if park:
            lam = lam.detach().cpu()
        gate = self._gate(lam, group)
        if kind == "shuffled":
            gen = torch.Generator(device=lam.device).manual_seed(cfg["control_seed"] + self._indices[param])
            idx = torch.randperm(param.numel(), device=lam.device, generator=gen)
            gate = gate.flatten()[idx].view_as(param)
        elif kind == "inverted":
            order = torch.argsort(lam.flatten(), stable=True)
            gate.flatten()[order] = gate.flatten()[order.flip([0])]
        else:
            return gate
        self._gate_cache[key] = gate
        return gate

    def precond_factors(self):
        return {name: dict(Q_L=st["Ur"], Q_R=st["Vs"], eig_L=st["r"], eig_R=st["s"])
                for name, p in self.matrices.items() if "Ur" in (st := self.state.get(p, {}))}

    @torch.no_grad()
    def snapshot_fisher_stats(self, top_k=16):
        """CPU copies; top columns carry their ordered-QR indices. Diagonals
        include top coordinates and row means rather than full vocab grids.
        """
        if top_k < 1 or not self.n_refreshes:
            raise ValueError("initialize curvature and request at least one top mode")
        meta = dict(lambda_scale=self.lambda_scale, n_refreshes=self.n_refreshes, geo_drift=self.geo_drift)
        out = {}
        for name, p in self.matrices.items():
            st = self.state[p]
            f = dict(meta)
            for eig, basis in (("r", "Ur"), ("s", "Vs")):
                f[eig] = st[eig].detach().to("cpu", copy=True)
                idx = f[eig].argsort(descending=True, stable=True)[:top_k]
                vectors = st.get("true_" + basis, st[basis])
                f[basis + "_top"] = vectors[:, idx.to(vectors.device)].float().cpu()
                f[basis + "_indices"] = idx
            out[name] = f
        for name, p in self.model.named_parameters():
            d = self.state.get(p, {}).get("lambda_diag")
            if d is not None:
                vals, idx = d.flatten().topk(min(top_k, d.numel()))
                out[name] = dict(meta, mean=d.mean().item(), max=vals[0].item(), shape=tuple(d.shape),
                                 diag_top=vals.cpu(), diag_indices=idx.cpu(),
                                 row_mean=(d.reshape(len(d), -1).mean(1) if d.ndim else d.reshape(1)).cpu().clone())
        return out

    def load_state_dict(self, state_dict):
        # Native Optimizer loading casts every tensor to the parameter dtype
        # and device, including FP32 task moments and CPU-parked covariances.
        states = state_dict["state"]
        transport = self.param_groups[0]["transport_v"]
        super().load_state_dict(dict(state_dict, state={}))
        self.param_groups[0].setdefault("transport_v", transport)  # pre-transport checkpoints
        park = self.param_groups[0]["park_basis_on_cpu"]
        for saved, group in zip(state_dict["param_groups"], self.param_groups, strict=True):
            for i, p in zip(saved["params"], group["params"], strict=True):
                for key, value in states.get(i, {}).items():
                    if isinstance(value, torch.Tensor):
                        host = key in ("A", "G") or park and key in (
                            "Ur", "Vs", "true_Ur", "true_Vs", "r", "s", "theta_ref")
                        value = value.to("cpu" if host else p.device, copy=True)
                    self.state[p][key] = value
        self._gate_cache.clear()

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        self.maybe_refresh()
        with torch.autocast(self._first.device.type, enabled=False):
            length2 = torch.zeros((), device=self._first.device, dtype=torch.float32)
            for group in self.param_groups:
                for param in group["params"]:
                    if param.grad is not None:
                        self._step_param(param, group, length2)
            self.param_groups[0]["geo_drift"] += float(length2.sqrt())
        return loss

    def _step_param(self, param, group, length2):
        st, grad = self.state[param], param.grad.float()
        b1, b2 = group["beta1"], group["beta2"]
        if "step" not in st:
            st.update(step=0, exp_avg=torch.zeros_like(grad), exp_avg_sq=torch.zeros_like(grad))
        st["step"] += 1
        m = st["exp_avg"].lerp_(grad, 1 - b1)
        matrix = "Ur" in st
        if matrix:
            u, v = st["Ur"].to(grad), st["Vs"].to(grad)
            grad, m = u.T @ grad @ v, u.T @ m @ v
        second = st["exp_avg_sq"].mul_(b2).addcmul_(grad, grad, value=1-b2)
        bc1, bc2 = 1 - b1**st["step"], 1 - b2**st["step"]
        floor = second.mean() * (group["v_floor"]**2 / bc2)
        lam = self._lambda(param)
        ctrl = self.param_groups[0]["gate_control"]
        gates = self._controlled_gate(param, group) if ctrl in ("shuffled", "inverted") else None
        chunks = (Ellipsis,) if matrix or param.ndim < 2 else (slice(i, i+4096) for i in range(0, len(param), 4096))
        for rows in chunks:
            gate = gates[rows].to(grad.device, non_blocking=True) if gates is not None else self._gate(lam[rows], group)
            step = (m[rows] / bc1) / (second[rows] / bc2 + floor).sqrt_().add_(group["eps"])
            step.mul_(gate).mul_(-group["lr"])
            delta = u @ step @ v.T if matrix else step
            # Include decay and actual native rounding, including zero moves
            # on BF16/FP16 weights. Do not accumulate fictitious path length.
            before = param[rows].to(torch.float32, copy=True)
            if group["weight_decay"]:
                param[rows].mul_(1 - group["lr"] * group["weight_decay"])
            param[rows].add_(delta)
            actual = param[rows].float() - before
            if matrix:
                if ctrl == "random_basis":
                    u, v = st["true_Ur"].to(grad), st["true_Vs"].to(grad)
                actual = u.T @ actual @ v
            length2.add_((lam[rows] * actual.square()).sum())
