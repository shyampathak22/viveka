"""Representation and intervention probes for dense decoder-only transformers.

Batches are token IDs or mappings with input_ids, optional attention_mask and
unshifted labels (-100 ignores a target). Padding is removed before forwarding.
Layer indices are zero-based; residuals are *post-block*, before the final norm.
All interventions are temporary, including when a forward raises.
"""

import math
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from inspect import signature
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .metrics import _batch
from .model_mup import ModernTransformer, _rope_table, _rotate
from .viveka import _logits

Batch = Tensor | Mapping[str, Tensor] | tuple[Tensor, Tensor]
Batches = Iterable[Batch] | Tensor | Mapping[str, Tensor]
Rows = list[tuple[Tensor, Tensor]]
Report = dict[str, Any]


def _rows(batches: Batches) -> Rows:
    """Keep independent contexts separate, grouping only equal live lengths."""
    rows = []
    if isinstance(batches, (Tensor, Mapping)):
        batches = [batches]
    for batch in batches:
        ids, labels, mask = _batch(batch, "cpu")
        mask = mask.bool()
        if mask.all():
            if ids.numel():
                rows.append((ids, labels))
            continue
        lengths = mask.sum(1)
        for length in lengths.unique().tolist():
            if length:
                take = lengths == length
                rows.append(tuple(t[take][mask[take]].reshape(-1, length) for t in (ids, labels)))
    if not rows:
        raise ValueError("need at least one unmasked sequence")
    return rows


def _backbone(model: nn.Module) -> nn.Module:
    for name in ("model", "gpt_neox"):
        net = getattr(model, name, None)
        if hasattr(net, "layers"):
            return net
    if hasattr(model, "layers"):
        return model
    raise TypeError("expected ModernTransformer or a Llama, Qwen3 or GPTNeoX causal LM")


def _attn(block: nn.Module) -> nn.Module:
    for name in ("attn", "self_attn", "attention"):
        if hasattr(block, name):
            return getattr(block, name)
    raise TypeError("missing attention module")


def _down(block: nn.Module) -> nn.Linear:
    mlp = block.mlp
    return mlp.down_proj if hasattr(mlp, "down_proj") else mlp.dense_4h_to_h


def _device(model: nn.Module) -> torch.device:
    return next(model.parameters()).device


@contextmanager
def _eval(*models: nn.Module, attention: bool = False) -> Iterator[None]:
    with torch.no_grad(), ExitStack() as stack:
        for model in dict.fromkeys(models):
            for mod in model.modules():
                stack.callback(setattr, mod, "training", mod.training)
            model.eval()
            cfg = getattr(model, "config", None)
            if attention and hasattr(cfg, "_attn_implementation"):
                stack.callback(setattr, cfg, "_attn_implementation", cfg._attn_implementation)
                cfg._attn_implementation = "eager"
        yield


def _forward(net: nn.Module, ids: Tensor, *, attention: bool = False) -> Any:
    params = signature(net.forward).parameters
    kwargs = {"use_cache": False} if "use_cache" in params else {}
    if attention:
        variadic = any(p.kind == p.VAR_KEYWORD for p in params.values())
        for key in ("output_attentions", "return_dict"):
            if key in params or variadic:
                kwargs[key] = True
    return net(ids.to(_device(net)), **kwargs)


def _features(model: nn.Module, ids: Tensor,
              attention: Callable[[int, Tensor], None] | None = None) -> None:
    """Run just the decoder; deliver [B, heads, query, key] one layer at a time."""
    net = _backbone(model)
    if not isinstance(model, ModernTransformer):
        # Some lightweight wrappers only implement forward on the outer LM,
        # and expose attention weights on the attention modules alone.
        if getattr(type(net), "forward", None) in (None, nn.Module.forward):
            net = model
        if attention is None:
            _forward(net, ids)
            return
        blocks = _backbone(model).layers
        captured = {}

        def weights_hook(i: int, output: Any) -> None:
            if isinstance(output, tuple):
                for w in output[1:]:
                    if isinstance(w, Tensor) and w.ndim == 4 and w.shape[-2:] == (ids.size(1),) * 2:
                        captured[i] = w
                        break

        with ExitStack() as hooks:
            for i, block in enumerate(blocks):
                hooks.enter_context(_attn(block).register_forward_hook(
                    lambda m, args, out, index=i: weights_hook(index, out)))
            out = _forward(net, ids, attention=True)
        weights = out.get("attentions") if isinstance(out, Mapping) else getattr(out, "attentions", None)
        for i in range(len(blocks)):
            w = weights[i] if weights is not None and i < len(weights) else None
            if w is None:
                w = captured.get(i)
            if w is None:
                raise ValueError("attention weights unavailable; load with attn_implementation='eager'")
            attention(i, w)
        return

    # Same unpadded, no-cache path as ModernTransformer.forward, without the
    # vocabulary projection. Intercept the normalized Q/K actually sent to RoPE.
    ids = ids.to(_device(model))
    pos = torch.arange(ids.shape[1], device=ids.device)
    table = _rope_table(model.config, pos)
    h = model.embed_tokens(ids)
    for i, block in enumerate(model.layers):
        if attention is None:
            h, _ = block(h, table, None, None, False)
            continue
        attn = block.attn
        qk = []
        with ExitStack() as hooks:
            for mod in (attn.q_norm, attn.k_norm):
                hooks.enter_context(mod.register_forward_hook(lambda m, args, out: qk.append(out)))
            h, _ = block(h, table, None, None, False)
        q, k = (_rotate(z, table).to(h.dtype) for z in qk)
        if q.dtype in (torch.float16, torch.bfloat16):
            q, k = q.float(), k.float()
        k = k.repeat_interleave(attn.n_heads // attn.n_kv_heads, dim=1)
        scores = (q @ k.transpose(-2, -1)) * attn.scale
        scores.masked_fill_(pos[:, None] < pos, -torch.inf)
        attention(i, scores.softmax(-1))


def _residual(out: Tensor | tuple) -> Tensor:
    return out if isinstance(out, Tensor) else out[0]


def _gram(x: Tensor) -> Tensor:
    return x @ x.T if x.size(0) <= x.size(1) else x.T @ x


def participation_ratio(x: Tensor) -> float:
    """Centered sample-by-feature matrix PR; define zero variance to have rank 0."""
    x = x.double()
    g = _gram(x - x.mean(0))
    denom = g.square().sum()
    return float(g.trace().square() / denom) if denom else 0.0


def neuron_selectivity(activity: Tensor) -> dict[str, Tensor]:
    """[neurons, domains] mean magnitudes. Silent units get a uniform null share."""
    if activity.ndim != 2 or activity.shape[1] < 2 or (activity < 0).any() or not activity.isfinite().all():
        raise ValueError("expected nonnegative finite activity across at least two domains")
    a = activity.double()
    total = a.sum(1, keepdim=True)
    p = torch.where(total > 0, a / total, 1 / a.size(1))
    entropy = (-torch.special.xlogy(p, p).sum(1) / math.log(a.size(1))).clamp(0, 1)
    return dict(shares=p, entropy=entropy, selectivity=1 - entropy, top_share=p.amax(1))


def ridge_probe_accuracy(groups: Sequence[Tensor], *, folds: int = 5, ridge: float = 0.1) -> float:
    """Out-of-fold accuracy on sequence means, with contiguous stratified folds.

    Dual ridge on one-hot responses with an unpenalized intercept. The penalty
    is relative to the training mean squared radius, so scale is immaterial.
    """
    if len(groups) < 2 or not 0 < ridge < math.inf:
        raise ValueError("need multiple domains and a positive ridge penalty")
    folds = min(folds, min(map(len, groups)))
    if folds < 2:
        raise ValueError("need at least two folds and two sequences per domain")
    x = torch.cat(list(groups)).double()
    y = torch.cat([torch.full((len(g),), i, device=x.device) for i, g in enumerate(groups)])
    split = torch.cat([torch.arange(len(g), device=x.device) * folds // len(g) for g in groups])
    targets = F.one_hot(y, len(groups)).double()
    correct = 0
    for i in range(folds):
        train = split != i
        center, prior = x[train].mean(0), targets[train].mean(0)
        z = x[train] - center
        kernel = z @ z.T
        penalty = ridge * kernel.diagonal().mean()
        if penalty > 0:
            kernel.diagonal().add_(penalty)
            alpha = torch.linalg.solve(kernel, targets[train] - prior)
            scores = ((x[~train] - center) @ z.T) @ alpha + prior
        else:
            scores = prior
        correct += int((scores.argmax(-1) == y[~train]).sum())
    return correct / len(y)


@dataclass
class _DomainLayer:
    pooled: list[Tensor] = field(default_factory=list)
    tokens: list[Tensor] = field(default_factory=list)
    activity: Tensor | None = None
    energy: float = 0.0
    peak: float = 0.0
    n_tokens: int = 0
    sink: float = 0.0
    queries: int = 0

    def add_hidden(self, h: Tensor, samples: int) -> None:
        if h.dtype in (torch.float16, torch.bfloat16):
            h = h.float()
        self.pooled.append(h.mean(1).cpu())
        n = min(samples, h.size(1))
        # Midpoints of equal-width strata, deterministic across both optimizers.
        idx = (2 * torch.arange(n, device=h.device) + 1) * h.size(1) // (2 * n)
        self.tokens.append(h.index_select(1, idx).flatten(0, 1).cpu())
        self.peak = max(self.peak, float(h.abs().amax()))
        self.energy += float(h.square().sum(dtype=torch.float64))
        self.n_tokens += h.size(0) * h.size(1)

    def add_mlp(self, a: Tensor) -> None:
        mag = a.abs().sum((0, 1), dtype=torch.float64).cpu()
        self.activity = mag if self.activity is None else self.activity + mag

    def add_attention(self, w: Tensor) -> None:
        mass = w[:, :, 1:, 0]  # Exclude the compulsory self-attention of query 0.
        self.sink += float(mass.sum(dtype=torch.float64))
        self.queries += mass.numel()


def _geometry(group: Sequence[_DomainLayer]) -> dict[str, float]:
    pooled = torch.cat([x for g in group for x in g.pooled])
    tokens = torch.cat([x for g in group for x in g.tokens])
    n = sum(g.n_tokens for g in group) * pooled.size(1)
    rms = math.sqrt(sum(g.energy for g in group) / n)
    queries = sum(g.queries for g in group)
    if not queries:
        raise ValueError("position-0 attention requires sequences longer than one token")
    return dict(token_pr=participation_ratio(tokens), sequence_pr=participation_ratio(pooled),
                position0_mass=sum(g.sink for g in group) / queries,
                outlier_ratio=max(g.peak for g in group) / rms if rms else 0.0)


def _domain_metrics(group: Sequence[_DomainLayer], activity: Tensor,
                    folds: int, ridge: float, return_neurons: bool) -> Report:
    stats = neuron_selectivity(activity)
    result = dict(
        **_geometry(group),
        probe_accuracy=ridge_probe_accuracy([torch.cat(g.pooled) for g in group], folds=folds, ridge=ridge),
        entropy=float(stats["entropy"].mean()), selectivity=float(stats["selectivity"].mean()),
        top_share_gt_040=float((stats["top_share"] > 0.40).double().mean()),
        top_share_gt_050=float((stats["top_share"] > 0.50).double().mean()),
        silent_fraction=float((activity.sum(1) == 0).double().mean()),
    )
    if return_neurons:
        result["neurons"] = {k: v.tolist() for k, v in stats.items()}
    return result


def analyze_domain_representations(
    model: nn.Module, domain_batches: Mapping[str, Batches], *, held_out: str | None = "bio",
    tokens_per_sequence: int = 16, folds: int = 5, ridge: float = 0.1, return_neurons: bool = True,
) -> Report:
    """Domain selectivity, centered PR, held-out ridge accuracy and sink/outlier statistics.

    The trained-domain denominator excludes `held_out`. Additionally report the
    full-domain analysis and each domain separately. Only token PR is subsampled.
    Neuron arrays follow the domain order in the corresponding metadata.
    """
    trained = [d for d in domain_batches if d != held_out]
    domains = trained + ([held_out] if held_out in domain_batches else [])
    if len(trained) < 2 or tokens_per_sequence < 1:
        raise ValueError("need two trained domains and positive tokens_per_sequence")
    blocks = _backbone(model).layers
    data = {d: [_DomainLayer() for _ in blocks] for d in domains}
    with _eval(model, attention=True):
        for d, group in data.items():
            with ExitStack() as hooks:
                for block, acc in zip(blocks, group, strict=True):
                    hooks.enter_context(block.register_forward_hook(
                        lambda m, args, out, a=acc: a.add_hidden(_residual(out), tokens_per_sequence)))
                    hooks.enter_context(_down(block).register_forward_pre_hook(
                        lambda m, args, a=acc: a.add_mlp(args[0])))
                for ids, _ in _rows(domain_batches[d]):
                    _features(model, ids, lambda i, w: group[i].add_attention(w))

    layers = []
    for i in range(len(blocks)):
        group = [data[d][i] for d in domains]
        activity = torch.stack([g.activity / g.n_tokens for g in group], dim=1)
        row = dict(layer=i, per_domain={
            d: dict(**_geometry([g]), mean_abs_activity=float(activity[:, j].mean()))
            for j, (d, g) in enumerate(zip(domains, group, strict=True))
        })
        n = len(trained)
        row["trained"] = _domain_metrics(group[:n], activity[:, :n], folds, ridge, return_neurons)
        if n < len(domains):
            row["all"] = _domain_metrics(group, activity, folds, ridge, return_neurons)
        if return_neurons:
            row["mean_abs_activity"] = activity.tolist()
        layers.append(row)
    counts = {d: sum(map(len, data[d][0].pooled)) for d in domains}
    return dict(domains=domains, trained_domains=trained, sequences=counts,
                tokens={d: data[d][0].n_tokens for d in domains},
                tokens_per_sequence=tokens_per_sequence, folds=min(folds, *counts.values()),
                ridge=ridge, layers=layers)


def linear_cka(x: Tensor, y: Tensor, *, debiased: bool = True) -> float | None:
    """Exact linear CKA over aligned rows; None for zero self-HSIC.

    With debiasing, use the unbiased HSIC U-statistic in all three terms.
    The common factor 1/(n*(n-3)) cancels. Negative estimates are possible.
    """
    n = len(x)
    if x.ndim != 2 or y.ndim != 2 or n != len(y) or n < (4 if debiased else 2):
        raise ValueError("need aligned matrices with >=4 rows for debiased CKA (>=2 otherwise)")
    x, y = x.double(), y.double().to(x.device)
    x, y = x - x.mean(0), y - y.mean(0)

    def hsic(a: Tensor, b: Tensor) -> Tensor:
        if n <= min(a.size(1), b.size(1)):
            value = ((a @ a.T) * (b @ b.T)).sum()
        else:
            value = (a.T @ b).square().sum()
        if debiased:
            u, v = a.square().sum(1), b.square().sum(1)
            value += (u.sum() * v.sum() / (n - 1) - n * u.dot(v)) / (n - 2)
        return value

    xx, yy = hsic(x, x), hsic(y, y)
    if xx <= 0 or yy <= 0:
        return None
    return float((hsic(x, y) / (xx * yy).sqrt()).clamp(-1, 1))


def _residuals(model: nn.Module, rows: Rows) -> list[list[Tensor]]:
    blocks = _backbone(model).layers
    values = [[] for _ in blocks]
    with ExitStack() as hooks:
        for block, buf in zip(blocks, values, strict=True):
            hooks.enter_context(block.register_forward_hook(
                lambda m, args, out, b=buf: b.append(_residual(out).flatten(0, 1).cpu())))
        for ids, _ in rows:
            _features(model, ids)
    return values


def dual_prompt_cka(base_model: nn.Module, adapted_model: nn.Module,
                    base_batches: Batches, task_batches: Batches, *,
                    debiased: bool = True) -> dict[str, list[float | None]]:
    """Token-level CKA per layer, pooling all live rows *before* centering."""
    result = {}
    with _eval(base_model, adapted_model):
        for name, batches in (("base", base_batches), ("task", task_batches)):
            rows = _rows(batches)
            left, right = (_residuals(model, rows) for model in (base_model, adapted_model))
            result[name] = [linear_cka(torch.cat(x), torch.cat(y), debiased=debiased)
                            for x, y in zip(left, right, strict=True)]
            del left, right
    return result


def _mlp_values(model: nn.Module, ids: Tensor) -> list[Tensor]:
    values = []
    with ExitStack() as hooks:
        for block in _backbone(model).layers:
            hooks.enter_context(_down(block).register_forward_pre_hook(
                lambda m, args: values.append(args[0].flatten(0, 1))))
        _features(model, ids)
    return values


def mlp_neuron_cooption(base_model: nn.Module, adapted_model: nn.Module,
                        base_batches: Batches, task_batches: Batches) -> list[Report]:
    """Rank by base-text E|a0|. Attribute signed-activation difference energy
    to those same quartiles on each prompt set. Zero shift gives four zeros.
    """
    blocks = _backbone(base_model).layers
    activity = [torch.zeros(_down(b).in_features, dtype=torch.float64) for b in blocks]
    shifts = {name: [torch.zeros_like(a) for a in activity] for name in ("base", "task")}
    n = 0
    with _eval(base_model, adapted_model):
        for name, batches in (("base", base_batches), ("task", task_batches)):
            for ids, _ in _rows(batches):
                if name == "base":
                    n += ids.numel()
                left = _mlp_values(base_model, ids)
                right = _mlp_values(adapted_model, ids)
                for i, (a, b) in enumerate(zip(left, right, strict=True)):
                    if name == "base":
                        activity[i] += a.abs().sum(0, dtype=torch.float64).cpu()
                    delta = b.double() - a.to(b.device, torch.float64)
                    shifts[name][i] += delta.square().sum(0, dtype=torch.float64).cpu()
                del left, right
    result = []
    for i, a in enumerate(activity):
        bins = a.argsort(stable=True).tensor_split(4)
        row = dict(layer=i, counts=[len(q) for q in bins],
                   base_mean_abs=[float(a[q].mean() / n) if len(q) else None for q in bins])
        for name, energy in shifts.items():
            total = float(energy[i].sum())
            row[name] = dict(shift_energy=total, fractions=[
                float(energy[i][q].sum()) / total if total else 0.0 for q in bins])
        result.append(row)
    return result


def _repeated_tokens(model: nn.Module, repeats: int, length: int, seed: int,
                     bos_id: int | None, special_ids: Iterable[int]) -> Tensor:
    cfg = model.config
    excluded = set(special_ids)
    for name in ("bos_token_id", "eos_token_id", "pad_token_id", "unk_token_id", "sep_token_id"):
        v = getattr(cfg, name, None)
        if v is not None:
            excluded.update(v if isinstance(v, (list, tuple)) else [v])
    if bos_id is None:
        bos_id = getattr(cfg, "bos_token_id", None)
    if bos_id is None:
        bos_id = getattr(cfg, "eos_token_id", None) or 0
        if isinstance(bos_id, (list, tuple)):
            bos_id = bos_id[0]
    excluded.add(bos_id)
    valid = torch.tensor([i for i in range(cfg.vocab_size) if i not in excluded])
    length = min(length, len(valid), (getattr(cfg, "max_position_embeddings", 2 * length + 1) - 1) // 2)
    if not 0 <= bos_id < cfg.vocab_size or repeats < 1 or length < 2:
        raise ValueError("need a valid BOS, positive repeats and at least two distinct ordinary tokens")
    gen = torch.Generator().manual_seed(seed)
    a = torch.stack([valid[torch.randperm(len(valid), generator=gen)[:length]] for _ in range(repeats)])
    return torch.cat([a.new_full((repeats, 1), bos_id), a, a], dim=1)


def induction_head_score(base_model: nn.Module, adapted_model: nn.Module, *,
                         repeats: int = 8, length: int = 32, seed: int = 0,
                         bos_id: int | None = None, special_ids: Iterable[int] = ()) -> Report:
    """Shared [BOS,A,A] with distinct tokens within A. Exclude the wraparound
    pair: for i=0..m-2, score query 1+m+i attending to key 2+i.
    Pass tokenizer.all_special_ids to exclude additional tokenizer-specific IDs.
    """
    ids = _repeated_tokens(base_model, repeats, length, seed, bos_id, special_ids)
    length = (ids.size(1) - 1) // 2
    result = dict(length=length, repeats=repeats, seed=seed, bos_id=int(ids[0, 0]))
    with _eval(base_model, adapted_model, attention=True):
        for name, model in (("base", base_model), ("adapted", adapted_model)):
            scores = []

            def collect(i: int, w: Tensor) -> None:
                idx = torch.arange(length - 1, device=w.device)
                scores.append(w[:, :, 1 + length + idx, 2 + idx].double().mean((0, 2)).tolist())

            _features(model, ids, collect)
            result[name] = scores
    result["delta"] = (torch.tensor(result["adapted"], dtype=torch.float64)
                       - torch.tensor(result["base"], dtype=torch.float64)).tolist()
    return result


def _predictions(model: nn.Module, rows: Rows) -> Iterator[tuple[Tensor, Tensor]]:
    """Only scored next-token positions. Keep the vocabulary dimension intact."""
    for ids, labels in rows:
        y = labels[:, 1:].to(_device(model))
        live = y.ne(-100)
        if live.any():
            z = _logits(_forward(model, ids[:, :-1]))
            yield z[live], y[live]


def _score(model: nn.Module, rows: Rows, reference: list[Tensor] | None = None) -> float:
    """Mean NLL, or exact forward KL(reference || model), in nats/token."""
    total, count = 0.0, 0
    for i, (z, y) in enumerate(_predictions(model, rows)):
        for start in range(0, len(y), 128):
            s = slice(start, start + 128)
            logp = z[s].double().log_softmax(-1)
            if reference is None:
                total += float(F.nll_loss(logp, y[s], reduction="sum"))
            else:
                logq = reference[i][s].to(z.device, torch.float64).log_softmax(-1)
                total += float((logq.exp() * (logq - logp)).sum())
        count += len(y)
    if not count:
        raise ValueError("need at least one scored next token")
    return total / count


@contextmanager
def _revert(base: nn.Module, adapted: nn.Module) -> Iterator[None]:
    """Restore by copy, never by subtracting/re-adding a rounded delta."""
    with torch.no_grad(), ExitStack() as restore:
        for name, p in adapted.named_parameters():
            source = base.get_parameter(name)
            restore.callback(p.copy_, p.detach().clone())
            p.copy_(source)
        yield


def _projection_inputs(model: nn.Module, block: nn.Module, rows: Rows) -> dict[str, list[Tensor]]:
    """Bound working memory to one block, sharing Q/K/V and gate/up inputs."""
    inputs = {}
    with ExitStack() as hooks:
        for name, mod in block.named_modules():
            if isinstance(mod, nn.Linear):
                inputs[name + ".weight"] = []
                hooks.enter_context(mod.register_forward_pre_hook(
                    lambda m, args, buf=inputs[name + ".weight"]: buf.append(args[0])))
        for ids, _ in rows:
            _features(model, ids)
    return inputs


def _top_basis(x: Tensor, k: int) -> Tensor:
    """Right singular vectors of the *uncentered* projection inputs, omitting null modes."""
    x = x.double()
    _, s, vh = torch.linalg.svd(x, full_matrices=False)
    tol = max(x.shape) * torch.finfo(s.dtype).eps * s[0]
    return vh[:k][s[:k] > tol].T.contiguous()


def _delta_moments(base: nn.Module, adapted: nn.Module, inputs: dict[str, list[Tensor]],
                   top_k: int) -> dict[str, tuple[float, float, float, float]]:
    """Per parameter: total energy, matrix energy, fourth moment, projection energy."""
    moments = {}
    bases = {}
    for name, p in adapted.named_parameters():
        w = p.double() - base.get_parameter(name).to(p.device, torch.float64)
        energy = float(w.square().sum())
        if not energy or w.ndim != 2:
            moments[name] = (energy, 0., 0., 0.)
            continue
        key = tuple(id(x) for x in inputs[name])
        if key not in bases:
            x = torch.cat([v.reshape(-1, v.size(-1)) for v in inputs[name]])
            bases[key] = _top_basis(x.to(p.device), top_k)
        projected = float((w @ bases[key]).square().sum())
        moments[name] = (energy, energy, float(_gram(w).square().sum()), projected)
    return moments


def layer_component_knockout(base_model: nn.Module, adapted_model: nn.Module,
                             base_batches: Batches, task_batches: Batches, *,
                             top_k: int = 16) -> Report:
    """Individual block, attention and MLP reversions. Component swaps include
    internal norms/biases but leave block-level norms to the full-block swap.

    L2 includes all parameters. PR is for the block diagonal direct sum of
    matrix deltas. Overlap = sum ||dW V_k||² / sum ||dW||², with each linear's
    *own* base input basis. Both are zero for an empty matrix update.
    """
    if top_k < 1:
        raise ValueError("top_k must be positive")
    base, task = _rows(base_batches), _rows(task_batches)
    blocks = _backbone(base_model).layers
    adapted = _backbone(adapted_model).layers
    records = []
    with _eval(base_model, adapted_model):
        reference = [z.cpu() for z, _ in _predictions(base_model, base)]
        task_loss = _score(adapted_model, task)
        base_kl = _score(adapted_model, base, reference)
        for i, (b, a) in enumerate(zip(blocks, adapted, strict=True)):
            if {k: p.shape for k, p in b.named_parameters()} != {k: p.shape for k, p in a.named_parameters()}:
                raise ValueError(f"incompatible block {i}")
            inputs = _projection_inputs(base_model, b, base)
            moments = _delta_moments(b, a, inputs, top_k)
            del inputs
            names = {p: name for name, p in a.named_parameters()}
            for kind, src, dst in (("block", b, a), ("attn", _attn(b), _attn(a)), ("mlp", b.mlp, a.mlp)):
                values = [moments[names[p]] for p in dst.parameters()]
                l2, e, fourth, projected = map(sum, zip(*values, strict=True))
                increase = reduction = 0.0
                if l2:
                    with _revert(src, dst):
                        increase = _score(adapted_model, task) - task_loss
                        reduction = base_kl - _score(adapted_model, base, reference)
                records.append(dict(
                    layer=i, component=kind, task_loss_increase=increase,
                    base_kl_reduction=reduction, delta_l2=math.sqrt(l2),
                    delta_effective_rank=e * e / fourth if fourth else 0.0,
                    subspace_overlap_top_k=min(1., projected / e) if e else 0.0,
                ))
    return dict(task_loss=task_loss, base_kl=base_kl, top_k=top_k, knockouts=records)


def analyze_posttrain_mechanisms(base_model: nn.Module, adapted_model: nn.Module,
                                 base_batches: Batches, task_batches: Batches, *,
                                 top_k: int = 16, debiased: bool = True,
                                 bos_id: int | None = None, special_ids: Iterable[int] = (),
                                 induction_length: int = 32, repeats: int = 8, seed: int = 0) -> Report:
    """Run all paired probes on the same frozen, replayable prompt sets."""
    base, task = _rows(base_batches), _rows(task_batches)
    args = (base_model, adapted_model, base, task)
    return dict(
        layer_component_knockout=layer_component_knockout(*args, top_k=top_k),
        dual_prompt_cka=dual_prompt_cka(*args, debiased=debiased),
        mlp_neuron_cooption=mlp_neuron_cooption(*args),
        induction_head_score=induction_head_score(base_model, adapted_model, bos_id=bos_id,
            special_ids=special_ids, length=induction_length, repeats=repeats, seed=seed),
    )


def _update_cosine(before: nn.Module, after: nn.Module, final: nn.Module) -> float | None:
    dot = aa = bb = 0.0
    for name, p in after.named_parameters():
        a = p.double() - before.get_parameter(name).to(p.device, torch.float64)
        b = final.get_parameter(name).to(p.device, torch.float64) - p.double()
        dot += float((a * b).sum())
        aa += float(a.square().sum())
        bb += float(b.square().sum())
    return dot / math.sqrt(aa * bb) if aa and bb else None


def _ablation_map(model: nn.Module, rows: dict[str, Rows],
                  neurons: Mapping[int, Sequence[int]] | None,
                  heads: Mapping[int, Sequence[int]] | None) -> Report:
    losses = {name: _score(model, batches) for name, batches in rows.items()}
    blocks = _backbone(model).layers
    nheads = getattr(model.config, "num_attention_heads", None) or model.config.n_heads
    result = []
    for i, block in enumerate(blocks):
        attn = _attn(block)
        out = attn.o_proj if hasattr(attn, "o_proj") else attn.dense
        down = _down(block)
        for kind, proj, size, selected in (("mlp", down, down.in_features, neurons),
                                            ("head", out, nheads, heads)):
            width = proj.in_features // size
            for j in range(size) if selected is None else selected.get(i, ()):
                if not 0 <= j < size:
                    raise ValueError(f"invalid {kind} index {j} in layer {i}")

                def zero_unit(m: nn.Module, args: tuple) -> tuple:
                    x = args[0].clone()
                    x[..., j * width:(j + 1) * width] = 0
                    return (x, *args[1:])

                with proj.register_forward_pre_hook(zero_unit):
                    change = {name: _score(model, batches) - losses[name] for name, batches in rows.items()}
                result.append(dict(layer=i, unit=kind, index=j, loss_increase=change))
    return dict(losses=losses, interventions=result)


def analyze_circuit_reclamation(
    checkpoints: Sequence[nn.Module | Mapping[str, Tensor]], task2_batches: Batches,
    later_batches: Batches, *, model_factory: Callable[[], nn.Module] | None = None,
    neurons: Mapping[int, Sequence[int]] | None = None,
    heads: Mapping[int, Sequence[int]] | None = None,
) -> Report:
    """Checkpoints [after task 1, after task 2, ..., after task T], T >= 3.

    Supply loaded models or state dicts and a factory for fresh models. Score
    one-at-a-time zero ablations *before* down/output projections on both sets
    of prompts at 2 and T. Optional layer -> indices maps restrict costly scans;
    None scans all units and {} skips that kind. The cosine uses all block
    parameters and is undefined (None) for either zero displacement.
    """
    if len(checkpoints) < 3:
        raise ValueError("need checkpoints after task 1, task 2 and a later task")

    def load(ckpt: nn.Module | Mapping[str, Tensor]) -> nn.Module:
        if isinstance(ckpt, nn.Module):
            return ckpt
        if model_factory is None:
            raise ValueError("state dicts require a model_factory")
        model = model_factory()
        model.load_state_dict(ckpt)
        return model

    before, after, final = (load(checkpoints[i]) for i in (0, 1, -1))
    rows = dict(task2=_rows(task2_batches), later=_rows(later_batches))
    with _eval(before, after, final):
        layers = [_backbone(m).layers for m in (before, after, final)]
        cosines = [_update_cosine(*triplet) for triplet in zip(*layers, strict=True)]
        return dict(update_cosine=cosines, after_task2=_ablation_map(after, rows, neurons, heads),
                    final=_ablation_map(final, rows, neurons, heads))
