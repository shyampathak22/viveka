"""Token- and byte-weighted LM evaluation, continual transfer, and paired statistics."""

import math
from collections.abc import Mapping
from contextlib import ExitStack
from inspect import signature

import numpy as np
import torch

from .viveka import _ieee, _logits


def optimizer_memory_bytes(optimizer):
    """Count state tensors once per device/storage, charging aliases to their first key."""
    def tensors(value):
        if isinstance(value, torch.Tensor):
            yield value
        elif isinstance(value, (Mapping, list, tuple)):
            for item in value.values() if isinstance(value, Mapping) else value:
                yield from tensors(item)

    seen, by_key = set(), {}
    totals = {"gpu": 0, "cpu": 0}
    for state in optimizer.state.values():
        for key, value in state.items():
            for t in tensors(value):
                storage = (t.device, t.untyped_storage().data_ptr())
                if storage in seen:
                    continue
                seen.add(storage)
                device = "cpu" if t.device.type == "cpu" else "gpu"
                size = t.numel() * t.element_size()
                by_key.setdefault(key, {"gpu": 0, "cpu": 0})[device] += size
                totals[device] += size
    return dict(gpu_state_bytes=totals["gpu"], cpu_state_bytes=totals["cpu"],
                total_state_bytes=sum(totals.values()), by_key_bytes=by_key)


def compute_utf8_bytes(token_ids, tokenizer):
    """Decode each sequence jointly (a Unicode character can span tokens).
    BOS/EOS/padding and other special tokens have no textual byte mass.
    """
    if hasattr(token_ids, "tolist"):
        token_ids = token_ids.tolist()
    if len(token_ids) and isinstance(token_ids[0], (list, tuple)):
        return sum(compute_utf8_bytes(row, tokenizer) for row in token_ids)
    specials = set(getattr(tokenizer, "all_special_ids", ()))
    ids = [int(i) for i in token_ids if i >= 0 and i not in specials]
    if not ids:
        return 0
    params = signature(tokenizer.decode).parameters
    opts = {"skip_special_tokens": True, "clean_up_tokenization_spaces": False}
    if not any(p.kind == p.VAR_KEYWORD for p in params.values()):
        opts = {k: v for k, v in opts.items() if k in params}
    return len(tokenizer.decode(ids, **opts).encode("utf-8"))


def _eval_forward(model):
    overrides = {n: t.detach().float() for n, t in (*model.named_parameters(), *model.named_buffers())
                 if t.is_floating_point() and t.dtype != torch.float32}
    args = signature(model.forward).parameters
    cache = "past_key_values" in args and "use_cache" in args

    def chunks(ids, mask, width):
        # Score only one row at a time. On cached LMs even the forward logits
        # have at most width token rows. Uncached LMs need one full-row forward.
        past = None
        for start in range(0, ids.shape[1], width if cache else ids.shape[1]):
            end = min(start + width, ids.shape[1]) if cache else ids.shape[1]
            begin = start if past is not None else 0
            x = ids[:, begin:end]
            kwargs = {"attention_mask": mask[:, :end]} if "attention_mask" in args else {}
            if "use_cache" in args:
                kwargs["use_cache"] = cache
            if cache:
                kwargs["past_key_values"] = past
            out = (torch.func.functional_call(model, overrides, (x,), kwargs)
                   if overrides else model(x, **kwargs))
            z = _logits(out)[0, start-begin:].float()
            if cache:
                past = out.get("past_key_values") if isinstance(out, dict) else getattr(out, "past_key_values", None)
            for chunk in z.split(width):
                yield chunk
            del out, z
    return chunks


def _batch(batch, device):
    if isinstance(batch, Mapping):
        ids = batch["input_ids"]
        labels, mask = batch.get("labels", ids), batch.get("attention_mask")
    elif isinstance(batch, tuple):
        ids, labels = batch
        mask = None
    else:
        ids = labels = batch
        mask = None
    ids, labels = (torch.as_tensor(x, device=device, dtype=torch.long) for x in (ids, labels))
    mask = torch.ones_like(ids) if mask is None else torch.as_tensor(mask, device=device)
    if ids.ndim == 1:
        ids, labels, mask = ids[None], labels[None], mask[None]
    if ids.ndim != 2 or ids.shape != labels.shape or mask.shape != ids.shape:
        raise ValueError("expected aligned input_ids, labels and attention_mask of shape [batch, length]")
    return ids, labels, mask


@torch.no_grad()
def eval_lm_bpb_and_kl(model, batches, *, ref_model=None, ref_logprobs=None, tokenizer=None, device=None):
    """Score shifted labels at unmasked positions; -100 labels are ignored.

    Cached log probabilities are one [B,L,V] or [B,L-1,V] tensor per batch
    (prediction positions, before shifting), or a tensor with all dataset rows
    concatenated. Without text bytes, BPB is NaN; without a reference KL is None.
    """
    if ref_model is not None and ref_logprobs is not None:
        raise ValueError("supply either reference model or cached log probabilities")
    device = torch.device(device or next(model.parameters()).device)
    ref_device = next(ref_model.parameters()).device if ref_model is not None else device
    ref_iter = ref_rows = None
    next_row = 0
    if isinstance(ref_logprobs, (torch.Tensor, np.ndarray)) and ref_logprobs.ndim in (2, 3):
        ref_rows = torch.as_tensor(ref_logprobs)
        if ref_rows.ndim == 2:
            ref_rows = ref_rows[None]
    elif ref_logprobs is not None:
        ref_iter = iter(ref_logprobs)
    total_nll = total_kl = 0.
    ntokens = nbytes = 0
    width = 128
    with ExitStack() as stack:
        stack.enter_context(_ieee(device))
        if ref_device.type != device.type:
            stack.enter_context(_ieee(ref_device))
        for net in dict.fromkeys([model] if ref_model is None else [model, ref_model]):
            for mod in net.modules():
                stack.callback(setattr, mod, "training", mod.training)
            net.eval()
        forward = _eval_forward(model)
        ref_forward = (_eval_forward(ref_model) if ref_model is not None and ref_model is not model else forward)
        for batch in batches:
            ids, labels, mask = _batch(batch, device)
            cached = None
            if ref_rows is not None:
                cached = ref_rows[next_row:next_row+len(ids)]
                next_row += len(ids)
            elif ref_iter is not None:
                item = next(ref_iter, None)
                if item is None:
                    raise ValueError("too few cached reference batches")
                cached = torch.as_tensor(item)
            if cached is not None:
                if cached.ndim == 2:
                    cached = cached[None]
                if (cached.ndim != 3 or cached.shape[0] != len(ids)
                        or cached.shape[1] not in (ids.shape[1]-1, ids.shape[1])):
                    raise ValueError("reference log probabilities do not align with predictions")
            for i in range(len(ids)):
                ys = labels[i, 1:]
                valid = mask[i, :-1].bool() & mask[i, 1:].bool() & ys.ne(-100)
                count = int(valid.sum())
                if not count:
                    continue
                ntokens += count
                if tokenizer is not None:
                    # Don't join byte fragments across independently masked spans.
                    pos = valid.nonzero().flatten().cpu().numpy()
                    for span in np.split(pos, np.flatnonzero(np.diff(pos) != 1) + 1):
                        nbytes += compute_utf8_bytes(ys[span[0]:span[-1]+1], tokenizer)
                x, attention = ids[i:i+1, :-1], mask[i:i+1, :-1]
                other = (ref_forward(x.to(ref_device), attention.to(ref_device), width)
                         if ref_model is not None and ref_model is not model else None)
                start = 0
                for logits in forward(x, attention, width):
                    end = start + len(logits)
                    use = valid[start:end]
                    cur = logits[use].log_softmax(-1)
                    targets = ys[start:end][use]
                    total_nll -= cur.gather(-1, targets[:, None]).sum(dtype=torch.float64).item()
                    ref = None
                    if cached is not None:
                        ref = cached[i, start:end].to(device, torch.float32)[use]
                    elif ref_model is model:
                        ref = cur
                    elif other is not None:
                        ref = next(other).to(device)[use].log_softmax(-1)
                    if ref is not None:
                        if cur.shape != ref.shape:
                            raise ValueError("full reference and model vocabularies must match")
                        terms = torch.where(ref == -torch.inf, 0., ref.exp() * (ref - cur))
                        total_kl += terms.sum(dtype=torch.float64).item()
                    start = end
        if ref_iter is not None and next(ref_iter, None) is not None:
            raise ValueError("too many cached reference batches")
        if ref_rows is not None and next_row != len(ref_rows):
            raise ValueError("cached reference dataset length does not match batches")
    if not ntokens:
        raise ValueError("no scored next-token predictions")
    nll = total_nll / ntokens
    return dict(token_nll=nll, ppl=math.exp(nll) if nll < 709.78 else math.inf,
                bpb=total_nll / (math.log(2) * nbytes) if nbytes else math.nan,
                kl=total_kl / ntokens if ref_model is not None or ref_logprobs is not None else None,
                total_nats=total_nll, total_tokens=ntokens, total_utf8_bytes=nbytes)


class ContinualMatrix:
    """Higher-is-better task scores: base row, then one row per trained task."""

    def __init__(self, n_tasks=None, *, R=None, base_kl=None, anchor_scores=None):
        if R is None and n_tasks is not None and not isinstance(n_tasks, (int, np.integer)):
            R, n_tasks = n_tasks, None
        if R is None:
            if n_tasks is None or n_tasks < 1:
                raise ValueError("need a positive task count")
            R = np.full((n_tasks + 1, n_tasks), np.nan)
        self.R = np.array(R, dtype=float, copy=True)
        if self.R.ndim != 2 or self.R.shape[0] != self.R.shape[1] + 1 or not self.R.shape[1]:
            raise ValueError("R must be an (N+1) x N matrix")
        self.n_tasks = self.R.shape[1]
        if n_tasks is not None and n_tasks != self.n_tasks:
            raise ValueError("task count does not match R")
        self.base_kl = list(base_kl) if base_kl is not None else [None] * (self.n_tasks + 1)
        self.anchor_scores = list(anchor_scores) if anchor_scores is not None else [None] * (self.n_tasks + 1)
        if len(self.base_kl) != len(self.R) or len(self.anchor_scores) != len(self.R):
            raise ValueError("optional trajectories must have N+1 entries")

    def record(self, t, scores, *, base_kl=None, anchor_scores=None):
        if not 0 <= t <= self.n_tasks or np.shape(scores) != (self.n_tasks,):
            raise ValueError("expected one score per task at row t")
        self.R[t] = scores
        self.base_kl[t], self.anchor_scores[t] = base_kl, anchor_scores

    def overall_performance(self):
        return float(self.R[-1].mean())

    def backward_transfer(self):
        k = np.arange(self.n_tasks - 1)
        return float((self.R[-1, k] - self.R[k+1, k]).mean()) if len(k) else math.nan

    def forward_transfer(self):
        k = np.arange(1, self.n_tasks)
        return float((self.R[k, k] - self.R[0, k]).mean()) if len(k) else math.nan

    def per_task_retention(self, k):
        if not 0 <= k < self.n_tasks:
            raise IndexError(k)
        return self.R[:, k].tolist()


def _sample(values):
    a = np.asarray(values, dtype=float)
    if a.ndim != 1 or not len(a) or not np.isfinite(a).all():
        raise ValueError("expected a nonempty, finite 1-D sample")
    return a


def summarize_seeds(values, ci=0.95):
    from scipy import stats

    a = _sample(values)
    if not 0 < ci < 1:
        raise ValueError("ci must lie between 0 and 1")
    n, mean = len(a), float(a.mean())
    std = float(a.std(ddof=1)) if n > 1 else math.nan
    sem = std / math.sqrt(n)
    margin = float(stats.t.ppf((1+ci)/2, n-1) * sem) if n > 1 else math.nan
    return dict(mean=mean, std=std, sem=sem, ci_low=mean-margin, ci_high=mean+margin, n=n)


def paired_bootstrap_ci(a, b, n_boot=10000, ci=0.95, seed=0):
    """Percentile interval for the mean paired difference a-b."""
    a, b = _sample(a), _sample(b)
    if a.shape != b.shape or not 0 < ci < 1 or n_boot < 1:
        raise ValueError("invalid paired samples or bootstrap settings")
    delta, rng = a - b, np.random.default_rng(seed)
    means = np.empty(n_boot)
    block = max(1, 1_000_000 // len(a))
    for i in range(0, n_boot, block):
        size = min(block, n_boot-i)
        means[i:i+size] = delta[rng.integers(len(a), size=(size, len(a)))].mean(1)
    lo, hi = np.quantile(means, [(1-ci)/2, (1+ci)/2])
    return dict(mean=float(delta.mean()), ci_low=float(lo), ci_high=float(hi), n=len(a))


def paired_mcnemar(correct_a, correct_b):
    """Signed, uncorrected z statistic and exact two-sided binomial p-value."""
    from scipy import stats

    a, b = _sample(correct_a), _sample(correct_b)
    if a.shape != b.shape or not (np.isin(a, [0, 1]).all() and np.isin(b, [0, 1]).all()):
        raise ValueError("expected paired binary outcomes")
    n10, n01 = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    n = n10 + n01
    return dict(n10=n10, n01=n01, z=(n10-n01) / math.sqrt(n) if n else 0.,
                p=float(stats.binomtest(n10, n, 0.5).pvalue) if n else 1.)
