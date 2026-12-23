"""Shared optimizer, schedule and calibration rules for all experiments."""

import math
from collections import defaultdict

import numpy as np
from torch.optim.lr_scheduler import LambdaLR

from .baselines import AdamW, CoNaturalGradient, Muon, OnlineFisherAnchor, SOAP, SubspaceTuning
from .model_mup import mup_param_groups
from .viveka import Viveka


class _FP32Muon(Muon):
    """The baseline's CUDA kernel explicitly casts to BF16. Keep the same
    five Newton–Schulz iterations and spectral scaling in FP32 for this harness.
    Momentum, auxiliary parameters and preconditioner probes retain Muon semantics.
    """

    def _matrix_direction(self, st, grad, group):
        if not grad.is_cuda:
            return super()._matrix_direction(st, grad, group)
        if "buffer" not in st:
            st["buffer"] = grad.new_zeros(grad.shape)
        momentum = group["momentum"]
        buf = st["buffer"].mul_(momentum).add_(grad)
        lookahead = grad.add(buf, alpha=momentum)
        tall = grad.shape[0] > grad.shape[1]
        x = lookahead.T if tall else lookahead
        x = x / (x.norm() + 1e-7)
        for _ in range(5):
            gram = x @ x.T
            x = 3.4445 * x + (-4.775 * gram + 2.0315 * (gram @ gram)) @ x
        ratio = grad.shape[0] / grad.shape[1]
        scale = math.sqrt(ratio if group["spectral_mup_scale"] else max(1., ratio))
        return (x.T if tall else x) * scale


def log_lr_grid(low: float, high: float, n_points: int = 7) -> list[float]:
    if not 0 < low <= high < math.inf or n_points < 1:
        raise ValueError("expected finite positive ordered endpoints and at least one point")
    return [float(f"{lr:.3g}") for lr in np.geomspace(low, high, n_points)]


def build_optimizer(name, model, *, lr, aux_lr_ratio=1.0, weight_decay=0.0, mup=False, **kwargs):
    name = name.lower()
    if name == "conatural_adam":
        name = "conatural"
        kwargs["use_adam_norm"] = True
    classes = dict(adamw=AdamW, muon=_FP32Muon, soap=SOAP, anchor=OnlineFisherAnchor, viveka=Viveka,
                   sst=SubspaceTuning, conatural=CoNaturalGradient)
    if name not in classes:
        raise ValueError(f"unknown optimizer {name!r}")
    if not all(0 <= x < math.inf for x in (lr, aux_lr_ratio, weight_decay)):
        raise ValueError("LR, auxiliary ratio and weight decay must be finite and nonnegative")
    groups = None
    if mup:
        convention = {"anchor": "adamw", "sst": "adamw", "conatural": "viveka"}.get(name, name)
        groups = mup_param_groups(model, base_lr=lr, aux_lr_ratio=aux_lr_ratio,
                                  weight_decay=weight_decay, optimizer=convention)
    return classes[name](model, lr=lr, aux_lr=lr * aux_lr_ratio, param_groups=groups,
                         weight_decay=weight_decay, **kwargs)


def make_cosine_scheduler(optimizer, total_steps, warmup_steps=0, min_lr_ratio=0.1):
    """One multiplier shared by all groups; the last actual update reaches
    the floor (unless the whole run is warmup). Stage restarts use initial_lr.
    """
    if total_steps < 1 or warmup_steps < 0 or not 0 <= min_lr_ratio <= 1:
        raise ValueError("invalid schedule length or LR floor")
    warmup = min(warmup_steps, total_steps)

    def multiplier(index):
        if index < warmup:
            return (index + 1) / warmup
        # The last warmup update already reached peak LR.
        start = max(0, warmup - 1)
        if total_steps == 1:
            return 1.0
        progress = min((index - start) / max(1, total_steps - 1 - start), 1.0)
        return min_lr_ratio + (1 - min_lr_ratio) * (1 + math.cos(math.pi * progress)) / 2

    return LambdaLR(optimizer, lr_lambda=multiplier)


def select_best_lr(records, *, metric="val_bpb", lower_is_better=True):
    """Return the LR with best mean calibration metric over its seed records.
    Ties prefer the smaller LR. Pass one architecture/optimizer configuration.
    """
    scores = defaultdict(list)
    for record in records:
        if str(record.get("split", "calibration")).lower() not in ("calibration", "val", "validation", "dev", "eval"):
            raise ValueError("LR selection requires held-out calibration records")
        lr, value = float(record["lr"]), float(record[metric])
        if not math.isfinite(value) or not 0 < lr < math.inf:
            raise ValueError("nonfinite calibration metric or invalid LR")
        scores[lr].append(value)
    if not scores:
        raise ValueError("no calibration records")
    sign = 1 if lower_is_better else -1
    return min(scores, key=lambda lr: (sign * np.mean(scores[lr]), lr))


def match_learning_frontier(records, target_metric, target_value, cost_metric):
    """Estimate cost at matched performance for one optimizer's calibration
    curve. At duplicate performance use the least cost, interpolate between
    neighboring observed performance levels, and never extrapolate.
    """
    points = {}
    for record in records:
        x, y = float(record[target_metric]), float(record[cost_metric])
        if not math.isfinite(x) or not math.isfinite(y):
            raise ValueError("frontier points must be finite")
        points[x] = min(y, points.get(x, math.inf))
    if not points or not min(points) <= target_value <= max(points):
        raise ValueError("target performance is outside the measured range")
    keys = sorted(points)
    return float(np.interp(target_value, keys, [points[k] for k in keys]))
