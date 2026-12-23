"""Forgetting efficiency R(d) = d' F d / (g' d)^2 and circuit diagnostics.

Dense identities use float64. Transformer diagnostics operate layer by layer;
no (out*in)-square matrix is constructed.
"""

import copy
import math
from contextlib import ExitStack, contextmanager

import torch
import torch.nn.functional as F
from torch.utils._pytree import tree_leaves

from .metrics import _batch
from .viveka import Viveka, _Probe, _basis, _ieee, _logits, target_linears


def _tensor(x, device=None, *, dtype=torch.float64):
    return torch.as_tensor(x, dtype=dtype, device=device).detach()


def _weighted_ranks(x, weights):
    """Weighted mid-CDF ranks with equal rank for ties."""
    order = x.argsort(stable=True)
    vals, w = x[order], weights[order]
    _, groups = torch.unique_consecutive(vals, return_inverse=True)
    mass = torch.zeros_like(w).scatter_add_(0, groups, w)
    ranks = (mass.cumsum(0) - 0.5 * mass)[groups]
    return torch.empty_like(ranks).scatter_(0, order, ranks)


def _spearman(x, y, w):
    w = w / w.sum()
    a, b = _weighted_ranks(x, w), _weighted_ranks(y, w)
    a -= w.dot(a)
    b -= w.dot(b)
    denom = (w.dot(a.square()) * w.dot(b.square())).sqrt()
    # Weighted midranks on a constant vector have zero theoretical variance.
    if x.min() == x.max() or y.min() == y.max() or denom == 0:
        return math.nan
    return float(w.dot(a*b) / denom)


def _ratio(numerator, denominator):
    if denominator == 0:
        return math.inf if numerator > 0 else math.nan
    return numerator / denominator


def measure_theorem2_commuting(lambda0, x, g_proj):
    """x denotes the positive eigenvalues of P in the commuting eigenframe."""
    lam = _tensor(lambda0).flatten()
    x, g = (_tensor(t, lam.device).flatten() for t in (x, g_proj))
    if (not len(lam) or lam.shape != x.shape or lam.shape != g.shape or
            (lam < 0).any() or (x <= 0).any() or not g.count_nonzero()):
        raise ValueError("expected matched curvature, positive scalings and a nonzero projected gradient")
    pi = g.square() / g.dot(g)
    ex, el = pi.dot(x), pi.dot(lam)
    if el <= 0:
        raise ValueError("gradient has zero Fisher energy")
    cov = pi.dot((x.square() - pi.dot(x.square())) * (lam-el))
    direction = x * g
    raw = lam.dot(g.square()) / g.dot(g).square()
    ratio = lam.dot(direction.square()) / g.dot(direction).square() / raw
    dispersion = 1 + pi.dot((x-ex).square()) / ex.square()
    cov_term = cov / (ex.square() * el)
    torch.testing.assert_close(ratio, dispersion + cov_term, rtol=1e-9, atol=1e-10)
    support = pi > 0
    return dict(pi=pi, ratio_lhs=float(ratio), dispersion=float(dispersion), cov_term=float(cov_term),
                cov_pi=float(cov),
                spearman_rho=_spearman(lam[support], x[support].square(), torch.ones_like(pi[support])),
                weighted_spearman=_spearman(lam[support], x[support].square(), pi[support]))


def measure_noncommuting_gap(F0, P, g):
    f = _tensor(F0)
    p, g = _tensor(P, f.device), _tensor(g, f.device).flatten()
    if p.shape != f.shape or f.shape != (len(g), len(g)) or not g.count_nonzero():
        raise ValueError("incompatible metric, preconditioner or gradient")
    torch.testing.assert_close(f, f.T, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(p, p.T, atol=1e-6, rtol=1e-6)
    f, p = (f + f.T) / 2, (p + p.T) / 2
    eig, u = torch.linalg.eigh(f)
    if eig.min() <= 0:
        raise ValueError("F0 must be positive definite")
    root = (u * eig.sqrt()) @ u.T
    b = root @ p @ root
    sigma, q = torch.linalg.eigh(b)
    if sigma.min() <= 0:
        raise ValueError("P must be positive definite")
    whitened = u @ ((u.T @ g) / eig.sqrt())
    rho = (q.T @ whitened).square() / whitened.dot(whitened)
    mean = rho.dot(sigma)
    cv2 = rho.dot((sigma-mean).square()) / mean.square()
    d, nat = p @ g, torch.linalg.solve(f, g)
    ratio = ((d @ f @ d) / g.dot(d).square()) / ((nat @ f @ nat) / g.dot(nat).square())
    torch.testing.assert_close(ratio, 1 + cv2, rtol=1e-9, atol=1e-10)
    return dict(B=b, rho=rho, sigma=sigma, ratio=float(ratio), cv_rho_sq=float(cv2))


def _summary(x):
    return dict(mean=float(x.mean()), median=float(torch.quantile(x, .5)),
                p90=float(torch.quantile(x, .9)), max=float(x.max()))


def measure_basis_leakage(F0_eigvals, F0_eigvecs, P):
    """Per-unit-mode R(Pe_i)/R(e_i). Flat-to-stiff stats report *excess*
    contributed by the top decile to the bottom half (no identity term).
    """
    lam = _tensor(F0_eigvals).flatten()
    u, p = _tensor(F0_eigvecs, lam.device), _tensor(P, lam.device)
    if u.shape != (len(lam), len(lam)) or p.shape != u.shape or (lam <= 0).any():
        raise ValueError("expected positive eigenvalues and square frames")
    rot = u.T @ p @ u
    if (rot.diagonal() == 0).any():
        raise ValueError("undefined efficiency for zero diagonal progress")
    terms = lam[:, None] * rot.square() / (lam * rot.diagonal().square())
    terms.fill_diagonal_(0)
    leakage = 1 + terms.sum(0)
    order = lam.argsort()
    flat, stiff = order[:max(1, len(order)//2)], order[-math.ceil(len(order)*.1):]
    excess = terms[stiff][:, flat].sum(0)
    return dict(per_mode=leakage, **_summary(leakage), flat_to_stiff=_summary(excess),
                flat_modes=flat, stiff_modes=stiff, flat_to_stiff_per_mode=excess)


def _task_scaling(f, g, *, dtype=torch.float64):
    """Positive diagonal scales of the actual Adam denominator in its frame."""
    if "x" in f:
        return _tensor(f["x"], g.device, dtype=dtype)
    key = next((k for k in ("exp_avg_sq", "v", "diag_v") if k in f), None)
    if key is None:
        return None
    v = _tensor(f[key], g.device, dtype=dtype)
    if "beta2" in f and "step" in f:
        v = v / (1 - f["beta2"]**int(f["step"]))
    return (v + f.get("v_floor", 0.)**2 * v.mean()).sqrt().add_(f.get("eps", 1e-8)).reciprocal_()


def _rotation(r, s, left, right, x):
    """left=Ur' Q_L, right=Vs' Q_R. For P=Q diag(x) Q', both diag(P)
    and diag(P²) in the Fisher frame are two ordinary dense products.
    """
    l2, r2 = left.square(), right.square()
    diag = l2 @ x @ r2.T
    second = l2 @ x.square() @ r2.T
    lam = torch.outer(r, s)
    # The historical tr(F P²) numerator includes columns starting in ker F,
    # where the individual unit-mode ratio is undefined.
    denom = float((lam * diag.square()).sum(dtype=torch.float64))
    total = float((lam * second).sum(dtype=torch.float64))
    singular = bool((r == 0).any() or (s == 0).any())
    supported = total
    if singular and total > 0:
        # tr(F P Π_{F>0} P) = <x, A x Bᵀ> in the task frame. Each factor
        # is the Hadamard product of a rotated metric and support projector.
        def projected(frame, spectrum):
            rotated = frame.T @ (spectrum[:, None] * frame)
            return rotated * (frame.T @ ((spectrum > 0)[:, None] * frame))

        action = projected(left, r) @ x @ projected(right, s).T
        supported = float((x * action).sum(dtype=torch.float64))
        # A rounded, CPU-parked frame can put the trace just outside [0, total].
        supported = min(total, max(0., supported))
    probes = {}
    if (r > 0).any() and (s > 0).any():
        flat_r = int(torch.where(r > 0, r, torch.inf).argmin())
        flat_s = int(torch.where(s > 0, s, torch.inf).argmin())
        for label, i, j in (("flattest_positive", flat_r, flat_s),
                            ("stiffest", int(r.argmax()), int(s.argmax()))):
            # Column P e_ij, represented as a [rows, cols] matrix.
            col = left @ (x * left[i, :, None] * right[j]) @ right.T
            ratio = _ratio(float((lam * col.square()).sum(dtype=torch.float64)),
                           float((lam[i, j] * col[i, j].square()).double()))
            probes[label] = dict(index=(i, j), ratio=ratio)
    return second, dict(weighted_mean=_ratio(total, denom), supported_weighted_mean=_ratio(supported, denom),
                        null_origin_energy_frac=_ratio(total-supported, total) if singular else 0.,
                        singular=singular, unit_modes=probes)


def _efficiency(energy, progress, grad_energy, grad_norm2, inverse, singular, null_mass):
    value = _ratio(energy, progress**2)
    raw = _ratio(grad_energy, grad_norm2**2)
    return dict(R_step=value, R_grad=raw, R_natural=math.nan if singular else _ratio(1., inverse),
                ratio_to_raw=_ratio(value, raw), ratio_to_natural=math.nan if singular else value*inverse,
                R_pseudoinverse=1/inverse if inverse > 0 else math.nan,
                ratio_to_pseudoinverse=value*inverse if inverse > 0 else math.nan,
                grad_norm_sq=grad_norm2, fisher_energy=energy, progress=progress,
                singular_fisher=singular, null_gradient_mass=null_mass)


def _step_frame(name, g, d, factors):
    """Accept native, exported or tuple K-FAC factors for a matrix step."""
    if isinstance(factors, dict):
        factors = [factors[a] if a in factors else factors[b]
                   for a, b in (("Ur", "Q_L"), ("r", "eig_L"), ("Vs", "Q_R"), ("s", "eig_R"))]
    u, r, v, s = (_tensor(t, g.device, dtype=g.dtype) for t in factors)
    if d.shape != g.shape or d.shape != (len(r), len(s)) or (r < 0).any() or (s < 0).any():
        raise ValueError(f"incompatible K-FAC factors/steps for {name}")
    return u, r, v, s


@torch.no_grad()
def measure_kfac_step_diagnostics(grad_dict, step_dict, f0_factors, task_factors=None, *, device=None):
    """Exact block metric for *actual* steps, in either sign convention.

    Task x² is diag(P²) in the Fisher frame. Ranks are gradient-energy-weighted
    midranks within each layer; the reported aggregate correlation averages
    defined layer correlations by gradient energy. Covariance pools all modes.
    Without task factors these two operator statistics are undefined. A singular
    Fisher has no inverse: report NaN for that comparator, never silently damp.
    Pass ``device`` to stream CPU-parked layer dicts through one GPU layer at a time.
    """
    if not grad_dict or grad_dict.keys() != step_dict.keys():
        raise ValueError("expected matching nonempty gradient and step dictionaries")
    layers = {}
    totals = [0.] * 6
    moments = [0.] * 4
    rank_sum = rank_mass = 0.
    any_singular = False
    target_dev = torch.device(device) if device is not None else None
    for name, gradient in grad_dict.items():
        # Use FP32 matmuls on CUDA (Tensor Cores: >100x faster than consumer FP64)
        # with FP64 scalar reductions; keep full FP64 on CPU.
        g_dev = target_dev if target_dev is not None else torch.as_tensor(gradient).device
        dt = torch.float32 if g_dev.type == "cuda" else torch.float64
        g = _tensor(gradient, g_dev, dtype=dt)
        d = _tensor(step_dict[name], g_dev, dtype=dt)
        u, r, v, s = _step_frame(name, g, d, f0_factors[name])
        gp, dp = u.T @ g @ v, u.T @ d @ v
        weights, lam = gp.square(), torch.outer(r, s)
        positive = lam > 0
        vals = [float((lam * dp.square()).sum(dtype=torch.float64)), float((g * d).sum(dtype=torch.float64)),
                float((lam * weights).sum(dtype=torch.float64)), float(g.square().sum(dtype=torch.float64)),
                float((weights[positive] / lam[positive]).sum(dtype=torch.float64)),
                float(weights[~positive].sum(dtype=torch.float64))]
        singular = not bool(positive.all())
        any_singular |= singular
        totals = [a+b for a, b in zip(totals, vals)]
        layer = _efficiency(*vals[:5], singular, vals[5])
        layers[name] = layer
        task = (task_factors or {}).get(name)
        if task is None or vals[3] == 0:
            continue
        if not isinstance(task, dict):
            task = dict(zip(("Q_L", "Q_R", "v"), task, strict=True))
        x = _task_scaling(task, g, dtype=dt)
        if x is None:
            continue
        if x.shape != g.shape:
            raise ValueError(f"task scaling has incompatible shape for {name}")
        # Raw-coordinate diagonal AdamW uses the identity task frame.
        left = u.T @ _tensor(task["Q_L"], g.device, dtype=dt) if "Q_L" in task else u.T
        right = v.T @ _tensor(task["Q_R"], g.device, dtype=dt) if "Q_R" in task else v.T
        x2, layer["basis_leakage"] = _rotation(r, s, left, right, x)
        support = weights > 0
        w, eigenvalues, y = weights[support].double(), lam[support].double(), x2[support].double()
        mass, lx, ly, cross = float(w.sum()), float(w.dot(eigenvalues)), float(w.dot(y)), float(w.dot(eigenvalues*y))
        layer["cov_pi"] = float((w * (eigenvalues-lx/mass) * (y-ly/mass)).sum() / mass)
        rho = _spearman(eigenvalues, y, w)
        layer["weighted_spearman"] = rho
        moments = [a+b for a, b in zip(moments, (mass, lx, ly, cross))]
        if math.isfinite(rho):
            rank_sum += mass * rho
            rank_mass += mass
    result = _efficiency(*totals[:5], any_singular, totals[5])
    mass, lx, ly, cross = moments
    return dict(result, layers=layers, cov_pi=cross/mass-(lx/mass)*(ly/mass) if mass else math.nan,
                weighted_spearman=rank_sum/rank_mass if rank_mass else math.nan)


@torch.no_grad()
def measure_step_orthogonal_decomposition(grad_dict, step_dict, f0_factors, *, device=None):
    """Compare any applied step with the gradient at matched first-order progress.

    Use one signed scale across all blocks, so either gradient convention works.
    The residual is Euclidean-orthogonal to g, but its Fisher cross term can
    cancel curvature. Compute the residual directly to keep its energy nonnegative.
    """
    if not grad_dict or grad_dict.keys() != step_dict.keys():
        raise ValueError("expected matching nonempty gradient and step dictionaries")

    def blocks():
        for name, gradient in grad_dict.items():
            g = _tensor(gradient, device)
            d = _tensor(step_dict[name], g.device)
            if g.shape != d.shape:
                raise ValueError(f"incompatible gradient and step for {name}")
            yield name, g, d

    g2 = d2 = progress = 0.
    for _, g, d in blocks():
        g2 += float(g.square().sum())
        d2 += float(d.square().sum())
        progress += float((g * d).sum())
    if progress == 0:
        raise ValueError("matched progress requires a nonzero gradient-step inner product")
    scale = g2 / progress
    eg = ed = er = cross = residual2 = 0.
    for name, g, d in blocks():
        u, r, v, s = _step_frame(name, g, d, f0_factors[name])
        lam = torch.outer(r, s)
        gp, dp = u.T @ g @ v, u.T @ d @ v
        rp = scale * dp - gp
        residual2 += float((scale * d - g).square().sum())
        eg += float((lam * gp.square()).sum())
        ed += float((lam * dp.square()).sum())
        er += float((lam * rp.square()).sum())
        cross += 2 * float((lam * gp * rp).sum())
    if eg == 0:
        raise ValueError("gradient has zero Fisher energy")

    ratio = scale**2 * ed / eg
    sec2 = 1 + residual2 / g2
    rayleigh = (ed / d2) / (eg / g2)
    cross_term, perp_term = cross / eg, er / eg
    torch.testing.assert_close(ratio, sec2 * rayleigh, rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(ratio, 1 + cross_term + perp_term, rtol=1e-10, atol=1e-10)
    return dict(R_ratio=ratio, sec2_angle=sec2, rayleigh_ratio=rayleigh,
                cross_term=cross_term, perp_term=perp_term)


@torch.no_grad()
def measure_kl_label_bridge(base_logits, new_logits, labels):
    """Full-vocabulary forward KL, signed label correction and greedy flip bound.

    Labels are aligned to prediction positions (no shift); -100 is ignored.
    All losses and thresholds are in nats per scored token.
    """
    base = torch.as_tensor(base_logits)
    new = torch.as_tensor(new_logits, device=base.device)
    y = _tensor(labels, base.device, dtype=torch.long)
    if base.shape != new.shape or base.shape[:-1] != y.shape or base.ndim < 1 or base.shape[-1] < 2:
        raise ValueError("expected aligned labels and logits with at least two classes")
    base, new = (z.reshape(-1, z.shape[-1]) for z in (base, new))
    y = y.flatten()
    valid = (y != -100).nonzero().flatten()
    if not valid.numel():
        raise ValueError("no scored labels")

    def token_stats(rows):
        z, other = base[rows].double(), new[rows].double()
        lp = z.log_softmax(-1)
        p, log_ratio = lp.exp(), lp - other.log_softmax(-1)
        delta = log_ratio.gather(1, y[rows, None])
        kl = (p * log_ratio).sum(-1).clamp_min_(0)
        # Evaluate (one_hot(y) - p) · log(p/q) independently of the mean KL.
        correction = (p * (delta - log_ratio)).sum(-1)
        # The closest decision boundary pools just the two largest probabilities.
        a, b = p.topk(2, dim=-1).values.unbind(-1)
        mid = (a + b) / 2
        bound = (torch.xlogy(a, a / mid) + torch.xlogy(b, b / mid)).clamp_min_(0)
        return delta.squeeze(1), kl, correction, bound, z.argmax(-1) != other.argmax(-1)

    # Keep only per-token scalars between full-vocabulary FP64 chunks.
    chunks = [token_stats(rows) for rows in valid.split(128)]
    delta, token_kl, correction, threshold, flipped = (torch.cat(xs) for xs in zip(*chunks, strict=True))
    delta_nll, forward_kl, residual = delta.mean(), token_kl.mean(), correction.mean()
    torch.testing.assert_close(delta_nll, forward_kl + residual, rtol=0., atol=1e-8)
    if (flipped & (token_kl < threshold - 1e-12)).any():
        raise AssertionError("greedy flip below the minimum forward KL")
    return dict(delta_nll=float(delta_nll), forward_kl=float(forward_kl),
                signed_label_residual=float(residual), kl_min_flip_mean=float(threshold.mean()),
                kl_min_flip_median=float(torch.quantile(threshold, .5)),
                frac_kl_ge_min_flip=float((token_kl >= threshold).double().mean()),
                greedy_flip_rate=float(flipped.double().mean()))


@torch.no_grad()
def collect_data_kfac_factors(model, batches, *, device=None, probe_amp="bf16", seed=0):
    """Estimate the model Fisher on supplied text, using every non-padding prefix.

    Only the contexts come from the data. _Probe.batch samples fresh targets
    from FP32 logits and differentiates their log probabilities with autograd.grad.
    The returned hidden-layer frames and spectra are parked on the CPU.
    """
    if probe_amp not in (None, "fp32", "bf16"):
        raise ValueError("unknown probe precision")
    device = torch.device(device or next(model.parameters()).device)
    gen = torch.Generator(device=device).manual_seed(seed)
    linears = target_linears(model)
    tokens = 0
    with _ieee(device), ExitStack() as hooks:
        for mod in model.modules():
            hooks.callback(setattr, mod, "training", mod.training)
        model.eval()
        probe = _Probe(model, linears, (), probe_amp, park=True)
        if not probe.embed.weight.requires_grad:
            # A frozen reference still needs activation derivatives.
            hooks.enter_context(probe.embed.register_forward_hook(lambda _m, _args, out: out.requires_grad_()))
        for mod in linears.values():
            hooks.enter_context(mod.register_forward_hook(probe.linear_hook(mod.weight)))
        if probe.head.weight.requires_grad:
            hooks.enter_context(probe.head.register_forward_hook(probe.head_hook))
        for batch in batches:
            ids, _, mask = _batch(batch._asdict() if hasattr(batch, "_asdict") else batch, device)
            # Exclude padding from both Gram matrices, even on LMs without a mask argument.
            inputs = (ids,) if mask.all() else (row[valid.bool()][None] for row, valid in zip(ids, mask))
            for x in inputs:
                if x.numel():
                    probe.batch(x, gen)
                    tokens += x.numel()
    if not tokens:
        raise ValueError("no held-out text tokens")

    def basis(gram):
        q, eig = _basis(gram.to(device).div_(tokens))
        return q.to("cpu", torch.float16), eig.cpu()

    factors = {}
    for param in list(probe.G):
        left, r = basis(probe.G.pop(param))
        right, s = basis(probe.A.pop(param))
        factors[param] = dict(Q_L=left, eig_L=r, Q_R=right, eig_R=s)
    return {name: factors[mod.weight] for name, mod in linears.items()}


def _circuit_values(snaps, k):
    """Evaluate sensitivity along the task-k frame exactly when full frames
    are saved. With compressed snapshots follow ordered QR mode identities
    (not sorted eigenvalue ranks). Embedding summaries track vocabulary rows.
    """
    if "r" not in snaps[k]:
        return [s["row_mean"].double().reshape(-1) for s in snaps], "diagonal_row"
    complete = all(all(key+"_top" in f and f[key+"_top"].shape[1] == len(f[e])
                       for e, key in (("r", "Ur"), ("s", "Vs"))) for f in snaps)
    values = []
    for f in snaps:
        eigs = []
        for eig, key in (("r", "Ur"), ("s", "Vs")):
            vec = f[eig].double()
            if complete:
                ref = snaps[k]
                order = ref.get(key+"_indices", torch.arange(len(vec))).argsort()
                frame = ref[key+"_top"][:, order].double()
                ids = f.get(key+"_indices", torch.arange(len(vec)))
                vec = (frame.T @ f[key+"_top"].double()).square() @ vec[ids]
            eigs.append(vec)
        values.append(eigs)
    return values, "fixed_task_frame" if complete else "ordered_qr_modes"


def measure_circuit_reclamation(snapshots, task_idx, top_frac=0.05, *, summary_only=False):
    """Task indices are 1-based (snapshot 0 is the base). Select each layer's
    greatest positive gains, at most ceil(top_frac * modes). The threshold is
    half the task-induced gain above baseline. Report disjoint final categories:
    always above threshold, finally below, or recovered after falling below.
    In summary mode reduce trajectories one layer at a time; retaining all
    selected modes across a long sequence would take several GB per task.
    """
    if not 0 < top_frac <= 1 or not 1 <= task_idx < len(snapshots):
        raise ValueError("invalid task index or circuit fraction")
    if any(s.keys() != snapshots[0].keys() for s in snapshots):
        raise ValueError("snapshot layer sets differ")
    layers, counts = {}, dict(retained=0, reclaimed=0, re_sensitized=0)
    for name in snapshots[0]:
        values, frame = _circuit_values([s[name] for s in snapshots], task_idx)
        linear = frame != "diagonal_row"
        before, after = values[task_idx-1], values[task_idx]
        gain = (torch.outer(*after) - torch.outer(*before)).flatten() if linear else after-before
        gains, indices = gain.topk(math.ceil(top_frac * gain.numel()))
        indices = indices[gains > 0]
        if linear:
            width = len(after[1])
            rows, cols = indices // width, indices % width
            trajectory = torch.stack([r[rows] * s[cols] for r, s in values])
        else:
            trajectory = torch.stack([v[indices] for v in values])
        threshold = (trajectory[task_idx-1] + trajectory[task_idx]) / 2
        low = trajectory[task_idx:] < threshold
        masks = dict(retained=~low.any(0), reclaimed=low[-1], re_sensitized=low.any(0) & ~low[-1])
        layer_counts = {k: int(mask.sum()) for k, mask in masks.items()}
        for k, count in layer_counts.items():
            counts[k] += count
        if summary_only:
            layers[name] = dict(frame=frame, n_selected=len(indices), **layer_counts,
                                mean_trajectory=trajectory.mean(1) if trajectory.numel() else [])
        else:
            layers[name] = dict(frame=frame, indices=indices, shape=tuple(gain.shape) if not linear else
                                (len(after[0]), len(after[1])), threshold=threshold, trajectory=trajectory,
                                **{k: indices[mask] for k, mask in masks.items()})
    return dict(task_idx=task_idx, layers=layers, counts=counts)


def _mode_kl(delta, factors):
    """Mode curvature and quadratic KL, using the native or exported K-FAC frame."""
    dtype = torch.float32 if delta.is_cuda else torch.float64
    if isinstance(factors, dict):
        factors = [factors[a] if a in factors else factors[b]
                   for a, b in (("Ur", "Q_L"), ("r", "eig_L"), ("Vs", "Q_R"), ("s", "eig_R"))]
    u, r, v, s = (_tensor(t, delta.device, dtype=dtype) for t in factors)
    with _ieee(delta.device):
        dp = u.T @ delta.to(dtype) @ v
    lam = torch.outer(r, s)
    return lam, 0.5 * lam * dp.square()


@torch.no_grad()
def measure_tail_kl_bins(step_dict, f0_factors, lambda_scale, *,
                         bin_edges=(0.0, 1e-1, 1.0, 1e1, 1e2, 1e3, 1e4, 1e5, math.inf),
                         slope_min_r=10.0):
    """Pool actual per-mode KL by normalized base curvature; null hi denotes +infinity.

    The fit weights each eligible bin equally. Zero-curvature modes count in their
    bin's arithmetic mean KL, but do not contribute to its geometric mean curvature.
    """
    edges = tuple(map(float, bin_edges))
    if len(edges) < 2 or not all(a < b for a, b in zip(edges, edges[1:])) or edges[0] < 0:
        raise ValueError("expected increasing nonnegative curvature bin edges")
    scale = max(float(lambda_scale), 1e-30)
    n = len(edges) - 1
    counts = torch.zeros(n, dtype=torch.int64)
    positives = torch.zeros_like(counts)
    sums = torch.zeros(n, dtype=torch.float64)
    log_sums = torch.zeros_like(sums)
    total = 0.
    for name, delta in step_dict.items():
        if name not in f0_factors:
            continue
        lam, kl = _mode_kl(delta, f0_factors[name])
        ratio = lam.flatten().double() / scale
        indices = torch.bucketize(ratio, ratio.new_tensor(edges), right=True)
        positive = ratio > 0
        # Drop under/overflow bins for custom limits, keeping the full KL denominator.
        def histogram(weights=None):
            return torch.bincount(indices, weights=weights, minlength=n + 2)[1:-1].cpu()

        kl = kl.flatten().double()
        total += float(kl.sum())
        counts += histogram()
        positives += histogram(positive.double()).long()
        sums += histogram(kl)
        log_sums += histogram(ratio.masked_fill(~positive, 1.).log())

    bins, xs, ys = [], [], []
    for i, (lo, hi) in enumerate(zip(edges, edges[1:])):
        count, positive = int(counts[i]), int(positives[i])
        mass = float(sums[i])
        mean = mass / count if count else 0.
        geom = math.exp(float(log_sums[i]) / positive) if positive else None
        bins.append(dict(lo=lo, hi=hi if math.isfinite(hi) else None, count=count,
                         total_kl=mass, mean_kl_per_mode=mean, geom_mean_r=geom,
                         fraction_of_total_kl=mass / total if total else 0.))
        if lo >= slope_min_r and mean > 0 and geom is not None:
            xs.append(math.log10(geom))
            ys.append(math.log10(mean))
    slope = None
    if len(xs) >= 2:
        xbar, ybar = sum(xs) / len(xs), sum(ys) / len(ys)
        slope = sum((x-xbar)*(y-ybar) for x, y in zip(xs, ys)) / sum((x-xbar)**2 for x in xs)
    return dict(lambda_scale=float(lambda_scale), total_kl=total, bins=bins, tail_log_slope=slope)


def _domain_loss(update, batches, *, backward=False):
    """Same scored next-token positions as _Updates.step; strict logits, FP64 NLL."""
    model, device = update.model, update.device
    model.eval()
    if backward:
        model.zero_grad(set_to_none=True)
    nats = torch.zeros((), device=device, dtype=torch.float64)
    count = torch.zeros((), device=device, dtype=torch.long)
    with torch.set_grad_enabled(backward), _ieee(device):
        # Also support callers with low-precision weights: differentiate the FP32
        # evaluation copies directly, without rounding their gradients back to BF16.
        overrides = {n: t.detach().float().requires_grad_(backward and t.requires_grad)
                     for n, t in (*model.named_parameters(), *model.named_buffers())
                     if t.is_floating_point() and t.dtype != torch.float32}
        for batch in batches:
            ids, labels, mask = _batch(batch._asdict() if hasattr(batch, "_asdict") else batch, device)
            targets = labels[:, 1:].masked_fill(~(mask[:, :-1].bool() & mask[:, 1:].bool()), -100)
            kwargs = dict(update.no_cache)
            if update.masked:
                kwargs["attention_mask"] = mask[:, :-1]
            x = ids[:, :-1]
            out = torch.func.functional_call(model, overrides, (x,), kwargs) if overrides else model(x, **kwargs)
            logits = _logits(out).float()
            loss = F.cross_entropy(logits.flatten(0, 1).double(), targets.reshape(-1), reduction="sum")
            nats += loss.detach()
            count += targets.ne(-100).sum()
            if backward:
                loss.backward()
            del out, logits, loss
    tokens = int(count)
    if not tokens:
        raise ValueError("domain evaluation contains no scored labels")
    grads = {}
    if backward:
        for name, p in model.named_parameters():
            grad = overrides.get(name, p).grad
            if p.requires_grad and grad is not None:
                grads[p] = grad.detach().to("cpu", copy=True).div_(tokens)
    return float(nats) / tokens, grads


def _optimizer_branch(optimizer):
    """Snapshot optimizer tensors on the host, retaining their exact live dtype/device.

    Branches mutate the live tensors inside private copies of the Python state and
    groups. This avoids a second GPU-sized optimizer and load_state_dict's implicit
    casting/movement of parked factors. The original groups also stay scheduler-owned.
    """
    state, groups = optimizer.state, optimizer.param_groups
    leaves = tree_leaves(optimizer.state_dict())
    backups = {t: t.detach().to("cpu", copy=True) for t in leaves if isinstance(t, torch.Tensor)}
    memo = {id(t): t for t in backups}
    memo.update((id(p), p) for group in groups for p in group["params"])
    gate_cache = getattr(optimizer, "_gate_cache", None)
    # LambdaLR wraps optimizer.step and sets this flag even on a hypothetical step.
    missing = object()
    called = getattr(optimizer, "_opt_called", missing)

    @contextmanager
    def branch():
        try:
            optimizer.state, optimizer.param_groups = copy.deepcopy((state, groups), memo.copy())
            if isinstance(optimizer, Viveka):
                optimizer.param_groups[0]["refresh_geo_tol"] = math.inf
                optimizer._gate_cache = gate_cache.copy()
            yield
        finally:
            optimizer.state, optimizer.param_groups = state, groups
            if gate_cache is not None:
                optimizer._gate_cache = gate_cache
            if called is missing:
                optimizer.__dict__.pop("_opt_called", None)
            else:
                optimizer._opt_called = called
            for t, saved in backups.items():
                t.copy_(saved)

    return branch


@torch.no_grad()
def measure_cross_domain_interference(model, optimizer, domain_eval_batches, domain_step_batches,
                                      *, device=None, max_grad_norm=1.0, bf16=False, f_domain_factors=None):
    """Measure one live optimizer update per row; columns are fixed held-out token means.

    The step uses the trainer's (optionally BF16) forward and global clipping.
    Evaluation uses FP32 model weights/logits and an FP64 cross entropy. Each branch
    starts from the same weights, buffers, moments and torch RNG. Gradients are
    cleared on exit. Positive diagonal gain means a decrease in held-out loss.
    """
    # trainer imports the original diagnostics from this module.
    from .trainer import _Updates

    device = torch.device(device or next(model.parameters()).device)
    if isinstance(optimizer, Viveka) and not optimizer.n_refreshes:
        raise ValueError("interference requires initialized live Viveka geometry")
    if not domain_eval_batches or not domain_step_batches:
        raise ValueError("expected at least one evaluation and one step domain")
    update = _Updates(model, optimizer, device, bf16)
    weights = {p: p.detach().to("cpu", copy=True) for p in model.parameters()}
    buffers = {b: b.detach().to("cpu", copy=True) for b in model.buffers()}
    modes = {m: m.training for m in model.modules()}
    branch = _optimizer_branch(optimizer)
    rng_devices = [device] if device.type == "cuda" else []
    base, gradients, grad_norms, matrix = {}, {}, {}, {}
    params = dict(model.named_parameters())
    params.update((name, mod.weight) for name, mod in model.named_modules() if isinstance(mod, torch.nn.Linear))
    factors = {a: {params[name]: f for name, f in layers.items()}
               for a, layers in (f_domain_factors or {}).items() if a in domain_eval_batches}

    @contextmanager
    def restore_after():
        try:
            yield
        finally:
            for p, saved in weights.items():
                p.copy_(saved)
            model.zero_grad(set_to_none=True)
            for buf, saved in buffers.items():
                buf.copy_(saved)
            for mod, mode in modes.items():
                mod.training = mode

    with torch.random.fork_rng(devices=rng_devices):
        with restore_after():
            for a, batches in domain_eval_batches.items():
                base[a], gradients[a] = _domain_loss(update, batches, backward=True)
                grad_norms[a] = math.sqrt(sum(float(g.double().square().sum()) for g in gradients[a].values()))
        for b, batches in domain_step_batches.items():
            with branch(), restore_after(), torch.random.fork_rng(devices=rng_devices):
                with torch.enable_grad():
                    update.step(iter(batches), len(batches), max_grad_norm)
                # A training-mode forward may have changed running statistics.
                for buf, saved in buffers.items():
                    buf.copy_(saved)
                model.zero_grad(set_to_none=True)
                plus = {a: _domain_loss(update, x)[0] for a, x in domain_eval_batches.items()}
                first = dict.fromkeys(base, 0.)
                fisher = dict.fromkeys(factors, 0.)
                norm2 = 0.
                for p, saved in weights.items():
                    if not p.requires_grad:
                        continue
                    d = p.detach().to("cpu", dtype=torch.float64) - saved
                    flat = d.reshape(-1)
                    norm2 += float(flat.dot(flat))
                    for a, grads in gradients.items():
                        if p in grads:
                            first[a] += float(grads[p].reshape(-1).double().dot(flat))
                    for a, layers in factors.items():
                        if p in layers:
                            _, kl = _mode_kl(d.to(device), layers[p])
                            fisher[a] += float(kl.sum(dtype=torch.float64))
                    p.copy_(saved - d)
                norm = math.sqrt(norm2)
                matrix[b] = {}
                for a, x in domain_eval_batches.items():
                    minus = _domain_loss(update, x)[0]
                    total = plus[a] - base[a]
                    exact = total - first[a]
                    sym = 0.5 * (total + (minus - base[a]))
                    denom = grad_norms[a] * norm
                    cell = dict(L_A_before=base[a], L_A_plus=plus[a], L_A_minus=minus,
                                total_delta_L=total, first_order=first[a], second_order_exact=exact,
                                second_order_sym=sym, cubic_remainder=exact-sym,
                                delta_l2_norm=norm, grad_cosine=first[a]/denom if denom else None)
                    if a in fisher:
                        cell["second_order_fisher_kfac"] = fisher[a]
                    matrix[b][a] = cell

    offdiag = [cell for b, row in matrix.items() for a, cell in row.items() if a != b]
    gains = [-row[b]["total_delta_L"] for b, row in matrix.items() if b in row]
    summary = {key: sum(c[field] for c in offdiag) / len(offdiag) if offdiag else None
               for key, field in (("mean_offdiag_total", "total_delta_L"),
                                  ("mean_offdiag_first_order", "first_order"),
                                  ("mean_offdiag_second_order_sym", "second_order_sym"))}
    summary["mean_diag_gain"] = sum(gains) / len(gains) if gains else None
    return dict(domains=list(base), base_losses=base, matrix=matrix, summary=summary)
