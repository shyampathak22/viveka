"""All-parameter baselines with the same group/LR conventions as Viveka."""

import math

import torch

from .viveka import Viveka, _basis, _groups, _ieee


class AdamW(torch.optim.AdamW):
    def __init__(self, model, lr=1e-3, *, param_groups=None, aux_lr=None, betas=(0.9, 0.95),
                 weight_decay=0., eps=1e-8, v_floor: float = 0.0, **kwargs):
        if not v_floor >= 0:
            raise ValueError("v_floor must be nonnegative")
        self.matrices, groups = _groups(model, lr, aux_lr, param_groups)
        super().__init__(groups, lr=lr, betas=betas, weight_decay=weight_decay, eps=eps, **kwargs)
        if v_floor:
            for group in self.param_groups:
                group["v_floor"] = v_floor

    def step(self, closure=None):
        if not self.param_groups[0].get("v_floor", 0.):
            return super().step(closure)
        with torch.enable_grad():
            loss = closure() if closure is not None else None
        with torch.no_grad():
            for group in self.param_groups:
                for p in group["params"]:
                    if p.grad is not None:
                        p.copy_(_adamw_proposal(p, self.state[p], group, floor=group["v_floor"]))
        return loss

    def load_state_dict(self, state_dict):
        if not state_dict["param_groups"][0].get("v_floor", 0.):
            return super().load_state_dict(state_dict)
        # Native Adam converts the integer step and casts FP32 moments to p.dtype.
        super().load_state_dict(dict(state_dict, state={}))
        _restore_fp32_state(self, state_dict)

    def precond_factors(self):
        names = {p: name for name, p in self.matrices.items()}
        result = {}
        for group in self.param_groups:
            for p in group["params"]:
                if p in names and "exp_avg_sq" in (st := self.state.get(p, {})):
                    factors = dict(diag_v=st["exp_avg_sq"], beta2=group["betas"][1],
                                   step=st["step"], eps=group["eps"])
                    if "v_floor" in group:
                        factors["v_floor"] = group["v_floor"]
                    result[names[p]] = factors
        return result


def _first(st, grad, b1):
    m = st["exp_avg"].lerp_(grad, 1-b1)
    return m / (1-b1**st["step"])


def _scale(st, m, grad, b2, eps, floor=0.):
    v = st["exp_avg_sq"].mul_(b2).addcmul_(grad, grad, value=1-b2)
    corrected = v / (1-b2**st["step"])
    if floor:
        corrected.add_(corrected.mean() * floor**2)
    return m / corrected.sqrt_().add_(eps)


def _advance(st, grad, *, moments=True):
    if "step" not in st:
        st["step"] = 0
        if moments:
            st.update(exp_avg=torch.zeros_like(grad), exp_avg_sq=torch.zeros_like(grad))
    st["step"] += 1


def _adamw_proposal(p, st, group, *, floor=0.):
    """FP32 proposal from the full gradient, including decoupled decay."""
    grad = p.grad.float()
    _advance(st, grad)
    b1, b2 = group["betas"]
    direction = _scale(st, _first(st, grad, b1), grad, b2, group["eps"], floor=floor)
    lr = group["lr"]
    return p.float().mul(1 - lr * group["weight_decay"]).add_(direction, alpha=-lr)


def _restore_fp32_state(opt, state_dict):
    for saved, group in zip(state_dict["param_groups"], opt.param_groups, strict=True):
        for i, p in zip(saved["params"], group["params"], strict=True):
            for key, value in state_dict["state"].get(i, {}).items():
                if key in ("left", "right"):
                    side, basis = value
                    dest = "cpu" if group["park_basis_on_cpu"] else p.device
                    value = (side, basis.to(dest, copy=True))
                elif isinstance(value, torch.Tensor):
                    value = value.to(p.device, copy=True)
                opt.state[p][key] = value


class SubspaceTuning(torch.optim.Optimizer):
    """Chavan et al., Algorithm 1: project the AdamW displacement on both sides."""

    def __init__(self, model, lr=1e-3, *, param_groups=None, aux_lr=None, betas=(0.9, 0.95),
                 eps=1e-8, weight_decay=0.0, rank_frac=0.99, refresh_every=None, park_basis_on_cpu=False):
        if not 0 <= rank_frac < 1:
            raise ValueError("rank_frac must be in [0, 1)")
        if refresh_every is not None and not (isinstance(refresh_every, int) and refresh_every >= 1):
            raise ValueError("refresh_every must be a positive integer or None")
        self.matrices, groups = _groups(model, lr, aux_lr, param_groups)
        self.hidden = set(self.matrices.values())
        self.device = next(model.parameters()).device
        self.n_refreshes = self._step_count = 0
        super().__init__(groups, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay,
                                      rank_frac=rank_frac, refresh_every=refresh_every,
                                      park_basis_on_cpu=park_basis_on_cpu))

    @torch.no_grad()
    def refresh_subspace(self):
        cfg = self.param_groups[0]
        with _ieee(self.device):
            for p in self.matrices.values():
                d_out, d_in = p.shape
                n = min(d_out, d_in)
                k = max(0, min(n - 1, math.floor(cfg["rank_frac"] * n)))
                # A bottom basis on the longer side must include the null space.
                full = max(d_out, d_in) - k < k
                w = p.detach().to(p.device if p.is_cuda else "cpu", torch.float32)
                try:
                    u, _, vh = torch.linalg.svd(w, full_matrices=full)
                except RuntimeError:
                    u, _, vh = torch.linalg.svd(w.to("cpu", torch.float64), full_matrices=full)
                dest = "cpu" if cfg["park_basis_on_cpu"] else p.device
                for key, q in (("left", u), ("right", vh.T)):
                    bottom = q.shape[0] - k < k
                    basis = q[:, k:] if bottom else q[:, :k]
                    # Copy even single-column views so the full SVD storage can be freed.
                    basis = basis.to(dest, torch.float32, copy=True, memory_format=torch.contiguous_format)
                    self.state[p][key] = ("bot" if bottom else "top", basis)
                del u, vh, q
        self.n_refreshes += 1

    @staticmethod
    def _project(delta, st):
        left, u = st["left"]
        right, v = st["right"]
        u, v = u.to(delta), v.to(delta)
        part = u @ (u.T @ delta)
        delta = part if left == "bot" else delta - part
        part = (delta @ v) @ v.T
        return part if right == "bot" else delta - part

    @torch.no_grad()
    def step(self, closure=None):
        with torch.enable_grad():
            loss = closure() if closure is not None else None
        if not self.n_refreshes:
            self.refresh_subspace()
        self._step_count += 1
        with _ieee(self.device):
            for group in self.param_groups:
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    st = self.state[p]
                    proposal = _adamw_proposal(p, st, group)
                    if p in self.hidden:
                        before = p.float()
                        proposal = before + self._project(proposal - before, st)
                    p.copy_(proposal)
        every = self.param_groups[0]["refresh_every"]
        if every is not None and self._step_count % every == 0:
            self.refresh_subspace()
        return loss

    def state_dict(self):
        return dict(super().state_dict(), n_refreshes=self.n_refreshes, step_count=self._step_count)

    def load_state_dict(self, state_dict):
        super().load_state_dict(dict(state_dict, state={}))
        _restore_fp32_state(self, state_dict)
        self.n_refreshes = state_dict["n_refreshes"]
        self._step_count = state_dict["step_count"]


class _Hybrid(torch.optim.Optimizer):
    def __init__(self, model, lr, param_groups, aux_lr, betas, eps, weight_decay, **defaults):
        self.matrices, groups = _groups(model, lr, aux_lr, param_groups)
        self.hidden = set(self.matrices.values())
        self.device = next(model.parameters()).device
        super().__init__(groups, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, **defaults))
        for group in self.param_groups:
            if not all(0 <= b < 1 for b in group["betas"]) or group["eps"] <= 0 or group["weight_decay"] < 0:
                raise ValueError("invalid Adam parameters")

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        with torch.autocast(self.device.type, enabled=False):
            for group in self.param_groups:
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    st, grad = self.state[p], p.grad.float()
                    if p in self.hidden:
                        direction = self._matrix_direction(st, grad, group)
                    else:
                        _advance(st, grad)
                        b1, b2 = group["betas"]
                        direction = _scale(st, _first(st, grad, b1), grad, b2, group["eps"])
                    if group["weight_decay"]:
                        p.mul_(1 - group["lr"] * group["weight_decay"])
                    p.add_(direction, alpha=-group["lr"])
        return loss

    def load_state_dict(self, state_dict):
        # Preserve the moments' and compact covariance tensors' storage dtypes.
        super().load_state_dict(dict(state_dict, state={}))
        for saved, group in zip(state_dict["param_groups"], self.param_groups, strict=True):
            park = group.get("park_basis_on_cpu", False)
            for i, p in zip(saved["params"], group["params"], strict=True):
                for k, v in state_dict["state"].get(i, {}).items():
                    if isinstance(v, torch.Tensor):
                        host = park and k in ("L", "R", "Q_L", "Q_R", "eig_L", "eig_R")
                        v = v.to("cpu" if host else p.device, copy=True)
                    self.state[p][k] = v


def _newton_schulz(matrix):
    x = matrix.to(torch.bfloat16 if matrix.is_cuda else torch.float32)
    tall = x.shape[0] > x.shape[1]
    if tall:
        x = x.T
    x = x / (x.norm() + 1e-7)
    for _ in range(5):
        gram = x @ x.T
        x = 3.4445 * x + (-4.775 * gram + 2.0315 * (gram @ gram)) @ x
    return (x.T if tall else x).float()


class Muon(_Hybrid):
    """Five-step Nesterov Muon. Spectral μP scales by sqrt(out/in);
    spectral_mup_scale=False selects sqrt(max(1, out/in)) instead.
    """

    def __init__(self, model, lr=1e-3, *, param_groups=None, aux_lr=None, weight_decay=0.,
                 betas=(0.9, 0.95), eps=1e-8, momentum=0.95, spectral_mup_scale: bool = True):
        if not 0 <= momentum < 1:
            raise ValueError("invalid momentum")
        super().__init__(model, lr, param_groups, aux_lr, betas, eps, weight_decay,
                         momentum=momentum, spectral_mup_scale=spectral_mup_scale)

    def _matrix_direction(self, st, grad, group):
        if "buffer" not in st:
            st["buffer"] = torch.zeros_like(grad)
        momentum = group["momentum"]
        buf = st["buffer"].mul_(momentum).add_(grad)
        lookahead = grad.add(buf, alpha=momentum)
        ratio = grad.shape[0] / grad.shape[1]
        scale = math.sqrt(ratio if group["spectral_mup_scale"] else max(1., ratio))
        return _newton_schulz(lookahead).mul_(scale)

    @torch.no_grad()
    def precond_factors(self):
        result = {}
        for name, p in self.matrices.items():
            if "buffer" in (st := self.state.get(p, {})):
                u, s, vh = torch.linalg.svd(st["buffer"], full_matrices=False)
                result[name] = dict(U=u, S=s, Vh=vh)
        return result


class SOAP(_Hybrid):
    """Task-gradient EMA Grams, ordered QR, and coordinate Adam. CUDA
    covariances park in BF16 on-device (or host RAM when park_basis_on_cpu=True);
    all updates to them run in FP32.
    """

    def __init__(self, model, lr=1e-3, *, param_groups=None, aux_lr=None, weight_decay=0.,
                 betas=(0.9, 0.95), eps=1e-8, precond_freq=10, v_floor=0., park_basis_on_cpu=False):
        if not isinstance(precond_freq, int) or precond_freq < 1 or v_floor < 0:
            raise ValueError("invalid SOAP frequency or floor")
        super().__init__(model, lr, param_groups, aux_lr, betas, eps, weight_decay,
                         precond_freq=precond_freq, v_floor=v_floor, park_basis_on_cpu=park_basis_on_cpu)

    def _matrix_direction(self, st, grad, group):
        _advance(st, grad)
        b1, b2 = group["betas"]
        park = group["park_basis_on_cpu"]
        refresh = st["step"] == 1 or st["step"] % group["precond_freq"] == 0
        for side, x in (("L", grad), ("R", grad.T)):
            cov = st[side].to(grad.device, torch.float32) if side in st else grad.new_zeros(x.shape[0], x.shape[0])
            cov.mul_(b2).addmm_(x, x.T, alpha=1-b2)
            if refresh:
                prev_q = st["Q_" + side].to(grad.device, torch.float32) if ("Q_" + side) in st else None
                q, eig = _basis(cov, prev_q)
                dest = "cpu" if park else grad.device
                st["Q_" + side] = q.to(dest, torch.float16 if grad.is_cuda else torch.float32)
                st["eig_" + side] = eig.to(dest)
            dest = "cpu" if park else grad.device
            st[side] = cov.to(dest, torch.bfloat16 if grad.is_cuda else torch.float32)
        u = st["Q_L"].to(grad.device, torch.float32, non_blocking=True)
        v = st["Q_R"].to(grad.device, torch.float32, non_blocking=True)
        m = u.T @ _first(st, grad, b1) @ v
        rot = _scale(st, m, u.T @ grad @ v, b2, group["eps"], group["v_floor"])
        return u @ rot @ v.T

    def precond_factors(self):
        result = {}
        names = {p: n for n, p in self.matrices.items()}
        for group in self.param_groups:
            for p in group["params"]:
                if p in names and "Q_L" in (st := self.state.get(p, {})):
                    f = {k: st[k] for k in ("Q_L", "Q_R", "exp_avg_sq", "eig_L", "eig_R", "step")}
                    result[names[p]] = dict(f, beta2=group["betas"][1], eps=group["eps"], v_floor=group["v_floor"])
        return result


def _row_chunks(p, matrix):
    if matrix or p.ndim < 2:
        yield Ellipsis
    else:
        for i in range(0, len(p), 4096):
            yield slice(i, i + 4096)


class CoNaturalGradient(Viveka):
    """Michel et al., Eqs. 5–6, with a Kronecker rather than diagonal Fisher.

    Momentum and optional Adam normalization operate in parameter space.
    Only the resulting direction is filtered in the Fisher frame.
    """

    _compact_basis = True

    def __init__(self, model, lr=1e-3, *, param_groups=None, use_adam_norm=False, rescale_inf=True, **kwargs):
        kwargs["transport_v"] = False
        super().__init__(model, lr, param_groups=param_groups, **kwargs)
        for group in self.param_groups:
            group.update(use_adam_norm=use_adam_norm, rescale_inf=rescale_inf)

    def _step_param(self, param, group, length2):
        st, grad = self.state[param], param.grad.float()
        b1, b2 = group["beta1"], group["beta2"]
        adam = group["use_adam_norm"]
        _advance(st, grad, moments=adam)
        if adam:
            direction = _scale(st, _first(st, grad, b1), grad, b2, group["eps"], floor=0.)
        elif b1:
            if "exp_avg" not in st:
                st["exp_avg"] = torch.zeros_like(grad)
            direction = _first(st, grad, b1)
        else:
            direction = grad.clone()

        rescale = not adam and group["rescale_inf"]
        if rescale:
            g_inf = torch.linalg.vector_norm(direction, ord=math.inf)
        matrix = "Ur" in st
        lam = self._lambda(param)
        if matrix:
            u, v = st["Ur"].to(grad), st["Vs"].to(grad)
            rotated = u.T @ direction @ v
            direction = u @ rotated.mul_(self._gate(lam, group)) @ v.T
        else:
            for rows in _row_chunks(param, matrix):
                direction[rows].mul_(self._gate(lam[rows], group))
        if rescale:
            # One ratio per tensor, even when the vocabulary spans many chunks.
            d_inf = torch.linalg.vector_norm(direction, ord=math.inf)
            direction.mul_(torch.where((g_inf > 0) & (d_inf > 0), g_inf / d_inf, 1.))

        lr = group["lr"]
        for rows in _row_chunks(param, matrix):
            before = param[rows].to(torch.float32, copy=True)
            if group["weight_decay"]:
                param[rows].mul_(1 - lr * group["weight_decay"])
            param[rows].add_(direction[rows], alpha=-lr)
            actual = param[rows].float() - before
            if matrix:
                actual = u.T @ actual @ v
            length2.add_((lam[rows] * actual.square()).sum())


class OnlineFisherAnchor(Viveka):
    """AdamW proposal followed by the exact self-Fisher proximal solve.

    Starts anchoring at the first step; call update_anchor() at each task
    boundary to replace both reference weights and self-Fisher at that point.
    Optional intra-task probes update only the self-Fisher.
    beta is the *unscaled* penalty; eta is the effective per-parameter LR.
    """

    # The proximal solve needs the orthonormal frame even when beta is zero.
    # Avoid an unintended shrinkage from round-tripping through FP16 columns.
    _compact_basis = False

    def __init__(self, model, lr=1e-3, *, beta=1., param_groups=None, intra_task_refresh: bool = False,
                 fisher_mode: str | None = None, **kwargs):
        if not 0 <= beta < math.inf:
            raise ValueError("anchor beta must be finite and nonnegative")
        # Only the proximal solve rotates; Adam's variance stays in parameter coordinates.
        kwargs["transport_v"] = False
        mode = (fisher_mode or "accumulated") if intra_task_refresh else "fixed"
        super().__init__(model, lr, param_groups=param_groups, fisher_mode=mode, **kwargs)
        if intra_task_refresh:
            self.param_groups[0]["intra_task_refresh"] = True
        for group in self.param_groups:
            group.setdefault("anchor_beta", beta)

    @property
    def intra_task_refresh(self):
        return self.param_groups[0].get("intra_task_refresh", False)

    @torch.no_grad()
    def update_anchor(self, *, generator=None, batches=None, max_tokens=2048, beta=None):
        with _ieee(self._first.device):
            blend = 0. if (beta is None or not self.n_refreshes) else beta
            if batches is not None:
                self._refresh(blend, generator, batches=batches, max_tokens=max_tokens)
            else:
                self._refresh(blend, generator)
            park = self.param_groups[0]["park_basis_on_cpu"]
            keep_grams = self.intra_task_refresh or (beta is not None and beta > 0)
            for group in self.param_groups:
                for p in group["params"]:
                    st = self.state[p]
                    if park and not keep_grams:
                        # Anchor uses a static K-FAC frame until the next update_anchor();
                        # retaining raw FP32 A/G Grams wastes 3-5 GB of host RAM.
                        st.pop("A", None)
                        st.pop("G", None)
                    st["theta_ref"] = p.detach().to("cpu" if park else p.device, dtype=torch.float32, copy=True)

    def refresh_curvature(self, model=None, *, generator=None, **kwargs):
        if model is not None and model is not self.model:
            raise ValueError("anchor model mismatch")
        if not self.n_refreshes:
            self.update_anchor(generator=generator)
        elif self.intra_task_refresh:
            super().refresh_curvature(model, generator=generator, **kwargs)

    def _step_param(self, p, group, length2):
        grad, st = p.grad.float(), self.state[p]
        _advance(st, grad)
        m = _first(st, grad, group["beta1"])
        direction = _scale(st, m, grad, group["beta2"], group["eps"])
        lr = group["lr"]
        if lr == 0:
            return
        if group["anchor_beta"] == 0 and not self.intra_task_refresh:
            if group["weight_decay"]:
                p.mul_(1 - lr * group["weight_decay"])
            p.add_(direction, alpha=-lr)
            return
        ref = st["theta_ref"]
        matrix = "Ur" in st
        lam = self._lambda(p)
        if matrix:
            u, v = st["Ur"].to(grad), st["Vs"].to(grad)
        for rows in _row_chunks(p, matrix):
            before = p[rows].to(torch.float32, copy=self.intra_task_refresh)
            if group["anchor_beta"] == 0:
                if group["weight_decay"]:
                    p[rows].mul_(1 - lr * group["weight_decay"])
                p[rows].add_(direction[rows], alpha=-lr)
            else:
                ref_r = ref[rows].to(grad.device, non_blocking=True)
                offset = (before - ref_r).add_(direction[rows], alpha=-lr)
                if group["weight_decay"]:
                    offset.add_(before, alpha=-lr * group["weight_decay"])
                if matrix:
                    offset = u.T @ offset @ v
                offset.div_(1 + lr * group["anchor_beta"] * lam[rows])
                if matrix:
                    offset = u @ offset @ v.T
                p[rows].copy_(offset.add_(ref_r))
            if self.intra_task_refresh:
                actual = p[rows].float() - before
                if matrix:
                    actual = u.T @ actual @ v
                length2.add_((lam[rows] * actual.square()).sum())
