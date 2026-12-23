"""A decoder-only Transformer with explicit maximal-update parameterization."""

import math
from dataclasses import dataclass
from typing import Iterator

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


@dataclass(frozen=True)
class MuPConfig:
    vocab_size: int = 50304
    d_model: int = 256
    n_layers: int = 4
    d_head: int = 64
    n_heads: int | None = None
    n_kv_heads: int | None = None
    d_ff: int | None = None
    base_d_model: int = 256
    base_d_head: int = 64
    base_std: float = 0.02
    depth_scale: bool = True
    readout_zero_init: bool = True
    norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    gradient_checkpointing: bool = False

    def __post_init__(self):
        if min(self.d_model, self.n_layers, self.d_head, self.vocab_size,
               self.base_d_model, self.base_d_head) < 1 or self.d_head % 2:
            raise ValueError("Dimensions must be positive and RoPE needs an even d_head")
        if min(self.base_std, self.norm_eps, self.rope_theta) <= 0:
            raise ValueError("base_std, norm_eps and rope_theta must be positive")
        heads = self.d_model // self.d_head if self.n_heads is None else self.n_heads
        if heads < 1 or heads * self.d_head != self.d_model:
            raise ValueError("Expected d_model == n_heads * d_head")
        kv_heads = self.n_kv_heads
        if kv_heads is None:
            kv_heads = heads // 2 if heads % 2 == 0 else heads
        if kv_heads < 1 or heads % kv_heads:
            raise ValueError("n_kv_heads must divide n_heads")
        d_ff = self.d_model * 5 // 2 if self.d_ff is None else self.d_ff
        if d_ff < 1:
            raise ValueError("d_ff must be positive")
        object.__setattr__(self, "n_heads", heads)
        object.__setattr__(self, "n_kv_heads", kv_heads)
        object.__setattr__(self, "d_ff", d_ff)

    @property
    def width_mult(self) -> float:
        return self.d_model / self.base_d_model


KV = tuple[Tensor, Tensor]
Cache = tuple[KV, ...]


@dataclass
class TransformerOutput:
    logits: Tensor
    past_key_values: Cache | None


def _rope_table(cfg: MuPConfig, positions: Tensor) -> tuple[Tensor, Tensor]:
    # Compute phases in FP32 even when the model or its autocast dtype is BF16.
    powers = torch.arange(0, cfg.d_head, 2, device=positions.device, dtype=torch.float32)
    phases = torch.outer(positions.float(), cfg.rope_theta ** (-powers / cfg.d_head))
    return phases.cos(), phases.sin()


def _rotate(x: Tensor, table: tuple[Tensor, Tensor]) -> Tensor:
    cos, sin = (t.to(x.dtype) for t in table)
    a, b = x.chunk(2, dim=-1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)


class Attention(nn.Module):
    def __init__(self, cfg: MuPConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.d_head = cfg.d_head
        self.scale = math.sqrt(cfg.base_d_head) / cfg.d_head
        self.q_proj = nn.Linear(cfg.d_model, cfg.n_heads * cfg.d_head, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * cfg.d_head, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * cfg.d_head, bias=False)
        self.o_proj = nn.Linear(cfg.n_heads * cfg.d_head, cfg.d_model, bias=False)
        self.q_norm = nn.RMSNorm(cfg.d_head, eps=cfg.norm_eps)
        self.k_norm = nn.RMSNorm(cfg.d_head, eps=cfg.norm_eps)

    def forward(self, x, table, mask, past, use_cache):
        batch, length, _ = x.shape
        q = self.q_proj(x).view(batch, length, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(x).view(batch, length, self.n_kv_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(x).view(batch, length, self.n_kv_heads, self.d_head).transpose(1, 2)
        # A FP32 norm weight can promote its result under autocast. Keep
        # attention and the stored keys in the projection dtype, like the values.
        q = _rotate(self.q_norm(q), table).to(v.dtype)
        k = _rotate(self.k_norm(k), table).to(v.dtype)
        if past is not None:
            k = torch.cat((past[0], k), dim=2)
            v = torch.cat((past[1], v), dim=2)
        present = (k, v) if use_cache else None
        groups = self.n_heads // self.n_kv_heads
        if groups > 1:
            k = k.repeat_interleave(groups, dim=1)
            v = v.repeat_interleave(groups, dim=1)
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, is_causal=past is None and length > 1, scale=self.scale
        )
        return self.o_proj(y.transpose(1, 2).reshape(batch, length, -1)), present


class SwiGLU(nn.Module):
    def __init__(self, cfg: MuPConfig):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.up_proj = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.down_proj = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    def __init__(self, cfg: MuPConfig):
        super().__init__()
        self.attn_norm = nn.RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.attn = Attention(cfg)
        self.mlp_norm = nn.RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.mlp = SwiGLU(cfg)

    def forward(self, x, table, mask, past, use_cache):
        y, present = self.attn(self.attn_norm(x), table, mask, past, use_cache)
        x = x + y
        return x + self.mlp(self.mlp_norm(x)), present


class ModernTransformer(nn.Module):
    def __init__(self, config: MuPConfig):
        super().__init__()
        self.config = config
        self.gradient_checkpointing = config.gradient_checkpointing
        self.embed_tokens = nn.Embedding(config.vocab_size, config.d_model)
        self.layers = nn.ModuleList(Block(config) for _ in range(config.n_layers))
        self.norm = nn.RMSNorm(config.d_model, eps=config.norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        nn.init.normal_(self.embed_tokens.weight, std=config.base_std)
        hidden_std = config.base_std / math.sqrt(config.width_mult)
        for name, module in target_linear_modules(self):
            std = hidden_std
            if config.depth_scale and name.endswith((".o_proj", ".down_proj")):
                std /= math.sqrt(2 * config.n_layers)
            nn.init.normal_(module.weight, std=std)
        if config.readout_zero_init:
            nn.init.zeros_(self.lm_head.weight)
        else:
            nn.init.normal_(self.lm_head.weight, std=config.base_std / config.width_mult)

    def get_input_embeddings(self):
        return self.embed_tokens

    def get_output_embeddings(self):
        return self.lm_head

    def forward(
        self, input_ids: Tensor, past_key_values: Cache | None = None, use_cache: bool = False
    ) -> TransformerOutput:
        batch, length = input_ids.shape
        offset = 0
        mask = None
        if past_key_values is not None:
            if len(past_key_values) != len(self.layers):
                raise ValueError("Expected one (key, value) pair per layer")
            offset = past_key_values[0][0].size(2)
            shape = (batch, self.config.n_kv_heads, offset, self.config.d_head)
            if any(k.shape != shape or v.shape != shape for k, v in past_key_values):
                raise ValueError(f"Expected cached keys and values of shape {shape}")
        positions = torch.arange(offset, offset + length, device=input_ids.device)
        table = _rope_table(self.config, positions)
        if past_key_values is not None and length > 1:
            # SDPA's is_causal triangle starts at column zero, not at the cache offset.
            mask = positions[:, None] >= torch.arange(offset + length, device=input_ids.device)
        x = self.embed_tokens(input_ids)
        cache = []
        for index, block in enumerate(self.layers):
            past = None if past_key_values is None else past_key_values[index]
            if self.training and self.gradient_checkpointing and not use_cache:
                x, _ = checkpoint(block, x, table, mask, past, False, use_reentrant=False)
            else:
                x, present = block(x, table, mask, past, use_cache)
                if use_cache:
                    cache.append(present)
        # An aligned Adam step in this matrix contributes O(d_model * lr / m)
        # to the logits. The forward divisor already supplies the 1/m factor.
        logits = self.lm_head(self.norm(x)) / self.config.width_mult
        return TransformerOutput(logits, tuple(cache) if use_cache else None)


def target_linear_modules(model: ModernTransformer) -> Iterator[tuple[str, nn.Linear]]:
    """Yield (qualified name, module) for just the hidden projection matrices."""
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and module is not model.lm_head:
            yield name, module


def muon_rms_scale(weight: Tensor) -> float:
    """Multiply a *raw polar/NS update* by this factor exactly once.

    For [out, in], the polar factor has spectral norm 1 and entry RMS
    1/sqrt(max(out, in)) at full rank. Scaling its spectral norm by
    sqrt(out/in) maps an aligned input of norm sqrt(in) to norm sqrt(out):
    the feature RMS update is O(lr), with no further width-dependent LR.
    Do not combine this convention with a Muon backend's built-in LR adjustment.
    """
    fan_out, fan_in = weight.shape
    return math.sqrt(fan_out / fan_in)


def mup_param_groups(
    model: ModernTransformer, *, base_lr: float, aux_lr_ratio: float = 1.0,
    weight_decay: float = 0.1, optimizer: str = "adamw", independent_wd: bool = True,
    opt_name: str | None = None,
) -> list[dict]:
    """Build disjoint groups for *all* weights. Muon uses AdamW on auxiliary groups.

    lr_scale is the width multiplier alone; aux_lr_ratio is applied separately
    to embeddings, readout and norms. independent_wd offsets width-dependent LR
    so that the decoupled shrinkage lr * weight_decay is invariant with width.
    """
    if opt_name is not None:
        if optimizer.lower() not in ("adamw", opt_name.lower()):
            raise ValueError("Conflicting optimizer and opt_name")
        optimizer = opt_name
    optimizer = optimizer.lower()
    if optimizer not in ("adamw", "soap", "viveka", "muon"):
        raise ValueError(f"Unknown optimizer: {optimizer}")
    groups = {kind: [] for kind in ("embed", "hidden_2d", "readout", "norm")}
    for param in model.parameters():
        if param is model.embed_tokens.weight:
            kind = "embed"
        elif param is model.lm_head.weight:
            kind = "readout"
        elif param.ndim == 1:
            kind = "norm"
        else:
            kind = "hidden_2d"
        groups[kind].append(param)
    result = []
    for kind, params in groups.items():
        hidden = kind == "hidden_2d"
        lr_scale = 1 / model.config.width_mult if hidden and optimizer != "muon" else 1.0
        wd_scale = 1 / lr_scale if independent_wd else 1.0
        if kind == "norm":
            wd_scale = 0.0
        result.append(dict(
            name=kind, kind=kind, params=params, lr_scale=lr_scale,
            lr=base_lr * lr_scale * (1.0 if hidden else aux_lr_ratio),
            wd_scale=wd_scale, weight_decay=weight_decay * wd_scale,
        ))
    return result


# Vary width only: fixed depth, head size, 2:1 GQA, FFN ratio and tokenizer.
LADDER_PRESETS = {
    name: MuPConfig(d_model=width, n_layers=16, d_head=32, base_d_head=32)
    for name, width in (
        ("proxy_25m", 192), ("scale_50m", 320), ("scale_150m", 704),
        ("scale_350m", 1152), ("scale_500m", 1472),
    )
}


def count_params(model: ModernTransformer) -> dict[str, int]:
    """Non-embedding excludes the input lookup table; the untied readout counts."""
    total = sum(p.numel() for p in model.parameters())
    return {"total": total, "non_embedding": total - model.embed_tokens.weight.numel()}
