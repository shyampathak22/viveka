import math

import pytest
import torch
from torch.nn import functional as F

from viveka.baselines import Muon, SOAP
from viveka.model_mup import (
    LADDER_PRESETS, ModernTransformer, MuPConfig, count_params, muon_rms_scale,
    mup_param_groups, target_linear_modules,
)
from viveka.viveka import Viveka


@torch.no_grad()
def test_cache_matches_full_forward():
    torch.manual_seed(17)
    cfg = MuPConfig(d_model=64, d_head=16, n_layers=3, vocab_size=97,
                    depth_scale=False, readout_zero_init=False)
    model = ModernTransformer(cfg).eval()
    assert model.lm_head.weight.std().item() == pytest.approx(cfg.base_std / cfg.width_mult, rel=0.05)
    assert model.layers[0].attn.o_proj.weight.std().item() == pytest.approx(
        cfg.base_std / math.sqrt(cfg.width_mult), rel=0.05
    )
    tokens = torch.randint(cfg.vocab_size, (2, 16))
    full = model(tokens)
    assert full.past_key_values is None
    assert full.logits.shape == (2, 16, 97)
    assert full.logits.std() > 0.1  # Zero-init logits would make equivalence vacuous.
    for chunks in ([1] * 16, [5, 1, 7, 3]):
        cache, start, parts = None, 0, []
        for size in chunks:
            end = start + size
            result = model(tokens[:, start:end], past_key_values=cache, use_cache=True)
            parts.append(result.logits)
            cache = result.past_key_values
            assert len(cache) == cfg.n_layers
            for key, value in cache:
                assert key.shape == value.shape == (2, cfg.n_kv_heads, end, cfg.d_head)
            start = end
        torch.testing.assert_close(torch.cat(parts, dim=1), full.logits, atol=1e-4, rtol=0)


def test_parameterization():
    torch.manual_seed(29)
    cfg = MuPConfig(d_model=128, d_head=32, n_layers=2, vocab_size=256)
    model = ModernTransformer(cfg)
    assert model.get_input_embeddings() is model.embed_tokens
    assert model.get_output_embeddings() is model.lm_head
    assert model.lm_head.weight is not model.embed_tokens.weight
    assert torch.count_nonzero(model.lm_head.weight) == 0
    assert model.embed_tokens.weight.std().item() == pytest.approx(cfg.base_std, rel=0.04)
    proj = dict(target_linear_modules(model))
    assert len(proj) == 7 * cfg.n_layers
    for name, module in proj.items():
        expected = cfg.base_std / math.sqrt(cfg.width_mult)
        if name.endswith((".down_proj", ".o_proj")):
            expected /= math.sqrt(2 * cfg.n_layers)
        assert module.bias is None
        assert module.weight.std().item() == pytest.approx(expected, rel=0.04)
    for layer in model.layers:
        assert layer.attn.scale == math.sqrt(cfg.base_d_head) / cfg.d_head
    for optimizer in ("adamw", "soap", "viveka", "muon"):
        for independent_wd in (True, False):
            groups = mup_param_groups(
                model, base_lr=0.01, aux_lr_ratio=0.25, weight_decay=0.2,
                optimizer=optimizer, independent_wd=independent_wd,
            )
            params = [id(p) for g in groups for p in g["params"]]
            assert sorted(params) == sorted(map(id, model.parameters()))
            for g in groups:
                hidden = g["kind"] == "hidden_2d"
                scale = 1 / cfg.width_mult if hidden and optimizer != "muon" else 1.0
                assert g["lr_scale"] == scale
                assert g["lr"] == 0.01 * scale * (1.0 if hidden else 0.25)
                wd_scale = (1 / scale if independent_wd else 1.0) if g["kind"] != "norm" else 0
                assert g["wd_scale"] == wd_scale
                assert g["weight_decay"] == 0.2 * wd_scale
                if hidden:
                    assert set(map(id, g["params"])) == {id(m.weight) for m in proj.values()}
                if g["kind"] == "norm":
                    assert all(p.ndim == 1 and torch.all(p == 1) for p in g["params"])
    assert muon_rms_scale(model.layers[0].attn.k_proj.weight) == math.sqrt(0.5)


def test_checkpointed_backward():
    torch.manual_seed(23)
    model = ModernTransformer(MuPConfig(
        d_model=32, d_head=8, n_layers=2, vocab_size=48, readout_zero_init=False,
    ))
    tokens = torch.randint(48, (2, 7))
    model(tokens).logits.square().mean().backward()
    grads = [p.grad.clone() for p in model.parameters()]
    model.zero_grad(set_to_none=True)
    model.gradient_checkpointing = True
    model(tokens).logits.square().mean().backward()
    for p, expected in zip(model.parameters(), grads, strict=True):
        torch.testing.assert_close(p.grad, expected)


def test_ladder_presets():
    targets = dict(proxy_25m=25, scale_50m=50, scale_150m=150, scale_350m=350, scale_500m=500)
    assert LADDER_PRESETS.keys() == targets.keys()
    with torch.device("meta"):
        for name, cfg in LADDER_PRESETS.items():
            counts = count_params(ModernTransformer(cfg))
            assert counts["total"] / 1e6 == pytest.approx(targets[name], rel=0.05)
            assert counts["non_embedding"] == counts["total"] - cfg.vocab_size * cfg.d_model


def _coordinate_run(width, optimizer, input_ids, targets):
    torch.manual_seed(567)
    cfg = MuPConfig(d_model=width, d_head=64, base_d_model=256, n_layers=4, vocab_size=256)
    model = ModernTransformer(cfg).to(input_ids.device)
    # Raw polar updates have much smaller entrywise RMS than Adam updates.
    # Keep auxiliary Adam at the same LR in all runs and fix each hidden
    # optimizer's base LR across widths.
    aux_lr = 5e-4
    lr = 0.02 if optimizer == "muon" else aux_lr
    groups = mup_param_groups(
        model, base_lr=lr, aux_lr_ratio=aux_lr / lr,
        optimizer="adamw" if optimizer == "sp" else optimizer,
    )
    if optimizer == "sp":
        # Same random weights, data, norms, AdamW, etc. Remove only μP's LR
        # and forward factors (with ordinary unscaled decoupled decay).
        for g in groups:
            g["lr"] = lr
            g["lr_scale"] = 1.0
            g["wd_scale"] = 0.0 if g["kind"] == "norm" else 1.0
            g["weight_decay"] = 0.1 * g["wd_scale"]
    if optimizer == "muon":
        opt = Muon(model, lr=lr, param_groups=groups, spectral_mup_scale=True)
    elif optimizer == "soap":
        opt = SOAP(model, lr=lr, param_groups=groups, precond_freq=2)
    elif optimizer == "viveka":
        opt = Viveka(
            model, lr=lr, param_groups=groups, mu=0.05, v_floor=0.5,
            scale_mode="mean", probe_rows=4, probe_len=16, probe_ctx_len=1,
            probe_batch_size=4, refresh_geo_tol=1e9,
        )
    else:
        opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), foreach=False)
    activations = {}

    def capture(name):
        def hook(module, args, out):
            activations[name] = (out[0] if isinstance(out, tuple) else out).detach()
        return hook

    for i, block in enumerate(model.layers):
        block.attn.register_forward_hook(capture(f"attn/{i}"))
        block.mlp.register_forward_hook(capture(f"mlp/{i}"))
        block.register_forward_hook(capture(f"h/{i}"))

    # Observe the same batch immediately before/after each update. At step 1
    # zero readout blocks the hidden loss gradient; Δh is decoupled decay only.
    records, previous = {}, {}
    for step in range(7):
        if optimizer == "viveka" and step == 3:
            opt.param_groups[0]["geo_drift"] = 1.0
            opt.refresh_curvature(generator=torch.Generator(device=input_ids.device).manual_seed(1))
        logits = model(input_ids).logits
        if optimizer == "sp":
            logits = logits * cfg.width_mult  # cancel the model's 1/m
        activations["logits"] = logits.detach()
        if step in (1, 3, 6):
            for name, value in activations.items():
                records[step, name] = value.square().mean().sqrt().item()
                if name.startswith("h/") or name == "logits":
                    delta = value - previous[name]
                    records[step, "delta_" + name] = delta.square().mean().sqrt().item()
        if step < 6:
            previous = activations.copy()
            model.zero_grad(set_to_none=True)
            loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
            loss.backward()
            opt.step()
    return records


@pytest.mark.parametrize("optimizer", ["adamw", "muon", "soap", "viveka", "sp"])
def test_width_coordinates(optimizer):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokens = torch.randint(256, (8, 33), generator=torch.Generator().manual_seed(123)).to(device)
    widths = (128, 256, 512, 1024)
    runs = [_coordinate_run(w, optimizer, tokens[:, :-1], tokens[:, 1:]) for w in widths]
    ratios = {}
    for key in runs[0]:
        values = [r[key] for r in runs]
        assert all(math.isfinite(x) and x > 0 for x in values), (key, values)
        ratios[key] = max(values) / min(values)
    # Report worst cross-width ratio among all layers and all three snapshots
    # for each observable; assert each individual layer/snapshot, not an average.
    kinds = ("h", "attn", "mlp", "logits", "delta_h", "delta_logits")
    worst = {kind: max(v for (_, name), v in ratios.items() if name.split("/")[0] == kind)
             for kind in kinds}
    print(f"{optimizer}, widths={widths}, max/min: " +
          ", ".join(f"{kind}={value:.3f}" for kind, value in worst.items()))
    if optimizer == "sp":
        assert ratios[1, "delta_logits"] > 2.2
    else:
        key = max(ratios, key=ratios.get)
        assert ratios[key] < 2.2, (key, ratios[key], [r[key] for r in runs])
