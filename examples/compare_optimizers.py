"""Compare adaptation and drift from identical weights, data and seeds."""

import argparse
import copy
import time

import torch
from torch.nn import functional as F

from viveka import Viveka, build_optimizer
from viveka.metrics import optimizer_memory_bytes
from viveka.model_mup import ModernTransformer, MuPConfig

METHODS = ("adamw", "soap", "muon", "sst", "conatural", "conatural_adam", "anchor", "viveka")
HEADER = ("Method", "LR", "Final Task Loss", "Held-out Forward KL", "Peak VRAM (GB)",
          "Persistent State (GB)", "Wall (s)")


def problem(args):
    if args.tiny:
        torch.set_num_threads(1)
        model = ModernTransformer(MuPConfig(
            vocab_size=32, d_model=16, base_d_model=16, d_head=8, base_d_head=8,
            n_layers=2, readout_zero_init=False,
        ))
        # Learn a cyclic sequence; measure drift on unrelated random contexts.
        task = (torch.arange(13) + torch.tensor([[0], [7]])) % 32
        return model, task, torch.randint(32, (2, 12))

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model).float()
    task = "The capital of France is Paris. The capital of Italy is Rome. The capital of Japan is Tokyo."
    held = "Waves break along the shore as the tide comes in. Behind the dunes, a gull takes flight."
    return model, tokenizer(task, return_tensors="pt").input_ids, tokenizer(held, return_tensors="pt").input_ids


def task_loss(model, ids):
    logits = model(ids[:, :-1], use_cache=False).logits
    return F.cross_entropy(logits.flatten(0, 1), ids[:, 1:].flatten())


def _opt_kwargs(method, tiny):
    probe = dict(probe_rows=4, probe_len=12, probe_ctx_len=4, probe_batch_size=2) if tiny else dict(
        probe_rows=16, probe_len=128, probe_ctx_len=16, probe_batch_size=4
    )
    if method == "viveka":
        return dict(mu=10.0, v_floor=0.1, scale_mode="median", transport_v=True, **probe)
    if method in ("conatural", "conatural_adam"):
        return dict(mu=3.0, scale_mode="median", **probe)
    if method == "anchor":
        return dict(beta=1e5, scale_mode="median", **probe)
    if method == "sst":
        return dict(rank_frac=0.90, refresh_every=10)
    return {}


def compare(method, base, task, held, steps, lr, *, tiny=False):
    device = task.device
    torch.manual_seed(42)
    model = copy.deepcopy(base).to(device).eval()
    with torch.no_grad():
        ref = model(held, use_cache=False).logits.float().log_softmax(-1)

    opt = build_optimizer(method, model, lr=lr, **_opt_kwargs(method, tiny))
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    model.train()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        if isinstance(opt, Viveka) and opt.needs_refresh():
            opt.maybe_refresh()
        task_loss(model, task).backward()
        opt.step()

    with torch.no_grad():
        model.eval()
        loss = task_loss(model, task).item()
        current = model(held, use_cache=False).logits.float().log_softmax(-1)
        kl = (ref.exp() * (ref - current)).sum(-1).mean().item()
    elapsed = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
    state = optimizer_memory_bytes(opt)["total_state_bytes"]
    return (method, f"{lr:g}", f"{loss:.5f}", f"{kl:.6g}", f"{peak / 1e9:.4f}",
            f"{state / 1e9:.6f}", f"{elapsed:.2f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--optimizers", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M")
    parser.add_argument("--tiny", action="store_true", help="use a synthetic two-layer model offline")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    base, task, held = problem(args)
    task, held = task.to(args.device), held.to(args.device)
    lr = 1e-3 if args.tiny else 1e-5
    layout = "{:<14} | {:>6} | {:>15} | {:>19} | {:>14} | {:>21} | {:>8}"
    print(layout.format(*HEADER), flush=True)
    for method in args.optimizers:
        row = compare(method, base, task, held, args.steps, lr, tiny=args.tiny)
        print(layout.format(*row), flush=True)


if __name__ == "__main__":
    main()
