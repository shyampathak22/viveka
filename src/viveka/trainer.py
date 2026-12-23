"""Training and evaluation entry points. Steps are one-based optimizer updates."""

import copy
import json
import math
import time
from collections.abc import Mapping
from contextlib import ExitStack
from inspect import signature
from itertools import islice
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .analysis import compute_continual_cohorts
from .baselines import CoNaturalGradient, Muon, OnlineFisherAnchor, SubspaceTuning
from .metrics import ContinualMatrix, _batch, _eval_forward, eval_lm_bpb_and_kl
from .sweeps import build_optimizer, make_cosine_scheduler
from .theory_probes import measure_circuit_reclamation, measure_kfac_step_diagnostics
from .viveka import Viveka, _ieee, _logits


def _json_value(value):
    if isinstance(value, Mapping):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, (np.ndarray, torch.Tensor)):
        return _json_value(value.tolist())
    if isinstance(value, np.generic):
        value = value.item()
    return None if isinstance(value, float) and not math.isfinite(value) else value


def _result(data, result_path):
    data = _json_value(data)
    if result_path is not None:
        path = Path(result_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(mode="w", dir=path.parent, delete=False, encoding="utf-8") as file:
            try:
                json.dump(data, file, allow_nan=False)
                file.close()
                Path(file.name).replace(path)
            finally:
                Path(file.name).unlink(missing_ok=True)
    return data


def _repeat(batches):
    while True:
        iterator = iter(batches)
        item = next(iterator, None)
        if item is None:
            raise ValueError("training batches exhausted; use a re-iterable dataset or an infinite stream")
        yield item
        yield from iterator


def _batch_dict(batch):
    # suites.tokenize_sft_examples returns an SFTBatch named tuple.
    return batch._asdict() if hasattr(batch, "_asdict") else batch


def _place_model(model, device, optimizer=None):
    actual = next(model.parameters()).device
    selected = torch.device(device) if device is not None else actual
    if selected.type == "cuda" and selected.index is None:
        selected = torch.device("cuda", torch.cuda.current_device())
    if optimizer is None:
        if actual != selected:
            model.to(selected)
        return selected
    upcast = any(p.requires_grad and p.dtype != torch.float32 for p in model.parameters())
    if actual != selected or upcast:
        if optimizer.state:
            raise ValueError("place FP32 weights on the training device before loading existing optimizer state")
        # Across device types Module.to can replace Parameter objects. Preserve
        # the objects already held in the optimizer's groups and Fisher maps.
        swap = torch.__future__.get_swap_module_params_on_conversion()
        torch.__future__.set_swap_module_params_on_conversion(True)
        try:
            model.to(device=selected, dtype=torch.float32)
        finally:
            torch.__future__.set_swap_module_params_on_conversion(swap)
    if hasattr(optimizer, "device"):
        optimizer.device = selected
    return selected


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def _eval_metrics(model, batches, device, *, ref_model=None, ref_logprobs=None, tokenizer=None):
    metrics = eval_lm_bpb_and_kl(model, map(_batch_dict, batches), device=device, ref_model=ref_model,
                                 ref_logprobs=ref_logprobs, tokenizer=tokenizer)
    if metrics["kl"] is None or metrics["kl"] > 1e-6 or ref_model is model:
        return metrics
    # Near the base, the two FP32 log normalizers can lose the entire signal
    # (even yield a negative KL). Re-score only this cancellation regime with
    # FP64 log-softmax and summation, still using bounded full-vocabulary chunks.
    ref_device = next(ref_model.parameters()).device if ref_model is not None else device
    stacked = isinstance(ref_logprobs, (torch.Tensor, np.ndarray))
    refs = None if ref_logprobs is None or stacked else iter(ref_logprobs)
    offset, total = 0, 0.
    with ExitStack() as stack:
        for net in (model,) if ref_model is None else (model, ref_model):
            for mod in net.modules():
                stack.callback(setattr, mod, "training", mod.training)
            net.eval()
        for dev in {device, ref_device}:
            stack.enter_context(_ieee(dev))
        forward = _eval_forward(model)
        ref_forward = _eval_forward(ref_model) if ref_model is not None else None
        for batch in batches:
            ids, labels, mask = _batch(_batch_dict(batch), device)
            cached = next(refs) if refs is not None else None
            if stacked:
                rows = torch.as_tensor(ref_logprobs)
                if rows.ndim == 2:
                    rows = rows[None]
                cached = rows[offset:offset + len(ids)]
            if cached is not None:
                cached = torch.as_tensor(cached)
                if cached.ndim == 2:
                    cached = cached[None]
            offset += len(ids)
            for i in range(len(ids)):
                x, attn = ids[i:i + 1, :-1], mask[i:i + 1, :-1]
                valid = attn[0].bool() & mask[i, 1:].bool() & labels[i, 1:].ne(-100)
                other = ref_forward(x.to(ref_device), attn.to(ref_device), 128) if ref_forward else None
                start = 0
                for logits in forward(x, attn, 128):
                    end = start + len(logits)
                    use = valid[start:end]
                    ref = next(other) if other is not None else cached[i, start:end]
                    lp = ref.to(device)[use].double().log_softmax(-1)
                    lq = logits[use].double().log_softmax(-1)
                    terms = torch.where(lp == -torch.inf, 0., lp.exp() * (lp - lq))
                    total += terms.sum().item()
                    start = end
    metrics["kl"] = max(total / metrics["total_tokens"], 0.)
    return metrics


def _base_factors(optimizer):
    factors = {}
    for name, geom in optimizer.precond_factors().items():
        state = optimizer.state[optimizer.matrices[name]]
        true_frame = dict(geom, Q_L=state.get("true_Ur", geom["Q_L"]),
                          Q_R=state.get("true_Vs", geom["Q_R"]))
        is_cuda = optimizer.matrices[name].is_cuda
        factors[name] = {
            k: v.detach().to("cpu", dtype=torch.float16 if (is_cuda and k in ("Q_L", "Q_R")) else v.dtype, copy=True)
            for k, v in true_frame.items()
        }
    return factors


def _task_factors(optimizer):
    if isinstance(optimizer, (Muon, SubspaceTuning, CoNaturalGradient)):
        # These updates have no single diagonal Adam scaling for the leakage probe.
        return {}
    factors = optimizer.precond_factors()
    # Viveka exposes its frame; augment it with the actual gated Adam scaling.
    # A proximal anchor is not diagonal in a single common Adam/Fisher frame.
    if isinstance(optimizer, Viveka) and not isinstance(optimizer, OnlineFisherAnchor):
        groups = {p: group for group in optimizer.param_groups for p in group["params"]}
        for name, f in factors.items():
            p = optimizer.matrices[name]
            group, st = groups[p], optimizer.state[p]
            if "exp_avg_sq" in st:
                v = st["exp_avg_sq"] / (1 - group["beta2"] ** st["step"])
                denom = (v + group["v_floor"]**2 * v.mean()).sqrt().add_(group["eps"])
                f["x"] = optimizer.gate_tensor(p).cpu() / denom.cpu()
    return factors


class _Updates:
    """One shared, token-weighted update path for SFT and pretraining."""

    def __init__(self, model, optimizer, device, bf16, compile_model=False):
        self.model, self.optimizer, self.device = model, optimizer, device
        self.forward = torch.compile(model) if compile_model else model
        args = signature(model.forward).parameters
        self.masked = "attention_mask" in args
        self.no_cache = {"use_cache": False} if "use_cache" in args else {}
        self.bf16 = bf16 and device.type in ("cpu", "cuda")
        self.probe_seconds = 0.

    def refresh(self):
        opt = self.optimizer
        if isinstance(opt, Viveka):
            if not opt.needs_refresh():
                opt.maybe_refresh()
                return
            _sync(self.device)
            start = time.perf_counter()
            opt.maybe_refresh()
            _sync(self.device)
            self.probe_seconds += time.perf_counter() - start

    def step(self, batches, grad_accum, max_grad_norm, f0=None, *, step_out=None):
        opt = self.optimizer
        self.model.train()
        opt.zero_grad(set_to_none=True)
        self.refresh()
        count = torch.zeros((), dtype=torch.long, device=self.device)
        nats = torch.zeros((), dtype=torch.float64, device=self.device)
        for _ in range(grad_accum):
            ids, labels, mask = _batch(_batch_dict(next(batches)), self.device)
            valid = mask[:, :-1].bool() & mask[:, 1:].bool()
            targets = labels[:, 1:].masked_fill(~valid, -100)
            kwargs = dict(self.no_cache)
            if self.masked:
                kwargs["attention_mask"] = mask[:, :-1]
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.bf16):
                logits = _logits(self.forward(ids[:, :-1], **kwargs))
                loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]),
                                       targets.reshape(-1), reduction="sum", ignore_index=-100)
            loss.backward()
            nats += loss.detach()
            count += targets.ne(-100).sum()
            del logits, loss
        ntokens = int(count)
        if not ntokens:
            raise ValueError("optimizer update contains no scored labels")
        with torch.autocast(self.device.type, enabled=False):
            for p in self.model.parameters():
                if p.grad is not None:
                    p.grad.div_(ntokens)
            if max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_grad_norm, error_if_nonfinite=True)
            if f0 is not None or step_out is not None:
                params = {n: p for n, p in opt.matrices.items() if (f0 is None or n in f0) and p.grad is not None}
                # Reuse the CPU weight snapshot as the actual delta for all probes.
                delta = {n: p.detach().to("cpu", copy=True) for n, p in params.items()}
                grads = {n: p.grad.detach().to("cpu", copy=True) for n, p in params.items()}
            opt.step()
            diag = None
            if f0 is not None or step_out is not None:
                for n, p in params.items():
                    torch.sub(p.detach().cpu(), delta[n], out=delta[n])
                if step_out is not None:
                    step_out.update(grads=grads, delta=delta)
            if f0 is not None:
                diag = measure_kfac_step_diagnostics(grads, delta, f0, task_factors=_task_factors(opt),
                                                     device=self.device)
        return float(nats), ntokens, diag


def train_sft_stage(model, optimizer, batches, *, steps, grad_accum=1, max_grad_norm=1.0,
                    warmup_frac=0.05, bf16=True, device=None, probe_steps=None, f0_factors=None,
                    seed=0, result_path=None, track_weight_l2=True, final_step_out=None):
    """Fit one stage. Batches are token IDs, (ids, labels) or HF batch dicts.
    Probe snapshots use the clipped gradient and the actual applied delta.
    Supply a common base Fisher for cross-optimizer/cross-stage comparisons.
    An optional final_step_out dict receives the last CPU grads and delta by
    reference so additional diagnostics need no duplicate model-sized copies.
    """
    if seed is not None:
        torch.manual_seed(seed)
    if grad_accum < 1 or not 0 <= warmup_frac <= 1:
        raise ValueError("invalid accumulation or warmup")
    device = _place_model(model, device, optimizer)
    update = _Updates(model, optimizer, device, bf16)
    scheduler = make_cosine_scheduler(optimizer, steps, int(steps * warmup_frac))
    probes = set(() if probe_steps is None else probe_steps)
    if probes and f0_factors is None:
        if not isinstance(optimizer, Viveka):
            raise ValueError("supply f0_factors to probe a baseline's steps")
        update.refresh()
        f0_factors = _base_factors(optimizer)
    iterator = _repeat(batches)
    nats, tokens, diagnostics = 0., 0, []
    refreshes_start = getattr(optimizer, "n_refreshes", 0)
    w_before = ([p.detach().float().cpu().clone() for p in model.parameters() if p.requires_grad]
                if track_weight_l2 else None)
    _sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t_start = time.perf_counter()
    for step in range(1, steps + 1):
        loss, n, diag = update.step(iterator, grad_accum, max_grad_norm, f0_factors if step in probes else None,
                                    step_out=final_step_out if step == steps else None)
        scheduler.step()
        nats += loss
        tokens += n
        if diag is not None:
            diagnostics.append(dict(step=step, **diag))
    _sync(device)
    train_wall_s = time.perf_counter() - t_start
    peak_vram = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
    w_l2 = None
    if w_before is not None:
        l2_sq = sum(float((p.detach().float().cpu() - b).square().sum(dtype=torch.float64))
                    for p, b in zip((p for p in model.parameters() if p.requires_grad), w_before, strict=True))
        w_l2 = math.sqrt(l2_sq)
        del w_before
    return _result(dict(steps=steps, train_tokens=tokens, train_token_nll=nats / tokens,
                        train_wall_time_s=train_wall_s,
                        throughput_tok_s=tokens / train_wall_s if train_wall_s > 0 else 0.0,
                        peak_gpu_vram_bytes=peak_vram,
                        refresh_count=getattr(optimizer, "n_refreshes", 0) - refreshes_start,
                        weight_l2_delta=w_l2,
                        theory_probes=diagnostics, probe_wall_time_s=update.probe_seconds), result_path)


def _field(obj, key, default=None):
    return obj.get(key, default) if isinstance(obj, Mapping) else getattr(obj, key, default)


def _encode(tokenizer, text):
    return list(tokenizer.encode(text, add_special_tokens=False))


def _prompt_ids(tokenizer, prompt):
    ids = _encode(tokenizer, prompt)
    if not ids:
        start = getattr(tokenizer, "bos_token_id", None)
        ids = [tokenizer.eos_token_id if start is None else start]
    return ids


@torch.inference_mode()
def evaluate_generation_task(model, tokenizer, examples, score_fn, *, max_new_tokens=64, batch_size=16,
                             device=None, max_prompt_tokens=None):
    """Greedy continuations only. Return paired scores in original example order."""
    device = _place_model(model, device)
    examples = list(examples)
    if batch_size < 1 or max_new_tokens < 1:
        raise ValueError("positive generation budget and batch size required")
    eos = tokenizer.eos_token_id
    pad = getattr(tokenizer, "pad_token_id", None)
    pad = eos if pad is None else pad
    if pad is None:
        raise ValueError("generation requires a pad or EOS token")
    hf = callable(getattr(model, "generate", None))
    prompts = [_prompt_ids(tokenizer, _field(ex, "prompt")) for ex in examples]
    context = getattr(getattr(model, "config", None), "max_position_embeddings", None)
    if context is not None:
        limit = context - max_new_tokens
        max_prompt_tokens = limit if max_prompt_tokens is None else min(limit, max_prompt_tokens)
    if max_prompt_tokens is not None:
        if max_prompt_tokens < 1:
            raise ValueError("generation budget leaves no room for a prompt")
        prompts = [ids[-max_prompt_tokens:] for ids in prompts]
    # The native cached transformer has no padding mask. Equal-length buckets
    # preserve both RoPE positions and attention exactly without serial decoding.
    buckets = {}
    for i, ids in enumerate(prompts):
        buckets.setdefault(None if hf else len(ids), []).append(i)
    scores = [None] * len(examples)
    modes = [(m, m.training) for m in model.modules()]
    gc_was_on = bool(getattr(model, "is_gradient_checkpointing", False))
    if gc_was_on and callable(getattr(model, "gradient_checkpointing_disable", None)):
        model.gradient_checkpointing_disable()
    model.eval()
    try:
        for indices in buckets.values():
            for start in range(0, len(indices), batch_size):
                batch = indices[start:start + batch_size]
                width = max(len(prompts[i]) for i in batch)
                ids = torch.full((len(batch), width), pad, dtype=torch.long, device=device)
                mask = torch.zeros_like(ids)
                for row, i in enumerate(batch):
                    ids[row, -len(prompts[i]):] = torch.tensor(prompts[i], device=device)
                    mask[row, -len(prompts[i]):] = 1
                if hf:
                    gen_kwargs = dict(input_ids=ids, attention_mask=mask, do_sample=False, use_cache=True,
                                      pad_token_id=pad, max_new_tokens=max_new_tokens)
                    if eos is not None:
                        gen_kwargs["eos_token_id"] = eos
                    # Clear sampling fields from model generation_config (e.g. Qwen3) to keep greedy deterministic.
                    gen_cfg = getattr(model, "generation_config", None)
                    if gen_cfg is not None:
                        for key in ("temperature", "top_p", "top_k"):
                            if getattr(gen_cfg, key, None) is not None:
                                gen_kwargs[key] = None
                    out = model.generate(**gen_kwargs)
                    generated = out[:, width:]
                else:
                    past, generated = None, []
                    done = torch.zeros(len(batch), device=device, dtype=torch.bool)
                    for _ in range(max_new_tokens):
                        out = model(ids, past_key_values=past, use_cache=True)
                        past = out.past_key_values
                        ids = _logits(out)[:, -1].argmax(-1, keepdim=True)
                        generated.append(ids)
                        if eos is not None:
                            done |= ids[:, 0].eq(eos)
                            if done.all():
                                break
                    generated = torch.cat(generated, dim=1)
                for i, tokens in zip(batch, generated.tolist(), strict=True):
                    if eos in tokens:
                        tokens = tokens[:tokens.index(eos)]
                    pred = tokenizer.decode(tokens, skip_special_tokens=True)
                    ex = examples[i]
                    scores[i] = float(score_fn(pred, _field(ex, "answer"), _field(ex, "meta", {})))
    finally:
        for mod, mode in modes:
            mod.training = mode
        if gc_was_on and callable(getattr(model, "gradient_checkpointing_enable", None)):
            model.gradient_checkpointing_enable()
    return dict(score=float(np.mean(scores)) if scores else None, per_item=scores, n=len(scores))


def _answer_row(ex, tokenizer, limit, train):
    prompt = _prompt_ids(tokenizer, _field(ex, "prompt"))
    answer = _encode(tokenizer, _field(ex, "answer"))
    if train and tokenizer.eos_token_id is not None:
        answer = answer[:limit - 2]
        answer.append(tokenizer.eos_token_id)
    answer = answer[:limit - 1]
    prompt = prompt[-(limit - len(answer)):]
    return prompt + answer, [-100] * len(prompt) + answer


def _collate_rows(rows, pad):
    width = max(len(ids) for ids, _ in rows)
    ids = torch.full((len(rows), width), pad, dtype=torch.long)
    labels = torch.full_like(ids, -100)
    mask = torch.zeros_like(ids)
    for i, (x, y) in enumerate(rows):
        ids[i, :len(x)] = torch.tensor(x)
        labels[i, :len(y)] = torch.tensor(y)
        mask[i, :len(x)] = 1
    return dict(input_ids=ids, labels=labels, attention_mask=mask)


def _shuffled_batches(rows, batch_size, pad, rng):
    while True:
        order = rng.permutation(len(rows))
        for start in range(0, len(order), batch_size):
            yield _collate_rows([rows[i] for i in order[start:start + batch_size]], pad)


@torch.inference_mode()
def evaluate_mc_anchor_task(model, tokenizer, examples, device):
    """Exact length-normalized conditional log-likelihood multiple-choice accuracy."""
    model.eval()
    gc_was_on = bool(getattr(model, "is_gradient_checkpointing", False))
    if gc_was_on and callable(getattr(model, "gradient_checkpointing_disable", None)):
        model.gradient_checkpointing_disable()
    correct = []
    try:
        for ex in examples:
            prompt_ids = tokenizer.encode(_field(ex, "prompt"), add_special_tokens=False)
            meta = _field(ex, "meta", {})
            scores = []
            for choice in meta["choices"]:
                c_ids = tokenizer.encode(choice, add_special_tokens=False)
                ids = torch.tensor([prompt_ids + c_ids], dtype=torch.long, device=device)
                logits = _logits(model(ids, use_cache=False))[0].float()
                start = len(prompt_ids) - 1
                logp = F.log_softmax(logits[start:start + len(c_ids)], dim=-1)
                tgt = torch.tensor(c_ids, dtype=torch.long, device=device)
                scores.append(logp.gather(-1, tgt[:, None]).mean().item())
            correct.append(1 if int(np.argmax(scores)) == meta["answer_index"] else 0)
    finally:
        if gc_was_on and callable(getattr(model, "gradient_checkpointing_enable", None)):
            model.gradient_checkpointing_enable()
    return dict(acc=float(np.mean(correct)) if correct else None, per_item=correct, n=len(correct))


def run_continual_sequence(model_fn, tokenizer, tasks, *, opt_name, lr, opt_kwargs=None, steps_per_task=200,
                           batch_size=4, grad_accum=4, max_seq_len=512, seed=0, device=None,
                           eval_anchor_batches=None, eval_mc_anchors=None, ref_logprobs=None,
                           collect_theory_probes=False, collect_fisher_snapshots=False, snapshot_top_k=16,
                           compositional_thread=None, max_new_tokens=None, bf16=True, eval_split="eval",
                           boundary_refresh: str = "none", boundary_beta: float | None = None,
                           boundary_max_tokens: int = 2048,
                           result_path=None):
    """Tasks have name, train, eval/test, and score_fn fields. Examples
    have prompt, answer and meta. Suite thread indices are zero-based; Fisher
    row numbers in circuit_reclamation include the base row. Snapshots include
    any requested task-boundary refresh. Generation defaults to each task's budget.
    """
    if max_seq_len < 2 or batch_size < 1 or steps_per_task < 1 or eval_split not in ("eval", "test"):
        raise ValueError("invalid sequence length, batch size or step budget")
    if boundary_refresh not in ("none", "self_probe", "live_stream"):
        raise ValueError("boundary_refresh must be 'none', 'self_probe' or 'live_stream'")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = model_fn().float()
    device = torch.device(device or next(model.parameters()).device)
    model.to(device)
    optimizer = build_optimizer(opt_name, model, lr=lr, **(opt_kwargs or {}))
    if compositional_thread is None:
        compositional_thread = _field(tasks, "compositional_thread", ())
    tasks = list(_field(tasks, "tasks", tasks))
    matrix = ContinualMatrix(len(tasks))
    pad = getattr(tokenizer, "pad_token_id", None)
    pad = tokenizer.eos_token_id if pad is None else pad
    held_out = []
    for task in tasks:
        examples = _field(task, eval_split)
        examples = list(examples) if examples is not None else []
        if not examples:
            raise ValueError("each task needs nonempty held-out examples")
        rows = [_answer_row(ex, tokenizer, max_seq_len, False) for ex in examples]
        held_out.append((examples, [_collate_rows(rows[i:i + batch_size], pad)
                                    for i in range(0, len(rows), batch_size)]))
    if eval_anchor_batches is not None:
        eval_anchor_batches = list(eval_anchor_batches)
    if ref_logprobs is not None and eval_anchor_batches is None:
        raise ValueError("reference log probabilities require matching anchor batches")
    if ref_logprobs is not None and iter(ref_logprobs) is ref_logprobs:
        ref_logprobs = list(ref_logprobs)
    reference = None
    if eval_anchor_batches is not None and ref_logprobs is None:
        # Park reference weights on CPU during training so 16GB GPUs keep full headroom.
        reference = copy.deepcopy(model).to("cpu").eval().requires_grad_(False)

    f0 = None
    snapshots, stages, bpb_rows, nll_rows, anchor_nll_rows, mc_rows, w_l2_rows, item_rows = (
        [], [], [], [], [], [], [], []
    )
    fisher_optimizer = isinstance(optimizer, Viveka)
    # Matched anchors also consume the final boundary probe, like Viveka.
    refresh_at_boundary = fisher_optimizer and boundary_refresh != "none" and (
        not isinstance(optimizer, OnlineFisherAnchor) or optimizer.intra_task_refresh
    )
    if collect_theory_probes or fisher_optimizer:
        observer = optimizer if fisher_optimizer else Viveka(model)
        observer.maybe_refresh(generator=torch.Generator(device=device).manual_seed(seed))
        if collect_theory_probes:
            f0 = _base_factors(observer)
        del observer

    def evaluate(t):
        scores, bpbs, nlls, items = [], [], [], []
        for task, (examples, batches) in zip(tasks, held_out, strict=True):
            budget = _field(task, "max_new_tokens", 64) if max_new_tokens is None else max_new_tokens
            gen = evaluate_generation_task(model, tokenizer, examples, _field(task, "score_fn"),
                                           max_new_tokens=budget,
                                           batch_size=batch_size, device=device, max_prompt_tokens=max_seq_len)
            scores.append(gen["score"])
            items.append(gen["per_item"])
            lm = eval_lm_bpb_and_kl(model, batches, tokenizer=tokenizer, device=device)
            bpbs.append(lm["bpb"])
            nlls.append(lm["token_nll"])
        anchor_bpb, anchor_nll, kl = None, None, 0.0 if t == 0 else None
        if eval_anchor_batches is not None:
            anchor_ref = model if t == 0 and ref_logprobs is None else reference
            moved_ref = anchor_ref is not None and anchor_ref is not model and device.type == "cuda"
            if moved_ref:
                anchor_ref.to(device)
            try:
                anchor = _eval_metrics(model, eval_anchor_batches, device, ref_model=anchor_ref,
                                       ref_logprobs=ref_logprobs, tokenizer=tokenizer)
            finally:
                if moved_ref:
                    anchor_ref.to("cpu")
                    torch.cuda.empty_cache()
            anchor_bpb, anchor_nll, kl = anchor["bpb"], anchor["token_nll"], anchor["kl"]
            if t == 0:
                if abs(kl) > 1e-6:
                    raise ValueError("anchor reference does not match the base model")
                kl = 0.0
        mc_row = None
        if eval_mc_anchors is not None and (t == 0 or t == len(tasks)):
            mc_row = {name: evaluate_mc_anchor_task(model, tokenizer, exs, device)
                      for name, exs in eval_mc_anchors.items()}
        mc_rows.append(mc_row)
        w_l2 = 0.0
        if reference is not None and t > 0:
            w_l2 = math.sqrt(sum(
                float((p.detach().float().cpu() - r.detach().float().cpu()).square().sum(dtype=torch.float64))
                for p, r in zip(model.parameters(), reference.parameters(), strict=True)
            ))
        w_l2_rows.append(w_l2)
        matrix.record(t, scores, base_kl=kl, anchor_scores=anchor_bpb)
        bpb_rows.append(bpbs)
        nll_rows.append(nlls)
        anchor_nll_rows.append(anchor_nll)
        item_rows.append(items)
        if collect_fisher_snapshots and fisher_optimizer:
            snapshots.append(optimizer.snapshot_fisher_stats(top_k=snapshot_top_k))

    evaluate(0)
    for t, task in enumerate(tasks, 1):
        train = _field(task, "train")
        if train is None:
            raise ValueError("each task needs training examples")
        rows = [_answer_row(ex, tokenizer, max_seq_len, True) for ex in train]
        if not rows:
            raise ValueError("empty training task")
        need_live = (
            boundary_refresh == "live_stream"
            and (refresh_at_boundary or (t < len(tasks) and isinstance(optimizer, OnlineFisherAnchor)))
        )
        if need_live:
            # Reconstruct only batches actually consumed, without advancing the
            # training shuffle or retaining examples across task boundaries.
            live_batches = islice(_shuffled_batches(rows, batch_size, pad, copy.deepcopy(rng)),
                                  steps_per_task * grad_accum)
        probes = {1, 10, 50, 100, steps_per_task} if collect_theory_probes else ()
        stage = train_sft_stage(model, optimizer, _shuffled_batches(rows, batch_size, pad, rng),
                                steps=steps_per_task, grad_accum=grad_accum, probe_steps=probes,
                                f0_factors=f0, device=device, bf16=bf16, seed=None)
        if refresh_at_boundary or (t < len(tasks) and isinstance(optimizer, OnlineFisherAnchor)):
            optimizer.zero_grad(set_to_none=True)
            before = optimizer.n_refreshes
            _sync(device)
            start = time.perf_counter()
            generator = torch.Generator(device=device).manual_seed(seed * 100 + t)
            if isinstance(optimizer, OnlineFisherAnchor):
                if boundary_refresh == "live_stream":
                    anchor_beta_blend = (
                        boundary_beta if boundary_beta is not None
                        else optimizer.n_refreshes / (optimizer.n_refreshes + 1)
                    )
                    optimizer.update_anchor(
                        generator=generator, batches=live_batches,
                        max_tokens=boundary_max_tokens, beta=anchor_beta_blend,
                    )
                    del live_batches
                else:
                    optimizer.update_anchor(generator=generator)
            elif boundary_refresh == "self_probe":
                optimizer.refresh_curvature(force=True, beta=boundary_beta, generator=generator)
            else:
                optimizer.refresh_from_batches(live_batches, beta=boundary_beta, max_tokens=boundary_max_tokens,
                                               generator=generator)
                del live_batches
            _sync(device)
            elapsed = time.perf_counter() - start
            stage["refresh_count"] += optimizer.n_refreshes - before
            stage["probe_wall_time_s"] += elapsed
            stage["train_wall_time_s"] += elapsed
            stage["throughput_tok_s"] = stage["train_tokens"] / stage["train_wall_time_s"]
            if device.type == "cuda":
                stage["peak_gpu_vram_bytes"] = torch.cuda.max_memory_allocated(device)
        del rows
        stages.append(stage)
        evaluate(t)
    cohorts = compute_continual_cohorts(item_rows, mc_rows if eval_mc_anchors is not None else None)
    reclamation = {}
    if snapshots:
        for i in compositional_thread or ():
            reclamation[str(i + 1)] = measure_circuit_reclamation(snapshots, i + 1, summary_only=True)
    snap_summaries = [
        {
            name: {k: v for k, v in info.items() if not k.endswith("_top") and not k.endswith("_indices") and k not in ("r", "s", "row_mean")}
            for name, info in snap.items()
        }
        for snap in snapshots
    ]
    return _result(dict(seed=seed, optimizer=opt_name, lr=lr, split=eval_split, tasks=[_field(t, "name") for t in tasks],
                        R=matrix.R, OP=matrix.overall_performance(), BWT=matrix.backward_transfer(),
                        FWT=matrix.forward_transfer(), bpb_matrix=bpb_rows, nll_matrix=nll_rows,
                        per_item=item_rows, cohorts=cohorts, base_kl=matrix.base_kl, anchor_bpb=matrix.anchor_scores,
                        anchor_nll=anchor_nll_rows, anchor_mc=mc_rows, weight_l2_from_base=w_l2_rows,
                        boundary_refresh=boundary_refresh, boundary_beta=boundary_beta,
                        total_refreshes=getattr(optimizer, "n_refreshes", 0),
                        stages=stages, fisher_snapshots=snap_summaries, circuit_reclamation=reclamation), result_path)


def run_pretrain_loop(model, optimizer, train_dataset, val_datasets_by_domain, *, total_steps, batch_size,
                      grad_accum=1, eval_every=200, warmup_steps=100, max_grad_norm=1.0, bf16=True,
                      compile_model=False, device=None, ref_model=None, domain_val_bytes=None,
                      seed=0, result_path=None):
    """Evaluate at every interval and the final step. Overall BPB pools nats
    and bytes across held-out domains; throughput counts real training targets
    and includes optimizer/probe time but excludes validation.
    """
    if min(batch_size, grad_accum, eval_every) < 1 or not val_datasets_by_domain:
        raise ValueError("positive batch/accumulation/eval interval and validation domains required")
    if ref_model is model:
        raise ValueError("use a distinct, frozen base model to measure predictive drift")
    torch.manual_seed(seed)
    device = _place_model(model, device, optimizer)
    generator = torch.Generator().manual_seed(seed)
    train = _repeat(DataLoader(train_dataset, batch_size=batch_size, generator=generator))
    scheduler = make_cosine_scheduler(optimizer, total_steps, warmup_steps)
    update = _Updates(model, optimizer, device, bf16, compile_model)
    history, train_nats, train_tokens, train_seconds = [], 0., 0, 0.
    refreshes_at_start = getattr(optimizer, "n_refreshes", 0)
    _sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    for step in range(1, total_steps + 1):
        nats, n, _ = update.step(train, grad_accum, max_grad_norm)
        train_nats += nats
        train_tokens += n
        scheduler.step()
        if step % eval_every and step < total_steps:
            continue
        _sync(device)
        train_seconds += time.perf_counter() - start
        per_domain = {}
        for domain, dataset in val_datasets_by_domain.items():
            batches = DataLoader(dataset, batch_size=batch_size, generator=generator)
            metrics = _eval_metrics(model, batches, device, ref_model=ref_model)
            meta = (domain_val_bytes or {}).get(domain, getattr(dataset, "meta", None))
            if isinstance(meta, Mapping):
                if meta["total_tokens"] != metrics["total_tokens"]:
                    raise ValueError(f"{domain}: byte metadata does not cover the scored targets")
                meta = meta["total_utf8_bytes"]
            if meta is None or meta <= 0:
                raise ValueError(f"{domain}: exact positive validation byte count required")
            metrics.update(total_utf8_bytes=int(meta), bpb=metrics["total_nats"] / (math.log(2) * meta))
            per_domain[domain] = metrics
        nats = sum(m["total_nats"] for m in per_domain.values())
        nbytes = sum(m["total_utf8_bytes"] for m in per_domain.values())
        ntokens = sum(m["total_tokens"] for m in per_domain.values())
        token_nll = nats / ntokens
        kl = None if ref_model is None else sum(m["kl"] * m["total_tokens"] for m in per_domain.values()) / ntokens
        history.append(dict(step=step, per_domain=per_domain, overall_bpb=nats / (math.log(2) * nbytes),
                            overall_token_nll=token_nll, overall_ppl=math.exp(token_nll) if token_nll < 709 else None,
                            overall_kl=kl, train_tokens=train_tokens))
        _sync(device)
        start = time.perf_counter()
    return _result(dict(history=history, train_tokens=train_tokens, train_token_nll=train_nats / train_tokens,
                        throughput_tok_s=train_tokens / train_seconds,
                        peak_gpu_vram_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
                        refresh_count=getattr(optimizer, "n_refreshes", 0) - refreshes_at_start,
                        probe_wall_time_s=update.probe_seconds), result_path)
