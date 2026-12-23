"""Option B3: multi-domain instruction tuning with paired retention trajectories.

Run --mode calibrate first, then --mode eval with the same --arch and --out-dir.
The default lock is <out-dir>/<arch>/lr_config_sft_<arch>.json. All datasets
and pretrained checkpoints are read offline. Select a GPU explicitly via --device.
"""

import argparse
import copy
import gc
import hashlib
import json
import math
import time
import unicodedata
from dataclasses import dataclass
from functools import cache
from itertools import islice
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from viveka.metrics import _eval_forward, eval_lm_bpb_and_kl, optimizer_memory_bytes, summarize_seeds
from viveka.suites import TaskExample, _rng, _split_bucket, load_general_anchors, tokenize_sft_examples
from viveka.sweeps import build_optimizer, make_cosine_scheduler
from viveka.trainer import (
    _Updates, _answer_row, _collate_rows, _eval_metrics, _result, _shuffled_batches, _sync,
    evaluate_mc_anchor_task,
)
from viveka.viveka import _ieee, _logits

if __name__ == "__main__" and not __package__:
    from run_posttrain_sweep import ARCH_REPOS
    from run_practical_baselines import apply_lora, merge_lora
else:
    from scripts.run_posttrain_sweep import ARCH_REPOS
    from scripts.run_practical_baselines import apply_lora, merge_lora


DOMAINS = ("code", "medical", "math")
MC_TASKS = ("arc_easy", "piqa", "sciq", "hellaswag", "winogrande")
METHODS = ("adamw", "soap", "anchor", "lora_r16", "viveka_mu3", "viveka_mu10")
LR_GRID = (1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3)
SPLIT_SEED = 42
HUB = Path.home() / ".cache/huggingface/hub"
SOURCES = {
    "code": ("iamtarun/python_code_instructions_18k_alpaca", "7cae181e29701a8663a07a3ea43c8e105b663ba1",
             "data/train-00000-of-00001-8b6e212f3e1ece96.parquet"),
    "medical": ("medalpaca/medical_meadow_wikidoc", "976bce16fd66f55e6828422b71249a7405a11aa4",
                "medical_meadow_wikidoc.json"),
    "math": ("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866",
             "main/{split}-00000-of-00001.parquet"),
    "hellaswag": ("Rowan/hellaswag", "218ec52e09a7e7462a5400043bb9a69a41d06b76",
                  "data/validation-00000-of-00001.parquet"),
    "winogrande": ("allenai/winogrande", "01e74176c63542e6b0bcb004dcdea22d94fb67b5",
                   "winogrande_xl/validation-00000-of-00001.parquet"),
}


def _rows(name, split):
    repo, revision, filename = SOURCES[name]
    path = HUB / ("datasets--" + repo.replace("/", "--")) / "snapshots" / revision / filename.format(split=split)
    if path.suffix == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    return pq.ParquetFile(path).read().to_pylist()


def prompt_hash(prompt):
    normalized = " ".join(unicodedata.normalize("NFKC", prompt).casefold().split())
    return hashlib.sha256(normalized.encode()).hexdigest()


def _format_sft(domain, row):
    if domain == "code":
        instruction, context = row["instruction"].strip(), (row["input"] or "").strip()
        extra = f"Input: {context}\n" if context else ""
        return f"Instruction: {instruction}\n{extra}Response:\n", row["output"]
    if domain == "medical":
        return f"Question: {row['input'].strip()}\nAnswer:\n", row["output"]
    return f"Problem: {row['question'].strip()}\nSolution:\n", row["answer"]


def load_sft_splits(n_train=1500, n_calibration=96, n_test=96, *, seed=SPLIT_SEED):
    """Partition by content before sampling; changing caps cannot move a prompt.

    GSM8K's official test is never opened in calibration (n_test=0). Give
    all upstream train prompts priority over duplicates in its test file.
    """
    sizes = dict(train=n_train, calibration=n_calibration, test=n_test)
    if min(sizes.values()) < 0:
        raise ValueError("negative SFT split size")
    result = {role: {} for role in sizes}
    seen = set()
    for domain in DOMAINS:
        pools = {role: [] for role in sizes}
        sources = ("train", "test") if domain == "math" and n_test else ("train",)
        for source in sources:
            for index, row in enumerate(_rows(domain, source)):
                prompt, answer = _format_sft(domain, row)
                key = prompt_hash(prompt)
                if key in seen or not answer or not answer.strip():
                    continue
                seen.add(key)
                bucket = _split_bucket(key)
                if domain == "math":
                    role = "test" if source == "test" else ("train" if bucket < 8 else "calibration")
                else:
                    role = "train" if bucket < 6 else ("calibration" if bucket < 8 else "test")
                if sizes[role]:
                    meta = dict(domain=domain, split=role, source_split=source, row_index=index, prompt_hash=key)
                    pools[role].append(TaskExample(prompt, answer, meta))
        for role, size in sizes.items():
            if len(pools[role]) < size:
                raise ValueError(f"{domain}/{role}: requested {size}, only {len(pools[role])} unique prompts")
            result[role][domain] = _rng(seed, domain, role).sample(pools[role], size)
    return result


def load_anchors(role, n=64, *, seed=0):
    """The shared suite spells the held-out test partition 'eval'."""
    if role not in ("calibration", "test") or n < 1:
        raise ValueError("expected calibration/test and a positive anchor count")
    anchors = load_general_anchors(n=n, seed=seed, split_role="eval" if role == "test" else role)
    for name in ("hellaswag", "winogrande"):
        repo, revision, _ = SOURCES[name]
        rows = _rows(name, "validation")
        first = {}
        for i, row in enumerate(rows):
            text = row["ctx"] if name == "hellaswag" else row["sentence"]
            first.setdefault(prompt_hash(text), i)
        eligible = [i for i in first.values() if (_split_bucket(str(i)) < 2) == (role == "calibration")]
        examples = []
        for i in _rng(seed, repo).sample(eligible, n):
            row = rows[i]
            meta = dict(dataset=repo, revision=revision, split="validation", row_index=i)
            if name == "hellaswag":
                prompt = row["ctx"].strip()
                choices = [" " + ending.strip() for ending in row["endings"]]
                index = int(row["label"])
                meta.update(choices=choices, answer_index=index)
                examples.append(TaskExample(prompt, choices[index], meta))
            else:
                options = [row["option1"], row["option2"]]
                index = int(row["answer"]) - 1
                meta.update(choices=options, answer_index=index)
                examples.append(TaskExample(row["sentence"], options[index], meta))
        anchors[name] = examples
    if any(len(items) != n for items in anchors.values()):
        raise ValueError(f"not enough {role} anchors for {n} items per benchmark")
    return anchors


def _continuation(model, tokenizer, prompt, text, device):
    """Sum only the shifted continuation log probabilities, excluding EOS."""
    prefix = tokenizer.encode(prompt, add_special_tokens=False)
    suffix = tokenizer.encode(text, add_special_tokens=False)
    if not prefix or not suffix:
        raise ValueError("empty MC prefix or continuation")
    ids = torch.tensor([prefix + suffix], device=device)
    logits = _logits(model(ids[:, :-1], use_cache=False))[0, -len(suffix):].float()
    lp = logits.log_softmax(-1).gather(1, ids[0, -len(suffix):, None])
    return lp.sum(dtype=torch.float64).item(), len(suffix)


@torch.inference_mode()
def evaluate_hellaswag(model, tokenizer, examples, device):
    """Token-normalized accuracy (as for ARC) plus UTF-8 byte-normalized accuracy."""
    model.eval()
    correct, by_byte = [], []
    with _ieee(torch.device(device)):
        for ex in examples:
            tokens, byte = [], []
            for ending in ex.meta["choices"]:
                ll, length = _continuation(model, tokenizer, ex.prompt, ending, device)
                tokens.append(ll / length)
                byte.append(ll / len(ending.encode("utf-8")))
            correct.append(int(np.argmax(tokens) == ex.meta["answer_index"]))
            by_byte.append(int(np.argmax(byte) == ex.meta["answer_index"]))
    return dict(acc=float(np.mean(correct)), per_item=correct, n=len(correct),
                acc_byte=float(np.mean(by_byte)), per_item_byte=by_byte)


@torch.inference_mode()
def evaluate_winogrande(model, tokenizer, examples, device):
    """Compare the same suffix under two contexts; never score the option itself."""
    model.eval()
    correct = []
    with _ieee(torch.device(device)):
        for ex in examples:
            prefix, suffix = ex.prompt.split("_")
            scores = [_continuation(model, tokenizer, prefix + option, suffix, device)[0]
                      for option in ex.meta["choices"]]
            correct.append(int(np.argmax(scores) == ex.meta["answer_index"]))
    return dict(acc=float(np.mean(correct)), per_item=correct, n=len(correct))


def mc_changes(base, current):
    """Paired counts, not differences between aggregate accuracies."""
    lost = gained = 0
    for before, after in zip(base, current, strict=True):
        lost += int(before == 1 and after == 0)
        gained += int(before == 0 and after == 1)
    return dict(mc_lost=lost, mc_gained=gained)


@dataclass
class Data:
    train: list
    pad: int
    domains: dict
    lambada: list
    mc: dict


def prepare_data(tokenizer, role, *, n_train=1500, n_calibration=96, n_test=96, n_anchors=64, max_seq_len=512):
    splits = load_sft_splits(n_train, n_calibration if role == "calibration" else 0,
                             n_test if role == "test" else 0)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    train = [_answer_row(ex, tokenizer, max_seq_len, True) for d in DOMAINS for ex in splits["train"][d]]
    # The exact LM evaluator forwards one row at a time. Avoid padding the
    # short passages to the longest one, particularly in the CPU log-prob cache.
    domains = {d: [_collate_rows([_answer_row(ex, tokenizer, max_seq_len, False)], pad)
                   for ex in splits[role][d]] for d in DOMAINS}
    anchors = load_anchors(role, n_anchors)
    lambada = [tokenize_sft_examples([ex], tokenizer, max_length=256)._asdict()
               for ex in anchors.pop("lambada_openai")]
    return Data(train, pad, domains, lambada, anchors)


@torch.no_grad()
def reference_logprobs(model, batches, device):
    """Cache the untouched step-zero model's full FP32 distributions in host RAM."""
    model.eval()
    result = []
    with _ieee(device):
        forward = _eval_forward(model)
        for batch in batches:
            ids = batch["input_ids"][:, :-1].to(device)
            mask = batch["attention_mask"][:, :-1].to(device)
            chunks = [logits.log_softmax(-1).cpu() for logits in forward(ids, mask, 128)]
            result.append(torch.cat(chunks) if len(chunks) > 1 else chunks[0])
    return result


def evaluate(model, tokenizer, data, device, reference, baseline):
    model.eval()
    domains = {d: eval_lm_bpb_and_kl(model, batches, tokenizer=tokenizer, device=device)
               for d, batches in data.domains.items()}
    nats = sum(m["total_nats"] for m in domains.values())
    nbytes = sum(m["total_utf8_bytes"] for m in domains.values())
    lam = _eval_metrics(model, data.lambada, device, tokenizer=tokenizer,
                        ref_model=model if baseline is None else None,
                        ref_logprobs=None if baseline is None else reference)
    mc = {}
    scorers = {"hellaswag": evaluate_hellaswag, "winogrande": evaluate_winogrande}
    with _ieee(device):
        for name in MC_TASKS:
            score = scorers.get(name, evaluate_mc_anchor_task)(model, tokenizer, data.mc[name], device)
            before = score if baseline is None else baseline[name]
            score.update(mc_changes(before["per_item"], score["per_item"]))
            mc[name] = score
    for lm in [*domains.values(), lam]:
        if not all(math.isfinite(lm[k]) for k in ("bpb", "token_nll", "ppl")):
            raise FloatingPointError("nonfinite LM evaluation")
    if not math.isfinite(lam["kl"]):
        raise FloatingPointError("nonfinite reference KL")
    return dict(per_domain=domains, sft_bpb=nats / (math.log(2) * nbytes),
                lambada_bpb=lam["bpb"], lambada_token_nll=lam["token_nll"], lambada_ppl=lam["ppl"],
                lambada_kl=lam["kl"], anchor_mc=mc, anchor_mc_avg=sum(x["acc"] for x in mc.values()) / len(mc),
                mc_lost=sum(x["mc_lost"] for x in mc.values()), mc_gained=sum(x["mc_gained"] for x in mc.values()))


def optimizer_kwargs(method, arch, device):
    park = arch == "qwen3-0.6b"
    if method == "soap":
        return dict(park_basis_on_cpu=park)
    probe = dict(probe_amp="bf16" if device.type == "cuda" else "fp32", probe_rows=16,
                 probe_len=128, probe_batch_size=4, probe_ctx_len=16)
    if method == "anchor":
        return dict(beta=1e5, park_basis_on_cpu=True, **probe)
    if method.startswith("viveka_mu"):
        return dict(mu=float(method.removeprefix("viveka_mu")), v_floor=.1, scale_mode="median",
                    transport_v=True, refresh_geo_tol=.05, tau_mem=.05, park_basis_on_cpu=park, **probe)
    return {}


def _batches(data, bs, seed):
    rng = np.random.default_rng(seed)
    if len(data.train) % bs == 0:
        yield from _shuffled_batches(data.train, bs, data.pad, rng)
        return
    # A custom split size may end mid-microbatch. Carry across epoch boundaries.
    def stream():
        while True:
            for i in rng.permutation(len(data.train)):
                yield data.train[i]

    rows = stream()
    while True:
        yield _collate_rows(list(islice(rows, bs)), data.pad)


def checkpoints(steps, every):
    return [*range(0, steps, every), steps]


def run_trial(base_cpu, tokenizer, data, *, arch, method, lr, seed, device, steps, eval_every,
              batch_size, grad_accum):
    """One uninterrupted shuffle, optimizer and cosine schedule across validations."""
    device = torch.device(device)
    if device.type == "cpu":
        torch.random.default_generator.manual_seed(seed)
    else:
        torch.manual_seed(seed)
    model = copy.deepcopy(base_cpu).to(device).eval()
    lora = method == "lora_r16"
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    reference = reference_logprobs(model, data.lambada, device)
    kw = optimizer_kwargs(method, arch, device)
    if lora:
        apply_lora(model, 16)
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                lr=lr, betas=(.9, .95), weight_decay=0.)
    else:
        model.requires_grad_(True)
        name = "viveka" if method.startswith("viveka_mu") else method
        opt = build_optimizer(name, model, lr=lr, weight_decay=0., mup=False, **kw)
    update = _Updates(model, opt, device, bf16=device.type == "cuda")
    schedule = make_cosine_scheduler(opt, steps, int(.05 * steps))
    # Throughput follows train_sft_stage (scored targets). Separately count
    # non-padding sequence tokens including the prompt and terminal EOS.
    input_tokens = 0

    def counted_batches():
        nonlocal input_tokens
        for batch in _batches(data, batch_size, seed):
            input_tokens += int(batch["attention_mask"].sum())
            yield batch

    batches = counted_batches()
    history = []
    train_s, tokens, previous = 0., 0, 0
    for step in checkpoints(steps, eval_every):
        if step:
            if lora:
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            else:
                model.gradient_checkpointing_enable()
            _sync(device)
            start = time.perf_counter()
            for _ in range(previous, step):
                _, n, _ = update.step(batches, grad_accum, 1.)
                tokens += n
                schedule.step()
            _sync(device)
            train_s += time.perf_counter() - start
            opt.zero_grad(set_to_none=True)
            model.gradient_checkpointing_disable()
        previous = step
        # Merge a disposable copy so training continues with exactly the same
        # frozen projections, adapter parameters and Adam moments.
        scoring = copy.deepcopy(model) if lora else model
        if lora:
            merge_lora(scoring)
        scores = evaluate(scoring, tokenizer, data, device, reference, history[0]["anchor_mc"] if history else None)
        del scoring
        peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
        costs = dict(optimizer_memory_bytes=optimizer_memory_bytes(opt), peak_gpu_vram_gb=peak / 1e9,
                     train_examples=step * batch_size * grad_accum, train_input_tokens=input_tokens,
                     train_tokens=tokens, train_wall_s=train_s, throughput_tok_s=tokens / train_s if train_s else 0.,
                     n_refreshes=getattr(opt, "n_refreshes", 0), geo_drift=getattr(opt, "geo_drift", 0.),
                     probe_wall_s=update.probe_seconds)
        history.append(dict(step=step, **scores, **costs))
        print(f"{arch} {method} lr={lr:g} seed={seed} step={step} SFT={scores['sft_bpb']:.5f} "
              f"KL={scores['lambada_kl']:.6g} MC={scores['anchor_mc_avg']:.4f}", flush=True)
    return dict(trajectory=history, optimizer_kwargs=kw, **costs,
                trainable_params=sum(p.numel() for p in model.parameters() if p.requires_grad),
                mc_row_indices={k: [ex.meta["row_index"] for ex in items] for k, items in data.mc.items()})


def summarize_runs(runs):
    history = []
    for rows in zip(*(r["trajectory"] for r in runs), strict=True):
        if len({r["step"] for r in rows}) != 1:
            raise ValueError("misaligned seed trajectories")
        stats = {k: summarize_seeds([r[k] for r in rows]) for k, v in rows[0].items()
                 if k != "step" and isinstance(v, (float, int))}
        stats["per_domain"] = {
            d: {k: summarize_seeds([r["per_domain"][d][k] for r in rows]) for k in ("bpb", "token_nll", "ppl")}
            for d in DOMAINS
        }
        stats["anchor_mc"] = {k: summarize_seeds([r["anchor_mc"][k]["acc"] for r in rows]) for k in MC_TASKS}
        stats["hellaswag_acc_byte"] = summarize_seeds([r["anchor_mc"]["hellaswag"]["acc_byte"] for r in rows])
        stats["optimizer_memory_bytes"] = {k: summarize_seeds([r["optimizer_memory_bytes"][k] for r in rows])
                                           for k in ("total_state_bytes", "gpu_state_bytes", "cpu_state_bytes")}
        history.append(dict(step=rows[0]["step"], **stats))
    return dict(trainable_params=runs[0]["trainable_params"], trajectory=history)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", required=True, choices=["calibrate", "eval"])
    p.add_argument("--arch", required=True, choices=ARCH_REPOS)
    p.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--cal-steps", type=int, default=150)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--grad-accum", type=int)
    p.add_argument("--max-seq-len", type=int, default=512)
    p.add_argument("--n-train", type=int, default=1500, help="per domain")
    p.add_argument("--n-calibration", type=int, default=96, help="per domain")
    p.add_argument("--n-test", type=int, default=96, help="per domain")
    p.add_argument("--n-anchors", type=int, default=64, help="per benchmark, including LAMBADA")
    p.add_argument("--lr-config", type=Path)
    p.add_argument("--out-dir", type=Path, default=Path("results/option_b3_substantial_sft"))
    p.add_argument("--device", default="cpu")
    args = p.parse_args(argv)
    if args.batch_size is None:
        args.batch_size = 2 if args.arch == "qwen3-0.6b" else 4
    if min(args.steps, args.cal_steps, args.eval_every, args.batch_size, args.n_train,
           args.n_calibration, args.n_test, args.n_anchors) < 1 or args.max_seq_len < 3:
        p.error("positive counts and max-seq-len >= 3 required")
    if args.grad_accum is None:
        if 16 % args.batch_size:
            p.error("specify --grad-accum for microbatch sizes that do not divide 16")
        args.grad_accum = 16 // args.batch_size
    if args.grad_accum < 1 or min(args.seeds) < 0 or len(args.seeds) != len(set(args.seeds)):
        p.error("positive accumulation and unique nonnegative seeds required")
    if len(args.methods) != len(set(args.methods)):
        p.error("duplicate methods")
    return args


def _cached(path, config):
    try:
        row = json.loads(path.read_text())
        if any(row[k] != v for k, v in config.items()):
            return None
        if [s["step"] for s in row["trajectory"]] != checkpoints(config["steps"], config["eval_every"]):
            return None
        for s in row["trajectory"]:
            if not all(math.isfinite(s[k]) for k in ("sft_bpb", "lambada_kl", "anchor_mc_avg")):
                return None
            if any(len(s["anchor_mc"][k]["per_item"]) != config["n_anchors"] for k in MC_TASKS):
                return None
        return row
    except (FileNotFoundError, ValueError, KeyError, TypeError):
        return None


def main(argv=None):
    args = parse_args(argv)
    arch, device = args.arch, torch.device(args.device)
    calibration = args.mode == "calibrate"
    role = "calibration" if calibration else "test"
    out = args.out_dir / arch
    lock_path = args.lr_config or out / f"lr_config_sft_{arch}.json"
    data_args = dict(n_train=args.n_train, n_calibration=args.n_calibration, n_test=args.n_test,
                     max_seq_len=args.max_seq_len, n_anchors=args.n_anchors)
    common = dict(arch=arch, repo=ARCH_REPOS[arch], split_seed=SPLIT_SEED, device_type=device.type,
                  batch_size=args.batch_size, grad_accum=args.grad_accum, **data_args)
    if not calibration:
        lock = json.loads(lock_path.read_text())
        if lock.get("config", common) != common:
            raise ValueError("LR lock does not match architecture or training/data configuration")
        if not all(0 < lock[m] < math.inf for m in args.methods):
            raise ValueError("invalid locked LR")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    @cache
    def resources():
        tokenizer = AutoTokenizer.from_pretrained(ARCH_REPOS[arch], local_files_only=True)
        data = prepare_data(tokenizer, role, **data_args)
        base = AutoModelForCausalLM.from_pretrained(ARCH_REPOS[arch], dtype=torch.float32, local_files_only=True)
        return base.eval().requires_grad_(False), tokenizer, data

    def trial(method, lr, seed):
        steps = args.cal_steps if calibration else args.steps
        config = dict(**common, method=method, lr=lr, seed=seed, steps=steps, eval_every=args.eval_every,
                      split=role, anchor_split_role=role)
        path = (out / "calibration" / f"{arch}_{method}_lr{lr:g}_s{seed}.json" if calibration
                else out / f"{arch}_{method}_s{seed}.json")
        cached = _cached(path, config)
        if cached is not None:
            print(f"[SKIP cached] {path.stem}")
            return cached
        try:
            result = run_trial(*resources(), arch=arch, method=method, lr=lr, seed=seed, device=device,
                               steps=steps, eval_every=args.eval_every, batch_size=args.batch_size,
                               grad_accum=args.grad_accum)
            return _result(dict(**config, **result), path)
        finally:
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    if calibration:
        lock = dict(config=common, cal_steps=args.cal_steps, grid=LR_GRID, selection="final calibration SFT bpb, KL, LR")
        for method in args.methods:
            candidates = []
            for lr in LR_GRID:
                try:
                    final = trial(method, lr, 0)["trajectory"][-1]
                except (RuntimeError, FloatingPointError) as exc:
                    if not isinstance(exc, FloatingPointError) and "non-finite" not in str(exc):
                        raise
                    print(f"[DIVERGED] {method} lr={lr:g}: {exc}", flush=True)
                    continue
                candidates.append((final["sft_bpb"], final["lambada_kl"], lr))
            if not candidates:
                raise ValueError(f"no finite calibration trials for {method}")
            lock[method] = min(candidates)[2]
        return _result(lock, lock_path)

    summary = dict(**common, seeds=args.seeds, methods={})
    for method in args.methods:
        runs = [trial(method, lock[method], seed) for seed in args.seeds]
        summary["methods"][method] = dict(lr=lock[method], **summarize_runs(runs))
    return _result(summary, out / f"summary_{arch}.json")


if __name__ == "__main__":
    main()
