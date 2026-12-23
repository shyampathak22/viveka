"""Phase 3 frozen-factor control: self-Fisher basis rotation with the Wiener gate disabled."""

import argparse
import copy
import json
import os
import time
from pathlib import Path

os.environ.setdefault("MALLOC_ARENA_MAX", "2")

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from viveka.metrics import eval_lm_bpb_and_kl, optimizer_memory_bytes, summarize_seeds
from viveka.suites import (
    load_general_anchors, load_suite_compositional, load_suite_heterogeneous, tokenize_sft_examples,
)
from viveka.sweeps import build_optimizer
from viveka.theory_probes import collect_data_kfac_factors
from viveka.trainer import (
    _answer_row, _base_factors, _collate_rows, _eval_metrics, _result, _shuffled_batches,
    evaluate_generation_task,
)
from viveka.viveka import Viveka

if __name__ == "__main__" and not __package__:
    import run_theory_controls as controls
else:
    from scripts import run_theory_controls as controls


VARIANT = "viveka_mu0_fixed"
PROBE = dict(probe_amp="bf16", probe_rows=16, probe_len=128, probe_ctx_len=16, probe_batch_size=4)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archs", nargs="+", choices=controls.ARCH_REPOS, default=list(controls.ARCH_REPOS))
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--lr-config", default="results/phase2b_posttrain_sweeps/{arch}/lr_config_{arch}.json",
                   help="Path to locked posttraining LRs; {arch} is substituted per architecture")
    p.add_argument("--steps", type=int, default=150)
    p.add_argument("--v-floor", type=float, default=0.5)
    p.add_argument("--max-seq-len", type=int, default=384)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out-dir", type=Path, default=Path("results/phase3_frozen_controls"))
    args = p.parse_args(argv)
    if len(args.archs) > 1 and "{arch}" not in args.lr_config:
        p.error("use an architecture-specific --lr-config pattern containing {arch} for multiple architectures")
    return args


def optimizer_kwargs(arch, seed, v_floor=0.5):
    return dict(mu=0., v_floor=v_floor, scale_mode="median", transport_v=True, fisher_mode="fixed",
                gate_control="none", control_seed=seed + 1000, park_basis_on_cpu=arch == "qwen3-0.6b", **PROBE)


def _examples(tokenizer, max_len, bs, pad):
    # Identical seed-0 splits across runs. Only the training shuffle and optimizer draws vary.
    trace = load_suite_heterogeneous(split_size=1000, seed=0, max_train=1000, max_eval=128, max_test=200)
    comp = load_suite_compositional(n_train=1000, n_eval=128, n_test=200, seed=0)
    tasks = {"fomc": next(t for t in trace.tasks if t.name == "FOMC"),
             "comp": next(t for t in comp.tasks if t.name == "comp_arith")}
    train = [_answer_row(ex, tokenizer, max_len, True) for task in tasks.values() for ex in task.train[:600]]
    test_batches = {}
    for name, task in tasks.items():
        rows = [_answer_row(ex, tokenizer, max_len, False) for ex in task.test]
        test_batches[name] = [_collate_rows(rows[i:i + bs], pad) for i in range(0, len(rows), bs)]
    anchors = load_general_anchors(n=64, seed=0, split_role="eval")
    lam = tokenize_sft_examples(anchors["lambada_openai"], tokenizer, max_length=256)
    anchor_batches = [
        dict(input_ids=lam.input_ids[i:i + bs], labels=lam.labels[i:i + bs],
             attention_mask=lam.attention_mask[i:i + bs])
        for i in range(0, len(lam.input_ids), bs)
    ]
    return train, tasks, test_batches, anchors, anchor_batches


def _mc_scores(model, tokenizer, anchors, device):
    return {k: controls.evaluate_mc_anchor(model, tokenizer, anchors[k], device)["acc"]
            for k in ("arc_easy", "piqa", "sciq")}


def _reference(base_cpu, tokenizer, anchors, anchor_batches, device):
    # As in run_theory_controls: a common self-probe for tail bins and a separate
    # real-text F_D0 for pricing the actual final update, never fed to the optimizer.
    base = copy.deepcopy(base_cpu).to(device)
    base_mc = _mc_scores(base, tokenizer, anchors, device)
    base_bpb = eval_lm_bpb_and_kl(base, anchor_batches, tokenizer=tokenizer, device=device)["bpb"]
    probe = Viveka(base, lr=1e-4, mu=0., scale_mode="median", park_basis_on_cpu=True, **PROBE)
    probe.refresh_curvature(generator=torch.Generator(device=device).manual_seed(0))
    f0, scale = _base_factors(probe), probe.lambda_scale
    del probe
    controls._trim_ram()
    independent = collect_data_kfac_factors(base, anchor_batches[:4], device=device, probe_amp="bf16", seed=0)
    return base_mc, base_bpb, dict(f0_factors=f0, f0_scale=scale, indep_f0_factors=independent)


def run_arch(args, arch):
    paths = {seed: args.out_dir / arch / f"{arch}_{VARIANT}_s{seed}.json" for seed in args.seeds}
    pending = []
    for seed, path in paths.items():
        if path.is_file():
            print(f"[SKIP cached] {path.stem}")
        else:
            pending.append(seed)
    if not pending:
        return

    lr = float(json.loads(Path(args.lr_config.format(arch=arch)).read_text())["viveka"])
    repo, device = controls.ARCH_REPOS[arch], torch.device(args.device)
    bs = 2 if arch == "qwen3-0.6b" else 4
    tokenizer = AutoTokenizer.from_pretrained(repo)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    train, tasks, test_batches, anchors, anchor_batches = _examples(tokenizer, args.max_seq_len, bs, pad)
    base_cpu = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.float32).eval()
    base_mc, base_bpb, pricing = _reference(base_cpu, tokenizer, anchors, anchor_batches, device)
    for seed in pending:
        controls._trim_ram()
        model = copy.deepcopy(base_cpu).to(device)
        model.gradient_checkpointing_enable()
        opt = build_optimizer("viveka", model, lr=lr, weight_decay=0., mup=False,
                              **optimizer_kwargs(arch, seed, v_floor=args.v_floor))
        rng = np.random.default_rng(seed)
        start = time.perf_counter()
        stage = controls._train_with_tail_probe(
            model, opt, _shuffled_batches(train, bs, pad, rng), steps=args.steps, grad_accum=max(1, 16 // bs),
            warmup_frac=.05, bf16=True, device=device, probe_steps=[15, 75, args.steps],
            seed=seed, track_weight_l2=False, **pricing,
        )
        memory = optimizer_memory_bytes(opt)
        del opt
        model.zero_grad(set_to_none=True)
        controls._trim_ram()
        w_l2 = float(np.sqrt(sum(
            float((p.detach().float().cpu() - b.detach().float()).square().sum(dtype=torch.float64))
            for p, b in zip(model.parameters(), base_cpu.parameters(), strict=True) if p.requires_grad
        )))
        model.gradient_checkpointing_disable()
        scores = {name: evaluate_generation_task(model, tokenizer, task.test, task.score_fn,
                                                 max_new_tokens=16, batch_size=16, device=device)["score"]
                  for name, task in tasks.items()}
        bpbs = {name: eval_lm_bpb_and_kl(model, batches, tokenizer=tokenizer, device=device)["bpb"]
                for name, batches in test_batches.items()}
        mc = _mc_scores(model, tokenizer, anchors, device)
        base_cpu.to(device)
        try:
            anc = _eval_metrics(model, anchor_batches, device, ref_model=base_cpu, tokenizer=tokenizer)
        finally:
            base_cpu.to("cpu")
            if device.type == "cuda":
                torch.cuda.empty_cache()
        rec = dict(
            arch=arch, variant=VARIANT, base_opt="viveka", gate_control="none", fisher_mode="fixed", mu=0.,
            lr=lr, seed=seed, steps=args.steps, wall_s=round(time.perf_counter() - start, 1),
            fomc_acc=scores["fomc"], fomc_bpb=bpbs["fomc"], comp_acc=scores["comp"], comp_bpb=bpbs["comp"],
            task_acc=.5 * sum(scores.values()), task_bpb=.5 * sum(bpbs.values()),
            anchor_mc=mc, anchor_mc_avg=float(np.mean(list(mc.values()))),
            lambada_bpb=anc["bpb"], lambada_nll=anc["token_nll"], lambada_ppl=anc["ppl"], lambada_kl=anc["kl"],
            train_wall_s=stage["train_wall_time_s"], throughput_tok_s=stage["throughput_tok_s"],
            peak_gpu_vram_gb=stage["peak_gpu_vram_bytes"] / 1e9, refresh_count=stage["refresh_count"],
            weight_l2_delta=w_l2, probe_wall_s=stage["probe_wall_time_s"], optimizer_memory_bytes=memory,
            theory_probes=[controls._compact_probe(pr) for pr in stage["theory_probes"]],
            tail_kl_bins=stage["tail_kl_bins"], independent_f0_probe=stage["independent_f0_probe"],
            step_orthogonal_decomp=stage["step_orthogonal_decomp"],
        )
        _result(rec, paths[seed])
        print(f"[DONE] {paths[seed].stem}: task_acc={rec['task_acc']:.3f} LAMBADA KL={rec['lambada_kl']:.6f}")
        del model, stage

    records = [json.loads(path.read_text()) for path in paths.values()]
    stats = {k: summarize_seeds([r[k] for r in records])
             for k in ("task_acc", "task_bpb", "anchor_mc_avg", "lambada_bpb", "lambada_kl")}
    summary = dict(arch=arch, fisher_mode="fixed", base_mc=base_mc, base_lambada_bpb=base_bpb,
                   variants={VARIANT: dict(lr=lr, n_seeds=len(records), **stats)})
    _result(summary, args.out_dir / arch / f"summary_{arch}_mu0_fixed.json")


def main(argv=None):
    args = parse_args(argv)
    torch.set_float32_matmul_precision("high")
    for arch in args.archs:
        run_arch(args, arch)
        controls._trim_ram()


if __name__ == "__main__":
    main()
