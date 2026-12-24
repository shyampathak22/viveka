# विवेक (Viveka): A Dual-Metric Optimizer for Limiting Predictive Drift

[![Paper PDF](https://img.shields.io/badge/Paper-viveka.pdf-14e0b8?style=flat-square)](https://github.com/shyampathak22/viveka/releases/latest/download/viveka.pdf)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25584811.svg)](https://doi.org/10.5281/zenodo.25584811)
[![Protocol](https://img.shields.io/badge/Protocol-PROTOCOL.md-64748b?style=flat-square)](PROTOCOL.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-38bdf8?style=flat-square)](LICENSE)

**Viveka** (विवेक, Sanskrit for *discernment*) is a PyTorch optimizer for adapting a language model while limiting changes to its existing predictions. It updates **100% of trainable weights without a replay buffer** by separating task-gradient normalization from predictive damping in a model-sampled, all-parameter Fisher eigenbasis, with doubly-stochastic second-moment transport across basis refreshes.

> **Paper:** [**विवेक (Viveka): A Dual-Metric Optimizer for Limiting Predictive Drift**](https://github.com/shyampathak22/viveka/releases/latest/download/viveka.pdf) — Shyam Pathak (2026) · DOI: [10.5281/zenodo.25584811](https://doi.org/10.5281/zenodo.25584811)

<p align="center">
  <img src="assets/continual_sft_survival.png" alt="Viveka 24-task continual SFT survival curve" width="100%" />
</p>

## Headline Results

- **Direction, not step size (§4):** Holding per-tensor damping multisets fixed and shuffling coordinate assignment raises held-out KL in **15/15** paired trials across `SmolLM2-360M`, `Pythia-410M`, and `Qwen3-0.6B`, even as the aligned gate moves weights *farther* than the controls.
- **24-task continual SFT without replay (§5.3):** Matches AdamW's immediate performance (`50.60` vs. `50.71`) and within-task gain (`42.46` vs. `42.73`) while cutting subsequent forgetting by **81.4%** and continuously retaining **97.1%** of commonly acquired items — beating AdamW (`+8.39 OP`), tuned Subspace Tuning (`SST-R10`, `+10.70 OP`), probe-matched Online Fisher Anchor (`+7.12 OP`), and steelman Co-Natural Adam (`+2.19 OP`, `+1.82 After`).
- **600-step instruction tuning (§5.1):** Lower final loss than both AdamW and SOAP across all three architectures with **1.9–18.1×** lower KL than AdamW and higher retention of originally correct answers.
- **Continual verifiable RL (§6):** Wins **40/40** paired runs against AdamW and SOAP across BF16/FP8 × Sync/Async-4 in `prime-rl`, keeps **20/20** Task-2 retention trajectories flat with positive mean BWT in all four regimes (`0/3,840` general MC items lost), and beats calibrated KL-regularized GRPO by **`+14.72 OP`** at `7.67×` lower KL.
- **Continual pretraining & PubMed shift (§7):** At 1B tokens, leads on all five domains; on 50M-token PubMed adaptation, cuts old-domain KL **1.51–2.30×** below an independently rate-tuned ungated frontier at moderate rates.

<p align="center">
  <img src="assets/continual_sft_scorecard.png" alt="24-task continual SFT scorecard" width="100%" />
</p>

<details>
<summary><b>More figures: Continual RL (4 regimes &amp; 20/20 trajectories) and 15/15 Causal Control</b></summary>
<br />
<p align="center">
  <img src="assets/continual_rl_regimes.png" alt="Continual verifiable RL across 4 precision and staleness regimes" width="100%" />
</p>
<p align="center">
  <img src="assets/continual_rl_trajectories.png" alt="Continual RL Task-2 retention trajectories" width="100%" />
</p>
<p align="center">
  <img src="assets/causal_direction_15of15.png" alt="15/15 gate-shuffle causal control across 3 architectures" width="100%" />
</p>
</details>

## Quick Install (`uv`)

With Python 3.11+ and [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/shyampathak22/viveka.git
cd viveka
uv sync
```

For an editable install in an existing virtual environment, run `uv pip install -e .` from the repository root.

## Drop-in Usage

Pass the causal LM itself to the optimizer. The paper's default prescription uses median Fisher scaling, variance floor `v_floor=0.1`, and variance transport (`transport_v=True`):

```python
from viveka import Viveka

opt = Viveka(model, lr=1e-4, mu=10.0, v_floor=0.1, scale_mode="median")
opt.zero_grad(set_to_none=True)
model(**batch).loss.backward()  # Include labels in the training batch
opt.step()
```

On single-stage fine-tuning, `opt.step()` lazily initializes the Fisher estimate from model-sampled contexts (self-probing). In continual learning at a task boundary, consolidate the finishing task's contexts before starting the next task:

```python
opt.refresh_from_batches(finishing_task_batches, beta=0.7)
```

## Quick Optimizer Comparison

```bash
# Two layers, synthetic tokens, no model downloads
uv run python examples/compare_optimizers.py --tiny --device cpu --steps 5

# HuggingFaceTB/SmolLM2-135M by default; override with --model
uv run python examples/compare_optimizers.py --optimizers adamw soap muon sst conatural_adam viveka --steps 50
```

Each method starts from the same weights and trains on the same short sequence. The table reports final next-token loss and full-vocabulary forward KL (base to adapted) on separate contexts, both in nats per token. Peak VRAM counts allocated CUDA memory. Persistent state counts optimizer tensors on CPU and GPU. This is a smoke test with a shared learning rate; the paper uses calibrated rates.

## Included Optimizers

- **Viveka** (`viveka`): Adam normalization in a Fisher basis with sensitivity-dependent damping.
- **AdamW** (`adamw`): decoupled weight decay and an optional `v_floor` for the second moment.
- **Muon** (`muon`): orthogonalized momentum for hidden matrices and AdamW for other parameters.
- **SOAP** (`soap`): Adam updates in a basis estimated from task gradients.
- **OnlineFisherAnchor** (`anchor`): a Fisher-weighted penalty for moving away from reference weights.
- **SubspaceTuning** (SST, `sst`): projects updates away from leading singular directions.
- **CoNaturalGradient** (`conatural`) and **Co-Natural Adam** (`conatural_adam`): filter momentum or Adam updates through the Fisher estimate.

## Reproducing Paper Experiments

Run scripts from the repository root with `uv run python scripts/<name>.py --help`. See [PROTOCOL.md](PROTOCOL.md) for the evaluation rules. Run `uv run pytest` for the test suite. Integration tests skip when their offline inputs or optional dependencies are absent.

| Paper | Experiment | Entry points under `scripts/` |
| --- | --- | --- |
| §4 | Update direction, controls and baselines | `run_posttrain_sweep.py`, `run_theory_controls.py`, `run_mu0_ablation.py`, `run_practical_baselines.py`, `run_posttrain_mech_interp.py` |
| §5 | Instruction tuning and sequential tasks | `run_option_b3_substantial_sft.py`, `run_continual_suite.py`, `run_cl_baselines_cal.py`, `run_cl_baselines_150step.py` |
| §6 | Continual verifiable RL | `calibrate_rl_lrs.py`, `run_continual_rl.py`, `run_option_a_suite.py`. Use [configs/continual_rl/](configs/continual_rl/README.md) and [docs/prime_rl_clean_optim.patch](docs/prime_rl_clean_optim.patch) with upstream PrimeRL `66f1b575`. |
| §7 | Continual pretraining and PubMed shift | `prepare_mix.py`, `run_pretrain_audit.py`, `run_option_b1_continual_pretrain.py`, `run_pubmed_shift_ablation.py`, `run_variance_floor_attribution.py`, `run_phase2_pareto.py` |
| Appendix B | Pretraining from scratch and width transfer | `run_mup_sweep.py`, `run_pretrain_audit.py`, `run_pretrain_ladder.py`, `run_option_b2_flop_scaling.py`, `run_mech_interp.py` |

For §§4 and 5, place the TRACE `LLM-CL-Benchmark_*` directories under `data/TRACE-Benchmark/` or set `VIVEKA_TRACE_ROOT`. Cache the dataset revisions listed in `src/viveka/suites.py` and `scripts/run_option_b3_substantial_sft.py`. After a seven-rate post-training sweep, call `viveka.analysis.select_locked_lrs_from_sweep(summary_path)` and pass the resulting `lr_config_<arch>.json` to `--lr-config`.

For pretraining, prepare the token mix with `prepare_mix.py`. Run `run_pretrain_audit.py --stage proxy` before the scaling and continual pretraining runs. The separate μP ladder takes a JSON map from each optimizer to its best `lr` and `aux_lr_ratio` from `run_mup_sweep.py`.

## Citation

```bibtex
@misc{pathak2026viveka,
  author    = {Pathak, Shyam},
  title     = {{Viveka}: A Dual-Metric Optimizer for Limiting Predictive Drift},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25584811},
  url       = {https://doi.org/10.5281/zenodo.25584811}
}
```
