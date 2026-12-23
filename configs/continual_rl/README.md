# Continual RL with PrimeRL

Run these commands from the Viveka repository root. The driver uses a separate
Python 3.12 environment for PrimeRL. It checks the upstream revision, submodules,
patch and lockfile before training.

## Prepare the runtime

```bash
work=external/prime-rl-work
git clone https://github.com/PrimeIntellect-ai/prime-rl.git "$work"
git -C "$work" checkout --detach 66f1b57568d37c18355e1125e49ca5ab57225133
git -C "$work" submodule update --init deps/prime-envs deps/verifiers deps/renderers deps/pydantic-config
git -C "$work" apply ../../docs/prime_rl_clean_optim.patch
uv sync --directory "$work" --frozen --python 3.12 --no-dev --extra gpu --extra flash-attn \
  --package prime-rl --package reverse-text --package alphabet-sort --package gsm8k --package wordle
uv pip install --python "$work/.venv/bin/python" scipy tomli-w
```

The optional patch test uses a second, unmodified checkout at `external/prime-rl`
at the same revision. It is not needed for training.

## Stage the offline inputs

Use the same Hugging Face cache for staging and training. Fetch the pinned model,
task datasets and four evaluation anchors before starting the offline driver.

```bash
curl -fsSL --create-dirs -o data/continual_rl/reverse-text.parquet \
  https://huggingface.co/datasets/PrimeIntellect/Reverse-Text-RL/resolve/b6dc8a0d8c9f59cbd4b38c490aed11f5a31c8c7f/data/train-00000-of-00001.parquet
uv run python - <<'PY'
from huggingface_hub import snapshot_download
from viveka.rl_tasks import AUTHORS_REV, GSM_REV, MODEL, MODEL_REV
from viveka.suites import _ANCHORS

snapshot_download(MODEL, revision=MODEL_REV)
snapshot_download("kalomaze/alphabetic-arxiv-authors-it1", repo_type="dataset", revision=AUTHORS_REV)
snapshot_download("openai/gsm8k", repo_type="dataset", revision=GSM_REV, allow_patterns="main/*.parquet")
for repo, revision, filename, _ in _ANCHORS.values():
    snapshot_download(repo, repo_type="dataset", revision=revision, allow_patterns=filename)
PY
```

## Validate, calibrate and train

`protocol.toml` defines the short run. `protocol_option_a.toml` defines the
paper protocol for reverse text, alphabetical sorting and GSM8K. A dry run
checks hashes, split disjointness, rendered prompt lengths and PrimeRL schemas.

```bash
uv run python scripts/run_continual_rl.py --dry-run --arm all \
  --protocol configs/continual_rl/protocol_option_a.toml
CUDA_VISIBLE_DEVICES=0,1 uv run python scripts/calibrate_rl_lrs.py --output results/rl_cal
CUDA_VISIBLE_DEVICES=0,1 uv run python scripts/run_option_a_suite.py \
  --lr-config results/rl_cal/lr_config_rl_cal.json
```

GPU 0 serves inference and GPU 1 trains the policy. Each task resumes the
previous checkpoint and optimizer state. The driver evaluates all tasks at
each boundary, then reports the reward matrix, transfer metrics and forward KL
from the starting policy. Use `--keep-prime` to retain intermediate checkpoints.
