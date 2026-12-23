"""Optional, offline paper datasets. Unit tests never download them."""

import json
from pathlib import Path

import pytest

from viveka.suites import _ANCHORS, _TRACE_ROOT


@pytest.fixture
def posttrain_sweep(tmp_path):
    """Minimal validation records for tests that consume a completed sweep."""
    arch = "smollm2-360m"
    root = tmp_path / "sweep"
    folder = root / arch
    folder.mkdir(parents=True)
    rates = dict(adamw=3.16e-5, soap=9.49e-5, viveka=1e-4)
    (folder / f"lr_config_{arch}.json").write_text(json.dumps(rates))
    for method, accuracy in (("soap", .625), ("viveka", .7109375)):
        lr = rates[method]
        row = dict(arch=arch, optimizer=method, lr=lr, seed=0, split="val", cal_acc=accuracy)
        (folder / f"{arch}_{method}_lr{lr:.3g}_s0.json").write_text(json.dumps(row))
    return root


@pytest.fixture(scope="module")
def trace_data():
    if not _TRACE_ROOT.is_dir():
        pytest.skip("set VIVEKA_TRACE_ROOT or provide data/TRACE-Benchmark")


def require_snapshots(root, files):
    for repo, revision, filename in files:
        path = root / ("datasets--" + repo.replace("/", "--")) / "snapshots" / revision / filename
        if not path.is_file():
            pytest.skip(f"offline dataset missing: {repo}@{revision}/{filename}")


@pytest.fixture(scope="module")
def anchor_data():
    require_snapshots(Path.home() / ".cache/huggingface/hub", (entry[:3] for entry in _ANCHORS.values()))


@pytest.fixture(scope="module")
def sft_data():
    from scripts.run_option_b3_substantial_sft import DOMAINS, HUB, SOURCES

    for name in DOMAINS:
        repo, revision, filename = SOURCES[name]
        require_snapshots(HUB, [(repo, revision, filename.format(split=s)) for s in ("train", "test")])


@pytest.fixture(scope="module")
def sft_anchors(anchor_data):
    from scripts.run_option_b3_substantial_sft import HUB, SOURCES

    require_snapshots(HUB, [SOURCES["hellaswag"], SOURCES["winogrande"]])
