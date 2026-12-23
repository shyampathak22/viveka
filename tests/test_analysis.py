"""CPU-only fixtures following the sweep scripts and their trainer result writers."""

import json
import math
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from scipy import stats

from viveka import analysis


ARCH = "smollm2-360m"
METHODS = ("adamw", "muon", "soap", "anchor", "viveka")
VARIANTS = METHODS + ("viveka_shuffled", "viveka_inverted", "viveka_random_basis")
SUITES = ("heterogeneous", "compositional", "hybrid")
DOMAINS = ("web", "code", "math", "bio", "books")
pytestmark = pytest.mark.filterwarnings("error")


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, allow_nan=False))
    return path


def probes(steps):
    return [dict(step=step, R_step=i + 1, R_grad=2, ratio_to_raw=(i + 1) / 2,
                 cov_pi=0.01, weighted_spearman=0.1 * i,
                 basis_leakage_weighted_mean=1 + 0.5 * i, basis_leakage_flattest_median=None)
            for i, step in enumerate(steps)]


@pytest.fixture
def sweep(tmp_path):
    base = dict(arch=ARCH, repo="HuggingFaceTB/SmolLM2-360M", fomc_acc=0.3, fomc_bpb=2,
                comp_acc=0.2, comp_bpb=3, lambada_bpb=1)
    grids = {}
    for i, method in enumerate(METHODS):
        records = []
        lo = (1e-6, 3e-6, 3e-6, 1e-6, 1e-5)[i]
        for j, lr in enumerate(np.geomspace(lo, lo * 1000, 7)):
            acc, bpb = (j + 1) / 10, 1 + 0.1 * i + 0.1 * (6 - j)
            records.append(dict(split="val", arch=ARCH, optimizer=method, lr=lr, seed=0,
                                steps=120, wall_s=100, fomc_acc=acc, comp_acc=acc,
                                fomc_bpb=bpb, comp_bpb=bpb, cal_acc=acc, cal_bpb=bpb,
                                lambada_kl=0.01 * j, lambada_bpb=2, probe_wall_s=2,
                                theory_probes=probes([10, 60, 120])))
        grids[method] = records[::-1]  # ensure tie breaking/plotting does not rely on file order
    return write(tmp_path / "phase2b_posttrain_sweeps" / ARCH / f"summary_{ARCH}_s0.json",
                 dict(base=base, optimizers=grids))


@pytest.fixture
def phase3(tmp_path):
    root = tmp_path / "phase3_theory_controls" / ARCH
    for i, method in enumerate(VARIANTS):
        seeds = (1, 3, 4) if method == "adamw" else (0, 1, 3)
        for seed in seeds:
            acc = 0.5 + seed * 0.01
            kl = 0.01 * (seed + i + 1) ** 2
            mc = {k: acc for k in ("arc_easy", "piqa", "sciq")}
            rec = dict(arch=ARCH, variant=method, base_opt=method.split("_")[0],
                       gate_control=method.removeprefix("viveka_") if method.startswith("viveka_") else "none",
                       lr=1e-4, seed=seed, steps=150, wall_s=10,
                       fomc_acc=acc, comp_acc=acc, task_acc=acc, fomc_bpb=1.2, comp_bpb=1,
                       task_bpb=1.1, anchor_mc=mc, anchor_mc_avg=acc, lambada_bpb=1.5,
                       lambada_kl=kl, theory_probes=probes([15, 75, 150]))
            write(root / f"{ARCH}_{method}_s{seed}.json", rec)
    (root / f"{ARCH}_soap_s9.json").write_text('{"arch":')
    write(root / f"summary_{ARCH}.json", dict(variants={}))
    return root.parent


def circuit(task, mode, seed, n):
    layers = {}
    counts = dict(retained=0, reclaimed=0, re_sensitized=0)
    for i, layer in enumerate(("q_proj", "k_proj")):
        kept = 0 if mode == "viveka_fixed" else 1 + 2 * i
        states = dict(retained=min(1, kept), reclaimed=int(kept > 1), re_sensitized=max(kept - 2, 0))
        trajectory = [0.2 + i + (t >= task) * 0.1 + 0.01 * seed for t in range(n + 1)]
        layers[layer] = dict(frame="ordered_qr_modes", n_selected=kept, **states,
                             mean_trajectory=trajectory if kept else [])
        for k in counts:
            counts[k] += states[k]
    return dict(task_idx=task, counts=counts, layers=layers)


@pytest.fixture
def phase4(tmp_path):
    root = tmp_path / "phase4_continual" / ARCH
    for suite in SUITES:
        n = 10 if suite == "hybrid" else 8
        for method in (*METHODS[:-1], "viveka_fixed", "viveka_accumulated", "viveka_evolving"):
            for seed in (1, 3):
                r = [[0.2 + (k < t) * 0.3 + seed * 0.01 for k in range(n)] for t in range(n + 1)]
                rec = dict(seed=seed, optimizer=method.split("_")[0], lr=1e-4, split="test",
                           tasks=[f"task_{k + 1}" for k in range(n)], R=r, OP=np.mean(r[-1]),
                           BWT=0.0, FWT=0.0, bpb_matrix=[[1.2] * n for _ in r],
                           per_item=[[[x] for x in row] for row in r],
                           base_kl=[0.01 * t for t in range(n + 1)], anchor_bpb=[1.0] * (n + 1),
                           stages=[dict(steps=120, train_tokens=200, train_token_nll=2.0,
                                        theory_probes=[], probe_wall_time_s=0.1) for _ in range(n)],
                           fisher_snapshots=[], circuit_reclamation={})
                if suite == "hybrid" and method.startswith("viveka"):
                    rec["circuit_reclamation"] = {str(t): circuit(t, method, seed, n) for t in (2, 6, 10)}
                write(root / suite / f"{ARCH}_{suite}_{method}_s{seed}.json", rec)
    return root.parent


@pytest.fixture
def phase5(tmp_path):
    root = tmp_path / "phase5_pretrain_ladder" / "scale_50m"
    for stage in ("p1", "p2_from_muon_by", "p2_from_viveka_by"):
        methods = ("adamw", "muon", "soap", "viveka") if stage == "p1" else (
            "adamw", "muon", "soap", "viveka_mu1", "viveka_mu3")
        for i, method in enumerate(methods):
            for seed in (1, 2):
                history = []
                for step in (2, 4):
                    per = {}
                    for j, domain in enumerate(DOMAINS):
                        nll = i + 1 + 0.1 * (seed + j + step)
                        per[domain] = dict(bpb=nll / (2 * math.log(2)), token_nll=nll, ppl=math.exp(nll),
                                           kl=None if stage == "p1" else (j + step) / 100,
                                           total_nats=100 * nll, total_tokens=100, total_utf8_bytes=200)
                    nll = np.mean([d["token_nll"] for d in per.values()])
                    history.append(dict(step=step, per_domain=per, train_tokens=step * 10,
                                        overall_token_nll=nll, overall_ppl=math.exp(nll),
                                        overall_bpb=nll / (2 * math.log(2)),
                                        overall_kl=None if stage == "p1" else 0.06))
                write(root / f"scale_50m_{stage}_{method}_s{seed}.json",
                      dict(history=history, train_tokens=40, train_token_nll=2.1, throughput_tok_s=1000,
                           peak_gpu_vram_bytes=12345, refresh_count=2, probe_wall_time_s=0.5))
    # Metadata only; seed outcomes must come from trainer files.
    write(root / "summary_scale_50m.json", dict(preset="scale_50m", shift_domain="bio", phase1={},
                                                phase2_from_base={}))
    return root.parent


def test_locked_lrs(sweep):
    result = analysis.select_locked_lrs_from_sweep(sweep)
    assert result["target"] == pytest.approx(1.4)
    for method, grid in result["grid"].items():
        assert len(grid) == 7
        assert grid[0]["ratio_to_raw"] == 1
        assert grid[0]["weighted_spearman"] == pytest.approx(0.1)
        assert grid[0]["basis_leakage_weighted_mean"] == 1.5
        eligible = [r for r in grid if r["cal_bpb"] <= 1.4]
        assert result["locked_lrs"][method] == min(eligible, key=lambda r: r["lambada_kl"])["lr"]
    # Both downstream scripts look up these flat, base optimizer keys.
    assert json.loads(result["config_path"].read_text()) == result["locked_lrs"]
    result = analysis.select_locked_lrs_from_sweep(sweep, metric="cal_acc")
    assert result["target"] == pytest.approx(0.95 * 0.7)
    assert result["locked_lrs"]["viveka"] == pytest.approx(0.01)
    with pytest.raises(ValueError, match="no LR meets"):
        analysis.select_locked_lrs_from_sweep(sweep, metric="cal_acc", target=1)
    assert json.loads(result["config_path"].read_text()) == result["locked_lrs"]


def test_validation_only(sweep):
    data = json.loads(sweep.read_text())
    row = data["optimizers"]["viveka"][0]
    row["split"] = "test"
    write(sweep, data)
    with pytest.raises(ValueError, match="validation"):
        analysis.select_locked_lrs_from_sweep(sweep)


def test_failed_grid_point_remains_in_audit(sweep):
    data = json.loads(sweep.read_text())
    rows = data["optimizers"]["adamw"]
    failed = {k: rows[0][k] for k in ("split", "arch", "optimizer", "lr")}
    rows[0] = dict(failed, error="training failed")
    write(sweep, data)
    result = analysis.select_locked_lrs_from_sweep(sweep)
    assert result["grid"]["adamw"][-1]["error"] == "training failed"
    assert result["locked_lrs"]["adamw"] != failed["lr"]


def check_tables(report, metric):
    for key in ("markdown", "typst"):
        for label in ("95% t CI", "±", metric, "95% bootstrap CI", "Wilcoxon p", "Paired t p"):
            assert label in report[key]
    assert "| Method | Metric |" in report["markdown"]
    assert "table.header(" in report["typst"]
    assert "table.hline(" in report["typst"]


def test_controls_statistics(phase3):
    result = analysis.summarize_phase3_controls(phase3)
    group = result["groups"][ARCH]
    stat = group["methods"]["viveka"]["stats"]["lambada_kl"]
    sample = np.array([0.25, 0.36, 0.64])
    assert stat["n"] == 3
    assert stat["mean"] == pytest.approx(sample.mean())
    assert stat["std"] == pytest.approx(sample.std(ddof=1))
    assert stat["sem"] == pytest.approx(stats.sem(sample))
    assert stat["ci_low"] == pytest.approx(sample.mean() - stats.t.ppf(0.975, 2) * stats.sem(sample))
    ref = group["comparisons"]["viveka"]
    assert set(ref) == set(VARIANTS) - {"viveka"}
    delta = ref["adamw"]["lambada_kl"]
    assert delta["seeds"] == [1, 3]
    diff = np.array([0.36 - 0.04, 0.64 - 0.16])
    assert delta["mean"] == pytest.approx(diff.mean())
    assert [delta["ci_low"], delta["ci_high"]] == pytest.approx([min(diff), max(diff)])
    assert delta["paired_t_p"] == pytest.approx(stats.ttest_1samp(diff, 0).pvalue)
    assert delta["wilcoxon_p"] == stats.wilcoxon(diff).pvalue
    assert ref["adamw"]["task_acc"]["wilcoxon_p"] == 1
    assert len(result["skipped"]) == 1
    assert group["methods"]["adamw"]["stats"]["weighted_spearman"]["n"] == 3
    check_tables(result, "LAMBADA exact KL")


def test_continual_statistics(phase4):
    result = analysis.summarize_phase4_continual(phase4)
    assert set(result["groups"]) == {f"{ARCH}/{suite}/test" for suite in SUITES}
    for group in result["groups"].values():
        stat = group["methods"]["viveka_fixed"]["stats"]
        assert stat["final_base_kl"]["mean"] in (0.08, 0.1)
        assert stat["OP"]["mean"] == pytest.approx(0.52)
        assert stat["task_2_bpb"]["mean"] == pytest.approx(1.2)
        assert stat["train_ppl"]["mean"] == pytest.approx(math.exp(2))
        assert set(group["comparisons"]["viveka_evolving"]) == {
            *METHODS[:-1], "viveka_accumulated", "viveka_fixed"}
    check_tables(result, "FWT")
    r = result["groups"][f"{ARCH}/hybrid/test"]["methods"]
    c = r["viveka_evolving"]["detail"][1]["circuit_reclamation"]["2"]
    assert analysis._circuit_series(c, 11)[0] == pytest.approx(0.21 + 0.75)
    assert np.isnan(analysis._circuit_series(r["viveka_fixed"]["detail"][1]["circuit_reclamation"]["2"], 11)).all()


@pytest.fixture
def cohort_sequence():
    # Task 1 acquires items 2, 3, 4: always correct, recovered, lost respectively.
    per_item = [
        [[1, 1, 0, 0, 0, 0, 0], [1, 0, 0, 0], [0, 1, 0]],
        [[0, 1, 1, 1, 1, 0, 0], [0, 0, 1, 1], [0, 1, 0]],
        [[1, 1, 1, 0, 1, 0, 1], [1, 1, 1, 0], [0, 0, 1]],
        [[1, 0, 1, 1, 0, 1, 0], [0, 0, 1, 0], [1, 1, 0]],
    ]
    base = dict(arc_easy=dict(per_item=[1, 1, 0]), piqa=dict(per_item=[1, 1, 0, 1]),
                sciq=dict(per_item=[0, 0, 1]))
    final = dict(sciq=dict(per_item=[1, 0, 1]), piqa=dict(per_item=[0, 1, 0, 0]),
                 arc_easy=dict(per_item=[0, 1, 1]))
    return per_item, [base, None, None, final]


def test_continual_cohorts(cohort_sequence):
    c = analysis.compute_continual_cohorts(*cohort_sequence)
    assert c["n_items"] == 14
    assert c["base_correct"] == 4
    assert c["base_retained"] == 2
    assert c["base_retained_rate"] == 2 / 4
    assert c["newly_acquired"] == 6
    assert c["newly_acquired_rate"] == 6 / 10
    assert c["continuously_retained"] == 3
    assert c["continuously_retained_rate"] == 3 / 6
    assert c["recovered"] == 1
    assert c["final_acquired_retained"] == 4
    assert c["final_acquired_retained_rate"] == 4 / 6
    assert c["late_corrected"] == 1
    assert c["anchor_base_correct"] == 6
    assert c["anchor_lost"] == 3
    assert c["anchor_gained"] == 2
    assert c["anchor_net_delta"] == -1
    assert c["anchor_net_delta_rate"] == -0.1
    assert c["after_mean"] == pytest.approx((4 / 7 + 3 / 4 + 2 / 3) / 3)
    assert c["bwt"] == -0.25
    assert c["OP"] == pytest.approx((4 / 7 + 1 / 4 + 2 / 3) / 3)
    assert abs(c["OP"] - (c["after_mean"] + 2 / 3 * c["bwt"])) < 1e-12


def test_continual_cohorts_preserve_continuous_scores():
    c = analysis.compute_continual_cohorts([
        [[0.49, 0.50], [0.30]],
        [[0.50, 0.95], [0.60]],
        [[0.49, 0.25], [0.70]],
    ])
    assert c["base_correct"] == 1
    assert c["newly_acquired"] == 2
    assert c["continuously_retained"] == 1
    assert c["after_mean"] == pytest.approx(0.7125)
    assert c["bwt"] == pytest.approx(-0.355)
    assert c["OP"] == pytest.approx(0.535)
    assert abs(c["OP"] - (c["after_mean"] + 0.5 * c["bwt"])) < 1e-12


def test_continual_cohorts_empty_eligible_sets():
    c = analysis.compute_continual_cohorts([[[1]], [[0]]], anchor_mc=[None, None])
    assert c["after_mean"] == c["OP"] == 0
    assert c["base_retained_rate"] == 0
    assert c["newly_acquired_rate"] is None
    assert c["continuously_retained_rate"] is None
    assert "anchor_lost" not in c


def test_continual_cohorts_require_paired_items(cohort_sequence):
    items, anchors = cohort_sequence
    anchors[-1]["piqa"]["per_item"].pop()
    with pytest.raises(ValueError):
        analysis.compute_continual_cohorts(items, anchors)
    items[2][0].pop()
    with pytest.raises(ValueError):
        analysis.compute_continual_cohorts(items)


def test_continual_summary_mixed_records(tmp_path, cohort_sequence):
    items, anchors = cohort_sequence
    r = [[float(np.mean(task)) for task in row] for row in items]
    rec = dict(tasks=["a", "b", "c"], split="test", R=r, OP=np.mean(r[-1]), BWT=-0.25,
               FWT=0.0, bpb_matrix=[[1.2] * 3 for _ in r], base_kl=[0.0] * 4,
               anchor_bpb=[1.0] * 4, circuit_reclamation={})
    root = tmp_path / ARCH / "hybrid"
    for seed, extra in enumerate(({}, dict(per_item=items), dict(per_item=items, anchor_mc=anchors))):
        write(root / f"{ARCH}_hybrid_adamw_s{seed}.json", dict(rec, seed=seed, **extra))

    result = analysis.summarize_phase4_continual(tmp_path)
    assert not result["skipped"]
    run = result["groups"][f"{ARCH}/hybrid/test"]["methods"]["adamw"]
    assert run["stats"]["OP"]["n"] == 3
    assert "after_mean" not in run["seeds"][0]
    assert run["stats"]["after_mean"]["n"] == 2
    assert run["detail"][2]["cohorts"]["recovered"] == 1
    expected = dict(after_mean=(4 / 7 + 3 / 4 + 2 / 3) / 3, newly_acquired_rate=0.6,
                    continuously_retained_rate=0.5, anchor_lost_count=3, anchor_gained_count=2)
    for key, value in expected.items():
        assert run["seeds"][2][key] == pytest.approx(value)
        assert run["stats"][key]["mean"] == pytest.approx(value)
        assert key.replace("_", " ") in result["markdown"]
        assert key.replace("_", " ") in result["typst"]
    assert run["samples"]["anchor_lost_count"] == {2: 3}
    assert run["samples"]["anchor_gained_count"] == {2: 2}


def test_ladder_statistics(phase5):
    result = analysis.summarize_phase5_ladder(phase5)
    assert len(result["groups"]) == 3
    group = result["groups"]["scale_50m/phase1"]
    assert "overall_kl" not in group["methods"]["adamw"]["stats"]
    for base in ("muon", "viveka"):
        group = result["groups"]["scale_50m/phase2_from_" + base]
        assert set(group["comparisons"]) == {"viveka_mu1", "viveka_mu3"}
        assert set(group["comparisons"]["viveka_mu3"]) == {"adamw", "muon", "soap"}
        stat = group["methods"]["adamw"]["stats"]
        assert stat["bio_token_nll"]["mean"] == pytest.approx(1.85)
        assert stat["retained_kl"]["mean"] == pytest.approx((4 + 5 + 6 + 8) / 400)
        assert stat["shift_bpb"] == stat["bio_bpb"]
        assert stat["overall_ppl"]["n"] == 2
    check_tables(result, "overall token NLL")
    (phase5 / "scale_50m" / "summary_scale_50m.json").unlink()
    # In progress: derive retained-domain means only when the held-out domain is known.
    key = "scale_50m/phase2_from_muon"
    partial = analysis.summarize_phase5_ladder(phase5, n_boot=100)
    assert "shift_bpb" not in partial["groups"][key]["methods"]["adamw"]["stats"]
    explicit = analysis.summarize_phase5_ladder(phase5, shift_domain="math", n_boot=100)
    stats_ = explicit["groups"][key]["methods"]["adamw"]["stats"]
    assert stats_["shift_bpb"] == stats_["math_bpb"]


def test_single_seed_and_disjoint_pairs(phase3):
    for path in phase3.rglob("*_s*.json"):
        if path.name not in {f"{ARCH}_viveka_s0.json", f"{ARCH}_adamw_s1.json"}:
            path.unlink()
    group = analysis.summarize_phase3_controls(phase3)["groups"][ARCH]
    stat = group["methods"]["viveka"]["stats"]["task_acc"]
    assert stat["n"] == 1 and math.isnan(stat["ci_low"])
    paired = group["comparisons"]["viveka"]["adamw"]["task_acc"]
    assert paired["n"] == 0 and paired["mean"] is paired["paired_t_p"] is None


def test_figures(sweep, phase3, phase4, tmp_path):
    pytest.importorskip("matplotlib", reason="optional rendering dependency")
    from PIL import Image

    out = tmp_path / "plots"
    continual = analysis.summarize_phase4_continual(phase4, n_boot=100)
    sets = [
        (analysis.plot_calibration_frontiers(analysis.select_locked_lrs_from_sweep(sweep), out), 1),
        (analysis.plot_theory_and_controls(analysis.summarize_phase3_controls(phase3, n_boot=100), out), 1),
        (analysis.plot_continual_curves(continual, out), 6),
        (analysis.plot_capacity_reclamation(continual, out), 1),
    ]
    for files, expected in sets:
        assert len(set(files)) == expected * 2
        for svg in (p for p in files if p.suffix == ".svg"):
            root = ET.parse(svg).getroot()
            assert root.tag == "{http://www.w3.org/2000/svg}svg"
            assert root.findall(".//{http://www.w3.org/2000/svg}path")
            png = svg.with_suffix(".png")
            assert png in files
            with Image.open(png) as im:
                assert im.format == "PNG" and min(im.size) > 300
                im.verify()
    svg = sets[-1][0][0].read_text()
    assert "No selected modes:" in svg and "Re-sensitized" in svg
