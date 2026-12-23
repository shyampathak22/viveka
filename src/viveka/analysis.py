"""CPU-only analysis of the calibration, controls, continual and pretraining runs.

Pass a phase directory (or an architecture/suite subdirectory) to the summaries.
Each returns ``groups``, ``skipped`` (unreadable/incomplete runs with reasons),
and ready-to-publish ``markdown`` and ``typst`` strings. Group statistics use
one observation per seed. Contrasts are reference minus comparator, two-sided,
unadjusted, and use only the seed intersection for that particular metric.
Plots accept the corresponding summary object and an output directory, and
return the SVG/PNG paths. Matplotlib is needed only to render figures.
"""

from collections import Counter
from contextlib import contextmanager
import json
import math
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

import numpy as np
from scipy import stats

from .metrics import ContinualMatrix, paired_bootstrap_ci, summarize_seeds


_METHODS = ("adamw", "muon", "soap", "anchor", "viveka")
_CATEGORIES = ("retained", "reclaimed", "re_sensitized")
_PROBES = ("ratio_to_raw", "weighted_spearman", "basis_leakage_weighted_mean",
           "cov_pi", "basis_leakage_flattest_median")
_LABELS = {
    "adamw": "AdamW", "muon": "Muon", "soap": "SOAP", "anchor": "OnlineFisherAnchor",
    "viveka": "Viveka", "viveka_shuffled": "Shuffled", "viveka_inverted": "Inverted",
    "viveka_random_basis": "Random Basis", "viveka_fixed": "Fixed-F0",
    "viveka_evolving": "Evolving", "viveka_accumulated": "Accumulated",
    "ratio_to_raw": "R(step) / R(grad)", "weighted_spearman": "Weighted Spearman",
    "basis_leakage_weighted_mean": "Basis leakage", "anchor_mc_avg": "Mean anchor accuracy",
    "lambada_kl": "LAMBADA exact KL", "task_acc": "Task accuracy",
    "final_base_kl": "Final base KL",
}


def _label(key):
    label = key.replace("_", " ")
    for term in ("kl", "nll", "ppl"):
        label = re.sub(rf"\b{term}\b", term.upper(), label)
    return _LABELS.get(key, label)


def _finite(x):
    return isinstance(x, (int, float)) and math.isfinite(x)


def _probe_means(record):
    """Arithmetic mean over available probe steps *within* a run."""
    means = {}
    for key in _PROBES:
        values = []
        for probe in record.get("theory_probes", ()):
            value = probe.get(key)
            if key == "ratio_to_raw" and value is None:
                step, grad = probe.get("R_step"), probe.get("R_grad")
                if _finite(step) and _finite(grad) and grad != 0:
                    value = step / grad
            if _finite(value):
                values.append(value)
        means[key] = float(np.mean(values)) if values else None
    return means


def select_locked_lrs_from_sweep(summary_path, output_path=None, *, metric="cal_bpb",
                                 target=None, accuracy_fraction=0.95):
    """Lock calibration LRs before reading test outcomes.

    Default BPB ceiling = max over optimizers of their minimum BPB. Alternative
    accuracy floor = accuracy_fraction times the minimum optimizer peak. An
    explicit target replaces either threshold. Among eligible points choose
    minimum exact LAMBADA KL, then smallest distance to target, then smallest LR.
    An infeasible target or incomplete design is an error, never a silent change
    of rule. Explicitly failed grid points are retained for audit but ineligible.
    Writes only the flat LR map; returns the full grid, threshold and selection.
    """
    path = Path(summary_path)
    data = json.loads(path.read_text())
    arch = data["base"]["arch"]
    if metric not in ("cal_acc", "cal_bpb") or not 0 < accuracy_fraction <= 1:
        raise ValueError("expected cal_bpb or cal_acc and accuracy_fraction in (0, 1]")
    if set(data["optimizers"]) != set(_METHODS):
        raise ValueError("expected a calibration grid for each of the five optimizers")
    grid, valid = {}, {}
    for method, records in data["optimizers"].items():
        rows = []
        for rec in records:
            if (rec["split"] != "val" or rec["arch"] != arch or rec["optimizer"] != method
                    or rec.get("seed", 0) != 0):
                raise ValueError("calibration requires matching seed-0 validation records")
            row = {k: rec.get(k) for k in ("lr", "cal_acc", "cal_bpb", "lambada_bpb", "lambada_kl")}
            if not _finite(row["lr"]) or row["lr"] <= 0:
                raise ValueError(f"{method}: invalid LR")
            row.update(_probe_means(rec))
            if "error" in rec:
                row["error"] = rec["error"]
            rows.append(row)
        rows.sort(key=lambda r: r["lr"])
        if len(rows) != 7 or len({r["lr"] for r in rows}) != 7:
            raise ValueError(f"{method}: expected seven distinct calibration LRs")
        grid[method] = rows
        valid[method] = [r for r in rows if "error" not in r and
                         all(_finite(r[k]) for k in (metric, "lambada_kl"))]
        if not valid[method]:
            raise ValueError(f"{method}: no finite calibration results")
    lower = metric == "cal_bpb"
    if target is None:
        peaks = [(min if lower else max)(r[metric] for r in rows) for rows in valid.values()]
        target = max(peaks) if lower else accuracy_fraction * min(peaks)
    if not _finite(target):
        raise ValueError("target must be finite")
    locked = {}
    for method, rows in valid.items():
        eligible = [r for r in rows if (r[metric] <= target if lower else r[metric] >= target)]
        if not eligible:
            raise ValueError(f"{method}: no LR meets {metric} target {target:g}")
        winner = min(eligible, key=lambda r: (r["lambada_kl"], abs(r[metric] - target), r["lr"]))
        locked[method] = winner["lr"]
    dest = Path(output_path) if output_path else path.with_name(f"lr_config_{arch}.json")
    if dest.resolve() == path.resolve():
        raise ValueError("LR config output must differ from the input sweep")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=dest.parent, delete=False) as f:
        try:
            json.dump(locked, f, indent=2, allow_nan=False)
            f.write("\n")
            f.close()
            Path(f.name).replace(dest)
        finally:
            Path(f.name).unlink(missing_ok=True)
    return dict(arch=arch, metric=metric, target=target, grid=grid, locked_lrs=locked,
                config_path=dest)


def _paired(a, b, n_boot):
    seeds = sorted(a.keys() & b.keys())
    result = dict(seeds=seeds, n=len(seeds), mean=None, ci_low=None, ci_high=None,
                  wilcoxon_p=None, paired_t_p=None)
    if not seeds:
        return result
    x, y = (np.array([sample[s] for s in seeds]) for sample in (a, b))
    delta = x - y
    result["mean"] = float(delta.mean())
    if len(seeds) == 1:
        return result
    result.update(paired_bootstrap_ci(x, y, n_boot=n_boot, seed=0))
    # Wilcoxon convention: drop exact zero differences; no evidence if all zero.
    nonzero = delta[delta != 0]
    result["wilcoxon_p"] = float(stats.wilcoxon(nonzero).pvalue) if len(nonzero) else 1.0
    # Evaluate the paired t on differences, handling its zero-variance limit.
    if np.all(delta == delta[0]):
        result["paired_t_p"] = float(delta[0] == 0)
    else:
        t = abs(delta.mean()) / (delta.std(ddof=1) / math.sqrt(len(delta)))
        result["paired_t_p"] = float(2 * stats.t.sf(t, len(delta) - 1))
    return result


def _number(x):
    return f"{x:.5g}" if _finite(x) else "—"


def _table(headers, rows):
    md = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    # Literal strings avoid Typst markup (notably underscores in task IDs).
    def cells(values):
        return ", ".join("[" + "#text(" + json.dumps(v, ensure_ascii=False) + ")]" for v in values)

    typ = [f"#table(columns: {len(headers)}, stroke: none,", "  table.hline(stroke: 0.8pt),",
           f"  table.header({cells(headers)}),", "  table.hline(stroke: 0.4pt),"]
    for row in rows:
        md.append("| " + " | ".join(v.replace("|", r"\|") for v in row) + " |")
        typ.append(f"  {cells(row)},")
    typ.extend(("  table.hline(stroke: 0.8pt),", ")"))
    return "\n".join(md), "\n".join(typ)


def _finish(groups, skipped, n_boot):
    if n_boot < 1:
        raise ValueError("n_boot must be positive")
    note = ("Intervals use seeds as the sampling unit. Paired differences use shared seeds; "
            "p-values are two-sided and unadjusted. A dash means insufficient data.")
    md, typ = [note], [note]
    for name, group in sorted(groups.items()):
        methods = group["methods"]
        rows, paired_rows = [], []
        for method, run in methods.items():
            samples = {}
            for seed, values in sorted(run["seeds"].items()):
                for key, value in values.items():
                    if _finite(value):
                        samples.setdefault(key, {})[seed] = value
            run["samples"], run["stats"] = samples, {}
            for key, sample in sorted(samples.items()):
                stat = summarize_seeds(list(sample.values()))
                run["stats"][key] = stat
                half = stat["ci_high"] - stat["mean"]
                rows.append((_label(method), _label(key), str(stat["n"]),
                             f"{_number(stat['mean'])} ± {_number(half)}"))
        group["comparisons"] = {}
        for ref in group["references"]:
            against = group["comparisons"][ref] = {}
            for other, run in methods.items():
                if other in group["references"]:
                    continue
                metrics = against[other] = {}
                for key in sorted(methods[ref]["samples"].keys() & run["samples"].keys()):
                    stat = _paired(methods[ref]["samples"][key], run["samples"][key], n_boot)
                    metrics[key] = stat
                    paired_rows.append((f"{_label(ref)} − {_label(other)}", _label(key), str(stat["n"]),
                                        _number(stat["mean"]),
                                        f"[{_number(stat['ci_low'])}, {_number(stat['ci_high'])}]",
                                        _number(stat["wilcoxon_p"]), _number(stat["paired_t_p"])))
        md.append(f"### {name}")
        typ.append(f"#heading(level: 3, text({json.dumps(name)}))")
        tables = [(("Method", "Metric", "Seeds", "Mean ± 95% t CI"), rows)]
        if paired_rows:
            tables.append((("Contrast", "Metric", "Pairs", "Δ", "95% bootstrap CI",
                            "Wilcoxon p", "Paired t p"), paired_rows))
        for headers, content in tables:
            a, b = _table(headers, content)
            md.append(a)
            typ.append(b)
    return dict(groups=groups, skipped=skipped, markdown="\n\n".join(md), typst="\n\n".join(typ))


def _collect(root, decode, n_boot):
    groups, skipped = {}, {}
    for path in sorted(Path(root).rglob("*_s*.json")):
        if path.name.startswith("summary_") or not re.search(r"_s-?\d+\.json$", path.name):
            continue
        try:
            rec = json.loads(path.read_text())
            name, method, seed, refs, metrics, detail = decode(path, rec)
        except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
            skipped[str(path)] = str(exc)
            continue
        group = groups.setdefault(name, dict(methods={}, references=[]))
        run = group["methods"].setdefault(method, dict(seeds={}, detail={}))
        if seed in run["seeds"]:
            raise ValueError(f"duplicate {name}/{method}/seed {seed}: {path}")
        run["seeds"][seed], run["detail"][seed] = metrics, detail
        if refs and method not in group["references"]:
            group["references"].append(method)
    return _finish(groups, skipped, n_boot)


def summarize_phase3_controls(root, *, n_boot=10000):
    """Summarize final held-out scores and within-run means of the theory probes."""
    def decode(path, rec):
        arch, method, seed = rec["arch"], rec["variant"], rec["seed"]
        if path.stem != f"{arch}_{method}_s{seed}":
            raise ValueError("record identity does not match filename")
        keys = ("task_acc", "task_bpb", "fomc_acc", "fomc_bpb", "comp_acc", "comp_bpb",
                "anchor_mc_avg", "lambada_bpb", "lambada_kl")
        metrics = {k: rec[k] for k in keys}
        metrics.update({f"{k}_acc": v for k, v in rec["anchor_mc"].items()})
        metrics.update(_probe_means(rec))
        return arch, method, seed, method == "viveka", metrics, {}

    return _collect(root, decode, n_boot)


# Consistent method identities across panels. Marker shape is a second cue.
_STYLES = {
    "adamw": ("#666666", "s"), "muon": ("#0072B2", "^"), "soap": ("#D55E00", "D"),
    "anchor": ("#009E73", "v"), "viveka": ("#171717", "o"),
    "viveka_shuffled": ("#A45183", "P"), "viveka_inverted": ("#B67500", "X"),
    "viveka_random_basis": ("#3986A8", "<"), "viveka_evolving": ("#171717", "o"),
    "viveka_accumulated": ("#A45183", "P"), "viveka_fixed": ("#B67500", "X"),
}


@contextmanager
def _figure(rows, cols, width, height):
    import matplotlib as mpl
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    style = {"font.family": "serif", "font.size": 9, "axes.spines.top": False,
             "axes.spines.right": False, "axes.axisbelow": True, "svg.fonttype": "none",
             "legend.frameon": False, "axes.titlesize": 10}
    with mpl.rc_context(style):
        fig = Figure(figsize=(width, height), constrained_layout=True)
        FigureCanvasAgg(fig)
        try:
            yield fig, fig.subplots(rows, cols, squeeze=False).ravel()
        finally:
            fig.clear()


def _save(fig, out_dir, name):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in ("svg", "png"):
        path = out_dir / f"{name.replace('/', '_')}.{ext}"
        fig.savefig(path, dpi=180, bbox_inches="tight")
        paths.append(path)
    return paths


def _legend(ax, methods):
    from matplotlib.lines import Line2D

    ax.set_axis_off()
    handles = []
    for method in methods:
        color, marker = _STYLES[method]
        handles.append(Line2D([], [], color=color, marker=marker, label=_label(method), markersize=4))
    ax.legend(handles=handles, loc="center", title="Optimizer")


def plot_calibration_frontiers(selection, out_dir):
    """Plot each validation grid in ascending LR order; outline the locked point."""
    with _figure(1, 3, 10, 3.4) as (fig, axes):
        for ax, key, xlabel in zip(axes[:2], ("cal_bpb", "cal_acc"),
                                   ("Calibration bits per byte", "Calibration accuracy"), strict=True):
            for method in _METHODS:
                rows = selection["grid"][method]
                color, marker = _STYLES[method]
                xy = [(r[key], r["lambada_kl"]) if "error" not in r and _finite(r[key])
                      and _finite(r["lambada_kl"]) else (np.nan, np.nan) for r in rows]
                ax.plot(*zip(*xy), color=color, marker=marker, ms=4, lw=1)
                i = next(i for i, r in enumerate(rows) if r["lr"] == selection["locked_lrs"][method])
                ax.scatter(*xy[i], s=77, facecolors="none", edgecolors=color, lw=1.2)
            if key == selection["metric"]:
                ax.axvline(selection["target"], color="0.6", ls=":", lw=1)
            ax.set(xlabel=xlabel, ylabel="LAMBADA exact forward KL")
            ax.grid(axis="y", alpha=0.2)
        _legend(axes[-1], _METHODS)
        fig.suptitle(f"{selection['arch']} · calibration grid (rings: locked LR)")
        return _save(fig, out_dir, f"calibration_{selection['arch']}")


def _dots(n, width=0.16):
    return np.linspace(-width, width, n) if n > 1 else np.zeros(n)


def _summary_panel(ax, methods, key, *, bars=False):
    """One row per method; dots are seeds, whiskers are Student-t intervals."""
    for i, (method, run) in enumerate(methods.items()):
        if key not in run["stats"]:
            continue
        stat, color = run["stats"][key], _STYLES[method][0]
        if bars:
            ax.barh(i, stat["mean"], color=color, alpha=0.30, height=0.58)
        vals = list(run["samples"][key].values())
        ax.scatter(vals, i + _dots(len(vals)), s=10, color=color, alpha=0.45)
        hw = stat["ci_high"] - stat["mean"] if stat["n"] > 1 else None
        ax.errorbar(stat["mean"], i, xerr=hw, fmt=_STYLES[method][1], color=color,
                    lw=1.1, capsize=2, ms=4)
    ax.set_yticks(range(len(methods)), [_label(m) for m in methods])
    ax.set_ylim(len(methods) - 0.5, -0.5)
    ax.set_title(_label(key))
    ax.grid(axis="x", alpha=0.20)


def plot_theory_and_controls(report, out_dir):
    """Plot probe and retention outcomes alongside realized test learning.

    LRs are locked on validation. The task accuracy panel exposes any residual
    test imbalance instead of selecting seeds or retuning on the test set.
    """
    paths = []
    for arch, group in report["groups"].items():
        methods = group["methods"]
        keys = ("weighted_spearman", "basis_leakage_weighted_mean", "ratio_to_raw",
                "lambada_kl", "anchor_mc_avg", "task_acc")
        with _figure(2, 3, 12, max(5, len(methods) * 0.72)) as (fig, axes):
            for ax, key in zip(axes, keys, strict=True):
                _summary_panel(ax, methods, key)
            fig.suptitle(f"{arch} · calibration-locked controls (dots: seeds; whiskers: 95% CI)")
            paths.extend(_save(fig, out_dir, f"theory_{arch}"))
    return paths


def _curve(ax, series, method):
    data = np.asarray(series, dtype=float)
    color, marker = _STYLES[method]
    means, lows, highs = [], [], []
    for t, col in enumerate(data.T):
        values = col[np.isfinite(col)]
        stat = summarize_seeds(values) if len(values) else {}
        means.append(stat.get("mean", np.nan))
        lows.append(stat.get("ci_low", np.nan))
        highs.append(stat.get("ci_high", np.nan))
        ax.scatter(t + _dots(len(values), 0.08), values, s=5, color=color, alpha=0.3)
    x = np.arange(data.shape[1])
    ax.fill_between(x, lows, highs, color=color, alpha=0.12, linewidth=0)
    ax.plot(x, means, color=color, marker=marker, ms=3, lw=1.1)
    ax.set_xticks(x)
    ax.grid(axis="y", alpha=0.15)


def plot_continual_curves(report, out_dir):
    """Per-task R[t,k] panels and final transfer/drift bars for each suite."""
    paths = []
    for name, group in report["groups"].items():
        methods = group["methods"]
        details = [d for run in methods.values() for d in run["detail"].values()]
        tasks = details[0]["tasks"]
        if any(d["tasks"] != tasks for d in details):
            raise ValueError(f"{name}: cannot overlay trajectories with different task orders")
        rows = math.ceil((len(tasks) + 1) / 3)
        with _figure(rows, 3, 10, 2.55 * rows) as (fig, axes):
            for k, task in enumerate(tasks):
                ax = axes[k]
                for method, run in methods.items():
                    _curve(ax, [[row[k] for row in d["R"]] for d in run["detail"].values()], method)
                ax.axvline(k + 1, color="0.6", ls=":", lw=0.8)
                ax.set(title=f"Task {k + 1}: {task}", xlabel="Tasks completed", ylabel="Capability score")
            _legend(axes[len(tasks)], methods)
            for ax in axes[len(tasks) + 1:]:
                ax.set_axis_off()
            fig.suptitle(f"{name} · task retention (bands: pointwise 95% CI)")
            paths.extend(_save(fig, out_dir, f"retention_{name}"))
        with _figure(2, 2, 8.2, max(4.5, 0.70 * len(methods))) as (fig, axes):
            for ax, key in zip(axes, ("OP", "BWT", "FWT", "final_base_kl"), strict=True):
                _summary_panel(ax, methods, key, bars=True)
            fig.suptitle(f"{name} · transfer and drift (whiskers: 95% CI)")
            paths.extend(_save(fig, out_dir, f"transfer_{name}"))
    return paths


def _circuit_series(circuit, n_rows):
    """Average over selected modes, not layers; no modes means no sensitivity."""
    layers = [layer for layer in circuit["layers"].values() if layer["n_selected"] > 0]
    if not layers:
        return [np.nan] * n_rows
    if any(len(layer["mean_trajectory"]) != n_rows for layer in layers):
        raise ValueError("Task-2 circuit trajectory must include the base and all task rows")
    return np.average(np.asarray([layer["mean_trajectory"] for layer in layers], dtype=float), axis=0,
                      weights=[layer["n_selected"] for layer in layers])


def plot_capacity_reclamation(report, out_dir):
    """Hybrid Task-2 selected-mode sensitivity and absolute final mode counts."""
    paths = []
    for name, group in report["groups"].items():
        if name.split("/")[1] != "hybrid":
            continue
        circuits = {}
        for method in ("viveka_fixed", "viveka_accumulated", "viveka_evolving"):
            if method in group["methods"]:
                runs = group["methods"][method]["detail"]
                samples = [r["circuit_reclamation"]["2"] for r in runs.values()
                           if "2" in r["circuit_reclamation"]]
                if samples:
                    circuits[method] = samples
        if not circuits:
            continue
        with _figure(1, 3, 10.5, 3.5) as (fig, axes):
            ax, counts, legend = axes
            for t in (2, 6, 10):
                ax.axvline(t, color="0.75", ls=":", lw=0.9)
            width = 0.75 / len(circuits)
            empty = []
            for i, (method, samples) in enumerate(circuits.items()):
                trajectories = [_circuit_series(s, 11) for s in samples]
                if np.isfinite(trajectories).any():
                    _curve(ax, trajectories, method)
                else:
                    empty.append(_label(method))
                color = _STYLES[method][0]
                for j, key in enumerate(_CATEGORIES):
                    values = [s["counts"][key] for s in samples]
                    stat = summarize_seeds(values)
                    x = j + (i - (len(circuits) - 1) / 2) * width
                    hw = stat["ci_high"] - stat["mean"] if len(values) > 1 else None
                    counts.bar(x, stat["mean"], width * 0.92, color=color, alpha=0.48,
                               yerr=hw, capsize=2)
                    counts.scatter(x + _dots(len(values), width / 5), values, s=8, color=color)
            ax.set(xlabel="Tasks completed (thread: 2, 6, 10)", ylabel="Mean Fisher sensitivity",
                   title="Task-2 circuit trajectory", xticks=range(11))
            counts.set_xticks(range(3), ["Retained", "Reclaimed", "Re-sensitized"], rotation=15)
            counts.set(title="Final circuit states", ylabel="Number of selected modes")
            _legend(legend, circuits)
            if empty:
                legend.text(0.5, 0.08, "No selected modes:\n" + ", ".join(empty),
                            ha="center", transform=legend.transAxes)
            fig.suptitle(f"{name} · capacity reclamation (95% CI across seeds)")
            paths.extend(_save(fig, out_dir, f"reclamation_{name}"))
    return paths


def _anchor_transitions(anchor_mc):
    """Pair the two evaluated checkpoints by benchmark and item position."""
    base, final = anchor_mc[0], anchor_mc[-1]
    if base is None and final is None:
        return {}
    if base is None or final is None or base.keys() != final.keys():
        raise ValueError("anchor_mc requires matching base and final benchmarks")
    counts = Counter()
    for name in base:
        pair = np.asarray([row[name]["per_item"] for row in (base, final)])
        if pair.ndim != 2 or not np.isin(pair, (0, 1)).all():
            raise ValueError(f"{name}: expected paired binary anchor outcomes")
        before, after = pair.astype(bool)
        counts.update(anchor_items=len(before), anchor_base_correct=int(before.sum()),
                      anchor_lost=int((before & ~after).sum()),
                      anchor_gained=int((~before & after).sum()))
    if not counts["anchor_items"]:
        return {}
    delta = counts["anchor_gained"] - counts["anchor_lost"]
    return dict(counts, anchor_net_delta=delta, anchor_net_delta_rate=delta / counts["anchor_items"])


def compute_continual_cohorts(per_item, anchor_mc=None):
    """Pool item counts across tasks, but weight tasks equally for OP and BWT.

    Each task's items must stay aligned across the N+1 checkpoints. Bare cohort
    names are counts. Acquisition is conditional on being wrong at base; retention
    is conditional on the corresponding base-correct or newly acquired cohort.
    Rates with no eligible items are None. Anchor net delta is gains minus losses.
    """
    n = len(per_item) - 1
    if n < 1 or any(len(row) != n for row in per_item):
        raise ValueError("expected per_item for N tasks at N+1 checkpoints")
    counts = Counter()
    r = np.empty((n + 1, n))
    for k in range(n):
        # Item counts may differ between tasks. Only cohort membership is binary.
        scores = np.asarray([row[k] for row in per_item], dtype=float)
        if scores.ndim != 2 or not scores.shape[1] or not ((0 <= scores) & (scores <= 1)).all():
            raise ValueError(f"task {k}: expected aligned, nonempty item scores in [0, 1]")
        r[:, k] = scores.mean(axis=1)
        correct = scores >= 0.5
        base, after, final = correct[0], correct[k + 1], correct[-1]
        acquired = ~base & after
        counts.update(
            n_items=len(base), base_correct=int(base.sum()),
            base_retained=int((base & final).sum()),
            newly_acquired=int(acquired.sum()),
            continuously_retained=int((acquired & correct[k + 1:].all(axis=0)).sum()),
            final_acquired_retained=int((acquired & final).sum()),
            late_corrected=int((~base & ~after & final).sum()),
        )
    counts["recovered"] = counts["final_acquired_retained"] - counts["continuously_retained"]
    base_wrong = counts["n_items"] - counts["base_correct"]
    acquired_count = counts["newly_acquired"]
    denominators = dict(base_retained=counts["base_correct"], newly_acquired=base_wrong,
                        continuously_retained=acquired_count, final_acquired_retained=acquired_count,
                        recovered=acquired_count, late_corrected=base_wrong - acquired_count)
    rates = {f"{key}_rate": counts[key] / size if size else None for key, size in denominators.items()}

    matrix = ContinualMatrix(R=r)
    op = matrix.overall_performance()
    after_mean = float(r[1:].diagonal().mean())
    bwt = matrix.backward_transfer() if n > 1 else 0.0  # no prior tasks to forget
    if not math.isclose(op, after_mean + (n - 1) / n * bwt, rel_tol=0, abs_tol=1e-12):
        raise ValueError("OP does not match post-task acquisition plus backward transfer")
    result = dict(counts, **rates, OP=op, after_mean=after_mean, bwt=bwt)
    if anchor_mc is not None:
        if len(anchor_mc) != n + 1:
            raise ValueError("expected N+1 anchor_mc checkpoints")
        result.update(_anchor_transitions(anchor_mc))
    return result


def summarize_phase4_continual(root, *, n_boot=10000):
    """Keep architectures, suites and evaluation splits separate; pair evolving Viveka."""
    def decode(path, rec):
        suite, arch = path.parent.name, path.parent.parent.name
        seed = rec["seed"]
        match = re.fullmatch(re.escape(f"{arch}_{suite}_") + r"(.+)" + f"_s{seed}", path.stem)
        if not match:
            raise ValueError("expected <arch>/<suite>/<arch>_<suite>_<method>_s<seed>.json")
        # The CLI accepts bare "viveka" as an alias for the evolving Fisher.
        method = "viveka_evolving" if match[1] == "viveka" else match[1]
        tasks = rec["tasks"]
        n = len(tasks)
        if not n or any(np.shape(rec[k]) != (n + 1, n) for k in ("R", "bpb_matrix")):
            raise ValueError("incomplete continual matrix")
        metrics = {k: rec[k] for k in ("OP", "BWT", "FWT")}
        for k in ("base_kl", "anchor_bpb"):
            if len(rec[k]) != n + 1:
                raise ValueError(f"incomplete {k}")
            metrics[f"final_{k}"] = rec[k][-1]
        for task, score, bpb in zip(tasks, rec["R"][-1], rec["bpb_matrix"][-1], strict=True):
            metrics[f"{task}_score"], metrics[f"{task}_bpb"] = score, bpb
        stages = rec.get("stages", [])
        if len(stages) == n and all(_finite(s.get("train_token_nll")) for s in stages):
            tokens = sum(s["train_tokens"] for s in stages)
            if tokens:
                nll = sum(s["train_token_nll"] * s["train_tokens"] for s in stages) / tokens
                metrics["train_token_nll"] = nll
                metrics["train_ppl"] = math.exp(nll) if nll < 709.78 else None
        detail = {k: rec[k] for k in ("tasks", "R", "circuit_reclamation")}
        if rec.get("per_item") is not None:
            if len(rec["per_item"]) != n + 1:
                raise ValueError("incomplete per_item trajectory")
            cohorts = compute_continual_cohorts(rec["per_item"], rec.get("anchor_mc"))
            detail["cohorts"] = cohorts
            for key in ("after_mean", "newly_acquired_rate", "continuously_retained_rate"):
                metrics[key] = cohorts[key]
            for key in ("anchor_lost", "anchor_gained"):
                metrics[f"{key}_count"] = cohorts.get(key)
        return f"{arch}/{suite}/{rec['split']}", method, seed, method == "viveka_evolving", metrics, detail

    return _collect(root, decode, n_boot)


def summarize_phase5_ladder(root, *, shift_domain=None, n_boot=10000):
    """Use final evaluations; compare each mu separately within a common base.

    Pass shift_domain for an unfinished ladder without its summary metadata.
    Without it, per-domain results are still available; no held-out domain is guessed.
    """
    metadata = {}

    def decode(path, rec):
        preset = path.parent.name
        match = re.fullmatch(re.escape(preset) + r"_(p1_|p2_from_(.+?)_by_)(.+)_s(-?\d+)", path.stem)
        if not match:
            raise ValueError("unrecognized ladder filename")
        base, method, seed = match[2], match[3], int(match[4])
        final = rec["history"][-1]
        metrics = {k: final[k] for k in ("overall_bpb", "overall_token_nll", "overall_ppl", "overall_kl")}
        metrics.update({k: rec[k] for k in ("throughput_tok_s", "peak_gpu_vram_bytes", "refresh_count",
                                            "train_token_nll", "probe_wall_time_s")})
        domains = final["per_domain"]
        for domain, values in domains.items():
            metrics.update({f"{domain}_{k}": values[k] for k in ("bpb", "token_nll", "ppl", "kl")})
        group = f"{preset}/phase1"
        if base:
            group = f"{preset}/phase2_from_{base}"
            if path.parent not in metadata:
                meta = path.with_name(f"summary_{preset}.json")
                try:
                    metadata[path.parent] = json.loads(meta.read_text())["shift_domain"]
                except (FileNotFoundError, json.JSONDecodeError, KeyError):
                    metadata[path.parent] = None
            domain = shift_domain or metadata[path.parent]
            if domain:
                metrics["shift_bpb"] = domains[domain]["bpb"]
                for k in ("bpb", "kl"):
                    values = [m[k] for d, m in domains.items() if d != domain]
                    if len(values) == 4 and all(_finite(v) for v in values):
                        metrics[f"retained_{k}"] = float(np.mean(values))
        return group, method, seed, method == "viveka" or method.startswith("viveka_mu"), metrics, {}

    return _collect(root, decode, n_boot)
