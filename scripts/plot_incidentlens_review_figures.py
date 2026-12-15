"""Render review figures from immutable predictions; never fit or alter a model.

Run with .venv/bin/python scripts/plot_incidentlens_review_figures.py --paper PATH.
The output folder contains exact plotted data, independent score checks, hashes,
and vector PDFs. Completed original study folders are read-only inputs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ["uci", "bpic2013", "bpic2014", "helpdesk", "bpic2012", "external_helpdesk"]
NAMES = dict(zip(SOURCES, ["ServiceNow", "BPIC-2013", "BPIC-2014", "Helpdesk", "BPIC-2012", "Helpdesk-2025"]))
FAMILIES = ["gb", "rf", "linear_svm"]
FAMILY_NAMES = ["Boosting", "Forest", "Linear SVM"]
COLORS = ["#236b83", "#b35b26", "#75649e"]
MARKERS = ["o", "s", "^"]
BASE = ROOT / "outputs/incidentlens_horizon_20261117"
EXTERNAL = ROOT / "outputs/incidentlens_external_helpdesk_20261117"
ROBUST = ROOT / "outputs/incidentlens_robustness_20261117"
EXTERNAL_ROBUST = ROOT / "outputs/incidentlens_external_robustness_20261117"
PROB_COLUMNS = ["p", "p_cal_trace_complete", "p_cal_terminal_observed", "p_cal_horizon_witness"]
VARIANTS = ["raw", "cal_trace_complete", "cal_terminal_observed", "cal_horizon_witness"]
INPUT_HASHES: dict[str, str] = {}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tracked(path):
    path = Path(path)
    key = str(path.relative_to(ROOT))
    value = digest(path)
    if key in INPUT_HASHES:
        assert INPUT_HASHES[key] == value, f"Input changed during export: {key}"
    INPUT_HASHES[key] = value
    return path


def read_csv(path, **kwargs):
    return pd.read_csv(tracked(path), **kwargs)


def week_contrast(y, p0, p1, first):
    """Independent grouped-sum implementation of the frozen resampling rule."""
    delta = np.square(np.asarray(p1) - y) - np.square(np.asarray(p0) - y)
    weeks = pd.to_datetime(first).dt.to_period("W").astype(str).to_numpy()
    _, group = np.unique(weeks, return_inverse=True)
    totals = np.bincount(group, weights=delta)
    counts = np.bincount(group)
    # Row-major draws reproduce 1,000 successive draws of len(groups) weeks.
    draws = np.random.default_rng(8401).integers(0, len(counts), (1000, len(counts)))
    samples = totals[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return dict(groups=len(counts), delta_brier=float(delta.mean()),
                low=float(np.quantile(samples, .025)), high=float(np.quantile(samples, .975)))


def collect_contrasts():
    metrics = {p: read_csv(p / "metrics.csv") for p in [BASE, EXTERNAL, ROBUST, EXTERNAL_ROBUST]}
    saved = {p: read_csv(p / "contrasts.csv") for p in [ROBUST, EXTERNAL_ROBUST]}
    saved_gb = read_csv(BASE / "analysis/paired_brier.csv")
    rows, checked = [], 0
    for ds in SOURCES:
        base = EXTERNAL if ds == "external_helpdesk" else BASE
        robust = EXTERNAL_ROBUST if ds == "external_helpdesk" else ROBUST
        for horizon in [4, 24]:
            cases = read_csv(base / f"{ds}_h{horizon}_cases.csv.gz", dtype={"incident_id": str}).set_index("incident_id")
            bp = read_csv(base / "predictions" / f"{ds}_f70_h{horizon}_horizon_witness_dynamic.csv.gz",
                          dtype={"incident_id": str}).set_index("incident_id")
            assert bp.index.is_unique and cases.index.is_unique
            assert np.array_equal(cases.loc[bp.index, "y"].to_numpy(int), bp.y.to_numpy(int))
            for family in FAMILIES:
                folder = base if family == "gb" else robust
                key = f"{ds}_f70_h{horizon}_horizon_witness_dynamic" if family == "gb" else f"{ds}_f70_h{horizon}_{family}"
                p = bp if family == "gb" else read_csv(folder / "predictions" / f"{key}.csv.gz",
                                                      dtype={"incident_id": str}).set_index("incident_id")
                assert p.index.equals(bp.index), key
                assert np.array_equal(p.y.to_numpy(int), bp.y.to_numpy(int)), key
                mm = metrics[folder]
                mm = mm[(mm.dataset == ds) & (mm.fold == "f70") & (mm.horizon == horizon)]
                mm = mm[(mm.train_rule == "horizon_witness") & (mm.policy == "dynamic")] if family == "gb" else mm[mm.family == family]
                m0 = mm[mm.variant == "cal_terminal_observed"].iloc[0]
                m1 = mm[mm.variant == "cal_horizon_witness"].iloc[0]
                row = dict(dataset=ds, horizon=horizon, fold="f70", family=family,
                           n=len(p), terminal_status=m0.status, witness_status=m1.status,
                           supported=m0.status == m1.status == "ok")
                if row["supported"]:
                    a, b = p.p_cal_terminal_observed.to_numpy(float), p.p_cal_horizon_witness.to_numpy(float)
                    assert np.isfinite(a).all() and np.isfinite(b).all()
                    result = week_contrast(p.y.to_numpy(int), a, b, cases.loc[p.index, "first_observed_at"])
                    assert np.isclose(result["delta_brier"], m1.brier - m0.brier, rtol=0, atol=1e-12)
                    if family == "gb" and ds != "external_helpdesk":
                        reference = saved_gb[(saved_gb.dataset == ds) & (saved_gb.horizon == horizon) &
                                             (saved_gb.fold == "f70") & (saved_gb.variant0 == "cal_terminal_observed") &
                                             (saved_gb.variant1 == "cal_horizon_witness")].iloc[0]
                    elif family != "gb":
                        ss = saved[robust]
                        reference = ss[(ss.dataset == ds) & (ss.horizon == horizon) & (ss.fold == "f70") &
                                       (ss.family == family) & (ss.rule0 == "terminal_observed") &
                                       (ss.rule1 == "horizon_witness")].iloc[0]
                    else:
                        reference = None
                    if reference is not None:
                        for field, value in result.items():
                            assert np.isclose(value, reference[field], rtol=0, atol=1e-12), (key, field)
                        checked += 1
                    row.update(result)
                else:
                    assert ds == "bpic2013", row
                    row.update(groups=pd.to_datetime(cases.loc[p.index, "first_observed_at"]).dt.to_period("W").nunique(),
                               delta_brier=np.nan, low=np.nan, high=np.nan)
                rows.append(row)
    df = pd.DataFrame(rows)
    assert len(df) == 36 and df.supported.sum() == 30 and (~df.supported).sum() == 6
    return df, checked


def collect_reliability():
    old = read_csv(BASE / "analysis/reliability_bins.csv")
    rows = []
    for ds, horizon in [("uci", 24), ("bpic2014", 4)]:
        p = read_csv(BASE / "predictions" / f"{ds}_f70_h{horizon}_horizon_witness_dynamic.csv.gz", dtype={"incident_id": str})
        for variant, column in zip(VARIANTS, PROB_COLUMNS):
            prob = p[column].to_numpy(float)
            assert np.isfinite(prob).all() and np.all((prob >= 0) & (prob <= 1))
            for j in range(10):
                inside = (prob >= j / 10) & ((prob < (j + 1) / 10) if j < 9 else prob <= 1)
                if not inside.any():
                    continue
                row = dict(dataset=ds, horizon=horizon, fold="f70", variant=variant, bin=j,
                           lower=j / 10, upper=(j + 1) / 10, n=int(inside.sum()),
                           predicted=float(prob[inside].mean()), observed=float(p.y.to_numpy(int)[inside].mean()),
                           sparse=bool(inside.sum() < 30))
                ref = old[(old.dataset == ds) & (old.horizon == horizon) & (old.fold == "f70") &
                          (old.variant == variant) & (old.bin == j)].iloc[0]
                for field in ["n", "predicted", "observed"]:
                    assert np.isclose(row[field], ref[field], rtol=0, atol=1e-12), (ds, variant, j, field)
                rows.append(row)
    df = pd.DataFrame(rows)
    for (_, _, _), group in df.groupby(["dataset", "horizon", "variant"]):
        assert group.n.sum() in [2766, 6760]
    return df


def reliability_figure(data, path):
    fig, axes = plt.subplots(1, 2, figsize=(122 / 25.4, 65 / 25.4), sharex=True, sharey=True)
    styles = [("Raw", "#59656d", "o", "-"), ("Full trace", "#b65d39", "s", "--"),
              ("Terminal", "#4c78a8", "^", "-.") , ("Witness", "#00857d", "D", ":")]
    for ax, (ds, horizon, n) in zip(axes, [("uci", 24, 2766), ("bpic2014", 4, 6760)]):
        ax.plot([0, 1], [0, 1], color=".55", ls="--", lw=.65, zorder=1)
        for variant, (label, color, marker, line) in zip(VARIANTS, styles):
            sub = data[(data.dataset == ds) & (data.variant == variant)].sort_values("bin")
            # Join only adjacent adequately populated bins. Sparse extremes
            # remain visible but do not create a visually authoritative curve.
            previous = None
            for row in sub.itertuples():
                if previous is not None and previous.bin + 1 == row.bin and not previous.sparse and not row.sparse:
                    ax.plot([previous.predicted, row.predicted], [previous.observed, row.observed],
                            color=color, ls=line, lw=.9, zorder=2)
                ax.plot(row.predicted, row.observed, marker=marker, ms=3.0 if row.sparse else 3.7,
                        markerfacecolor="white" if row.sparse else color, markeredgecolor=color,
                        markeredgewidth=.7, linestyle="none", zorder=4 if row.sparse else 3)
                previous = row
        ax.set(xlim=(-.02, 1.02), ylim=(-.02, 1.02), xticks=[0, .5, 1], yticks=[0, .5, 1])
        ax.set_aspect("equal")
        ax.set_title(f"{NAMES[ds]}, {horizon} h\n$n$ = {n:,}", fontsize=8, pad=5)
        ax.grid(alpha=.15, lw=.5)
        ax.tick_params(length=2.5, pad=2)
        ax.set_xlabel("Mean predicted probability", fontsize=8, labelpad=3)
    axes[0].set_ylabel("Observed positive fraction", fontsize=8, labelpad=4)
    handles = [Line2D([], [], color=color, marker=marker, ls=line, ms=3.7, lw=.9, label=label)
               for label, color, marker, line in styles]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.53, 1), ncol=4, frameon=False,
               handlelength=1.5, handletextpad=.4, columnspacing=.8, fontsize=8)
    fig.text(.53, .025, "Ten fixed bins; hollow markers: fewer than 30 cases", ha="center", fontsize=8)
    fig.subplots_adjust(left=.125, right=.985, bottom=.19, top=.77, wspace=.19)
    fig.savefig(path, metadata={"Title": "Final-block reliability of fixed boosting scores", "Author": "Sachin Gupta"})
    plt.close(fig)


def contrast_figure(data, path):
    fig, axes = plt.subplots(1, 2, figsize=(122 / 25.4, 94 / 25.4), sharex=True, sharey=True)
    offsets = [-.22, 0, .22]
    labels = []
    for ds in SOURCES:
        sub = data[(data.dataset == ds) & (data.family == "gb")].set_index("horizon")
        n4, n24 = int(sub.loc[4, "n"]), int(sub.loc[24, "n"])
        ntext = f"{n4:,}" if n4 == n24 else f"{n4:,}/{n24:,}"
        weeks = int(sub.loc[4, "groups"])
        if weeks != int(sub.loc[24, "groups"]):
            weeks = f"{weeks}/{int(sub.loc[24, 'groups'])}"
        labels.append(f"{NAMES[ds]}\n{ntext}; {weeks} wk")
    for ax, horizon in zip(axes, [4, 24]):
        for i, ds in enumerate(SOURCES):
            for family, color, marker, offset in zip(FAMILIES, COLORS, MARKERS, offsets):
                row = data[(data.dataset == ds) & (data.horizon == horizon) & (data.family == family)].iloc[0]
                y = i + offset
                if row.supported:
                    ax.errorbar(row.delta_brier, y, xerr=[[row.delta_brier - row.low], [row.high - row.delta_brier]],
                                fmt=marker, ms=3.5, color=color, lw=.8, capsize=1.7, markeredgewidth=.6, zorder=3)
                else:
                    ax.text(-.018, y, "-", color=color, ha="center", va="center", fontsize=8)
            if ds == "bpic2013":
                ax.text(-.014, i, "unsupported", ha="left", va="center", color=".4", fontsize=8,
                        bbox=dict(facecolor="white", edgecolor="none", pad=.2))
        ax.axvline(0, color=".35", lw=.8)
        ax.set_title(f"{horizon}-hour horizon", fontsize=8, pad=7)
        ax.set(xlim=(-.05, .014), ylim=(5.7, -.7), xticks=[-.04, -.02, 0, .01], yticks=range(6))
        ax.set_xticklabels(["-.04", "-.02", "0", "+.01"])
        ax.grid(axis="x", alpha=.18, lw=.5)
        for y in np.arange(.5, 5.5):
            ax.axhline(y, color=".92", lw=.5, zorder=0)
        ax.tick_params(axis="x", length=2.5, pad=3)
        ax.tick_params(axis="y", length=0, pad=5)
        ax.set_xlabel(r"$\Delta$ Brier", fontsize=8, labelpad=3)
    axes[0].set_yticklabels(labels, fontsize=8, linespacing=1.1)
    axes[1].tick_params(axis="y", labelleft=False)
    handles = [Line2D([], [], color=color, marker=marker, ls="none", ms=4, label=name)
               for color, marker, name in zip(COLORS, MARKERS, FAMILY_NAMES)]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.62, .995), ncol=3, frameon=False,
               handletextpad=.3, columnspacing=.8, fontsize=8)
    fig.text(.01, .87, "Source\nTest $n$; weeks", fontsize=8, va="center")
    fig.text(.64, .035, r"$\Delta$ = Brier(witness) - Brier(terminal)", ha="center", fontsize=8)
    fig.subplots_adjust(left=.32, right=.975, bottom=.16, top=.84, wspace=.14)
    fig.savefig(path, metadata={"Title": "Six-source three-family conditional Brier contrasts", "Author": "Sachin Gupta"})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--paper", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/incidentlens_review_figures_20261117")
    args = parser.parse_args()
    out = args.out.resolve()
    assert out.parent == ROOT / "outputs" and out.name.startswith("incidentlens_review_figures_"), "Use a separate review-output folder"
    if args.paper:
        assert not args.paper.resolve().is_relative_to(ROOT), "Paper must remain outside the code root"
    out.mkdir(parents=True, exist_ok=True)
    for folder in [BASE, EXTERNAL, ROBUST, EXTERNAL_ROBUST]:
        assert json.loads(tracked(folder / "verification.json").read_text())["all_checks_passed"]
    contrast, checked = collect_contrasts()
    reliability = collect_reliability()
    contrast.to_csv(out / "final_model_contrasts.csv", index=False)
    reliability.to_csv(out / "reliability_bins.csv", index=False)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": .6, "savefig.transparent": False})
    files = [out / "horizon_model_contrasts_review.pdf", out / "horizon_reliability_review.pdf"]
    contrast_figure(contrast, files[0])
    reliability_figure(reliability, files[1])
    manifest = dict(purpose="Descriptive figure export from frozen predictions; no fitting or input mutation",
                    script_sha256=digest(__file__), inputs=INPUT_HASHES,
                    bootstrap=dict(seed=8401, samples=1000, groups="calendar week of first_observed_at",
                                   interval="2.5/97.5 percentiles; conditional on fixed fits"),
                    reliability=dict(bins=10, boundaries="[j/10,(j+1)/10), last closed at 1",
                                     hollow_below=30, sparse_bins_retained=True,
                                     lines="Only adjacent bins with at least 30 cases each"),
                    checks=dict(contrast_rows=len(contrast), supported=int(contrast.supported.sum()),
                                unsupported=int((~contrast.supported).sum()),
                                existing_paired_intervals_reproduced=checked,
                                newly_exported_external_boosting_intervals=2,
                                reliability_bins_reproduced=len(reliability),
                                case_identity_and_labels_equal_across_families=True,
                                all_metric_deltas_match=True),
                    outputs={p.name: digest(p) for p in [*files, out / "final_model_contrasts.csv", out / "reliability_bins.csv"]})
    for path, value in INPUT_HASHES.items():
        assert digest(ROOT / path) == value, f"Frozen input changed: {path}"
    (out / "provenance.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    if args.paper:
        dest = args.paper.resolve() / "figures"
        assert dest.is_dir()
        for p in files:
            shutil.copy2(p, dest / p.name)
    print(json.dumps(manifest["checks"], indent=2))
    print("Figure folder:", out)


if __name__ == "__main__":
    main()
