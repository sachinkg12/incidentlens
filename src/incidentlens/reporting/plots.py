"""Paper figures — generated from a run's CSV outputs. Matplotlib, print-friendly, no seaborn."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

plt.rcParams.update({"figure.dpi": 150, "font.size": 10, "axes.grid": True, "grid.alpha": 0.3})


def _save(fig, path: Path):
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def fig_signal_illusion(run_dir: Path, out: Path):
    """Naive (operational) vs honest (strict) AUPRC accrual — the illusion figure."""
    m = pd.read_csv(run_dir / "metrics_all_regimes.csv")
    d = m[(m.target == "difficult_incident") & (m.model == "gradient_boosting")]
    fig, ax = plt.subplots(figsize=(5, 3.4))
    for regime, style in [("operational", "o-"), ("strict", "s--")]:
        s = d[d.regime == regime].sort_values("window_k")
        ax.plot(s["window_k"], s["auprc"], style, label=f"{regime}")
    ax.set_xlabel("events observed (k)"); ax.set_ylabel("AUPRC (difficult_incident)")
    ax.set_title("Apparent early-signal accrual is largely an artifact")
    ax.set_xticks([1, 2, 3, 5]); ax.legend()
    _save(fig, out)


def fig_flat_auroc(run_dir: Path, out: Path):
    """Fixed-cohort AUROC vs window with bootstrap CIs — the honest 'no accrual' figure."""
    s = pd.read_csv(run_dir / "stats_future.csv")
    s = s[s["auroc"].notna()]
    fig, ax = plt.subplots(figsize=(5, 3.4))
    for tgt, style in [("future_reassignment", "o-"), ("future_difficult", "s--")]:
        d = s[s.target == tgt].sort_values("window_k")
        k = d["window_k"].astype(float)
        yerr = [d["auroc"] - d["ci_low"], d["ci_high"] - d["auroc"]]
        ax.errorbar(k, d["auroc"], yerr=yerr, fmt=style, capsize=3, label=tgt)
    ax.set_xlabel("events observed (k)"); ax.set_ylabel("AUROC (fixed cohort)")
    ax.set_ylim(0.5, 1.0); ax.set_xticks([1, 2, 3, 5])
    ax.set_title("More early events do not improve discrimination"); ax.legend()
    _save(fig, out)


def fig_reliability(run_dir: Path, out: Path):
    r = pd.read_csv(run_dir / "reliability_future.csv")
    d = r[r.window_k == 1]
    fig, ax = plt.subplots(figsize=(4.2, 4.2))
    ax.plot([0, 1], [0, 1], "k:", label="perfect")
    ax.plot(d["mean_predicted"], d["observed_rate"], "o-", label="calibrated model")
    ax.set_xlabel("mean predicted risk"); ax.set_ylabel("observed difficult rate")
    ax.set_title("Calibration (creation time, k=1)"); ax.legend()
    _save(fig, out)


def fig_feature_importance(run_dir: Path, out: Path):
    fi = pd.read_csv(run_dir / "feature_importance_future.csv")
    d = fi[(fi.window_k == 1) & (fi.model == "random_forest")].sort_values("importance").tail(12)
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.barh(d["feature"], d["importance"])
    ax.set_xlabel("importance"); ax.set_title("Top creation-time features (k=1)")
    _save(fig, out)


def fig_class_distribution(run_dir: Path, out: Path):
    ls = pd.read_csv(run_dir / "label_summary.csv")
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.bar(ls["label"], ls["positive_rate"])
    ax.set_ylabel("positive rate"); ax.set_title("Terminal difficulty labels")
    ax.tick_params(axis="x", rotation=30)
    for lbl in ax.get_xticklabels():
        lbl.set_ha("right")
    _save(fig, out)


def generate_all(run_dir: Path, fig_dir: Path) -> list[str]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    made = []
    for name, fn in [
        ("figure_1_class_distribution.png", fig_class_distribution),
        ("figure_2_signal_illusion.png", fig_signal_illusion),
        ("figure_3_flat_auroc.png", fig_flat_auroc),
        ("figure_4_calibration.png", fig_reliability),
        ("figure_5_feature_importance.png", fig_feature_importance),
    ]:
        try:
            fn(run_dir, fig_dir / name)
            made.append(name)
        except Exception as e:  # a missing CSV shouldn't kill the whole bundle
            print(f"  ! skipped {name}: {e}")
    return made
