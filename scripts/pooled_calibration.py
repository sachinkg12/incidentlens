"""Pooled paired-Brier comparisons with explicitly defined weights and clusters.

These are intercept-only estimating equations on already fitted predictions.
They do not include calibration-fitting uncertainty, recover missing outcomes,
or make a few datasets representative of a population of future datasets.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import t


_IDENTITY = ["dataset", "horizon", "incident_id", "fold"]


def _validate_identity(frame: pd.DataFrame) -> pd.DataFrame:
    missing = set(_IDENTITY).difference(frame.columns)
    if missing:
        raise ValueError(f"Missing identity columns: {sorted(missing)}")
    result = frame.copy()
    for name in ["dataset", "incident_id", "fold"]:
        if result[name].isna().any():
            raise ValueError(f"Missing {name}")
        result[name] = result[name].astype(str)
        if result[name].str.strip().eq("").any():
            raise ValueError(f"Empty {name}")
    horizon = pd.to_numeric(result["horizon"], errors="coerce").to_numpy(float)
    if not np.isfinite(horizon).all() or np.any(horizon <= 0) or np.any(horizon != np.floor(horizon)):
        raise ValueError("Horizons must be finite positive integers")
    result["horizon"] = horizon.astype(int)
    if result.duplicated(["dataset", "horizon", "incident_id"]).any():
        raise ValueError("A dataset/case/horizon must occur only once, including across folds")
    return result


def paired_brier_data(
    frame: pd.DataFrame,
    *,
    terminal_col: str = "terminal",
    followup_col: str = "followup",
    y_col: str = "y",
) -> pd.DataFrame:
    """Add follow-up-minus-terminal squared error without dropping any rows.

    The caller must select and document supported maps and identical known test
    cases before calling. Missing predictions are errors, not a fallback to raw.
    """
    result = _validate_identity(frame)
    for name in [terminal_col, followup_col, y_col]:
        if name not in result:
            raise ValueError(f"Missing {name}")
        values = pd.to_numeric(result[name], errors="coerce").to_numpy(float)
        if not np.isfinite(values).all():
            raise ValueError(f"Nonfinite {name}")
        if np.any(values < 0) or np.any(values > 1):
            raise ValueError(f"{name} must be in [0,1]")
        if name == y_col and not np.isin(values, [0, 1]).all():
            raise ValueError("Observed labels must be binary")
        result[name] = values
    result["delta"] = ((result[followup_col] - result[y_col]) ** 2
                       - (result[terminal_col] - result[y_col]) ** 2)
    return result


def _validated_deltas(frame: pd.DataFrame) -> pd.DataFrame:
    result = _validate_identity(frame)
    if "delta" not in result:
        raise ValueError("Missing delta")
    delta = pd.to_numeric(result["delta"], errors="coerce").to_numpy(float)
    if not np.isfinite(delta).all() or np.any(np.abs(delta) > 1):
        raise ValueError("Paired Brier differences must be finite and in [-1,1]")
    result["delta"] = delta
    return result


def pooled_estimate(
    frame: pd.DataFrame,
    *,
    weighting: str = "equal_dataset",
    clustering: str = "dataset",
    confidence: float = 0.95,
) -> dict:
    """Estimate a paired-Brier mean for one horizon using conventional CR1.

    ``equal_dataset`` gives every included dataset equal weight, then gives
    cases equal weight within a dataset across its included test blocks.
    ``case`` gives every case equal weight. Clusters are either entire datasets
    or dataset-qualified ISO arrival weeks. The latter is conditional on the
    fitted maps and independent-week assumptions, not a generalization interval.

    For normalized case weights w, cluster score S_g=sum(w_i*(delta_i-mu)).
    The intercept-only CR1 variance is G/(G-1)*sum(S_g**2); the usual N-1 over
    N-K adjustment is one because K=1. A t(G-1) reference is approximate,
    particularly for the at most six source clusters in the present study.
    """
    if weighting not in {"equal_dataset", "case"}:
        raise ValueError("Unknown weighting")
    if clustering not in {"dataset", "dataset_week"}:
        raise ValueError("Unknown clustering")
    if not np.isfinite(confidence) or not 0 < confidence < 1:
        raise ValueError("confidence must be strictly between zero and one")
    data = _validated_deltas(frame)
    horizons = sorted(data.horizon.unique().tolist())
    if len(horizons) > 1:
        raise ValueError("Pool one horizon at a time; use pooled_by_horizon")
    result = dict(
        status="empty_sample", horizon=horizons[0] if horizons else None,
        weighting=weighting, clustering=clustering, confidence=float(confidence),
        n_cases=len(data), n_datasets=int(data.dataset.nunique()),
        datasets=sorted(data.dataset.unique().tolist()), n_clusters=0,
        estimate=None, standard_error=None, variance=None, low=None, high=None,
        t_reference_df=None, effective_cluster_count=None,
        largest_cluster_weight=None, cluster_summaries=[],
        inference_scope=("Conditional on saved forecasts, selected supported contexts "
                         "and known test outcomes; excludes calibration/classifier fitting "
                         "uncertainty and missing-outcome uncertainty."),
        warnings=[],
    )
    if data.empty:
        return result
    if weighting == "equal_dataset":
        sizes = data.groupby("dataset")["dataset"].transform("size").to_numpy(float)
        weights = 1.0 / (data.dataset.nunique() * sizes)
    else:
        weights = np.full(len(data), 1.0 / len(data))
    if not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError("Every case weight must be finite and positive")
    # Normalize explicitly, including floating-point accumulation of 1/(D*n_s).
    weights = weights / weights.sum()
    mu = float(np.dot(weights, data.delta.to_numpy(float)))
    data["_weight"] = weights
    data["_score"] = weights * (data.delta.to_numpy(float) - mu)
    grouping = ["dataset"]
    if clustering == "dataset_week":
        if "first_observed_at" not in data:
            raise ValueError("Dataset-week clustering requires first_observed_at")
        # The datasets' timestamps are used as supplied; UTC-aware strings are
        # normalized to UTC. Missing timestamps must not silently form a cluster.
        dates = pd.to_datetime(data.first_observed_at, format="mixed", errors="coerce", utc=True)
        if dates.isna().any():
            raise ValueError("Invalid first_observed_at timestamp")
        iso = dates.dt.isocalendar()
        data["_iso_year"] = iso.year.to_numpy(int)
        data["_iso_week"] = iso.week.to_numpy(int)
        grouping += ["_iso_year", "_iso_week"]
        result["warnings"].append(
            "Dataset-week clusters require independent weeks conditional on fitted maps; "
            "shared calibration uncertainty and serial dependence are not accounted for."
        )
    grouped = data.groupby(grouping, sort=True, dropna=False)
    cluster_scores = grouped._score.sum().to_numpy(float)
    cluster_weights = grouped._weight.sum().to_numpy(float)
    g = len(cluster_scores)
    summaries = []
    for key, group in grouped:
        if not isinstance(key, tuple):
            key = (key,)
        summary = dict(dataset=str(key[0]), n_cases=len(group),
                       weight=float(group._weight.sum()), score=float(group._score.sum()))
        if clustering == "dataset_week":
            summary["iso_year"] = int(key[1])
            summary["iso_week"] = int(key[2])
        summaries.append(summary)
    result.update(
        estimate=mu, n_clusters=g,
        effective_cluster_count=float(1 / np.sum(cluster_weights ** 2)),
        largest_cluster_weight=float(cluster_weights.max()),
        cluster_summaries=summaries,
    )
    if g < 2:
        result["status"] = "insufficient_clusters"
        result["warnings"].append("Fewer than two clusters: no cluster-robust interval.")
        return result
    variance = float(g / (g - 1) * np.dot(cluster_scores, cluster_scores))
    standard_error = float(np.sqrt(variance))
    critical = float(t.ppf((1 + confidence) / 2, df=g - 1))
    result.update(status="ok", variance=variance, standard_error=standard_error,
                  t_reference_df=g - 1, low=mu - critical * standard_error,
                  high=mu + critical * standard_error)
    if g <= 6:
        result["warnings"].append(
            f"Only {g} clusters: conventional CR1 with t({g-1}) is a fragile "
            "approximation, not a correction that solves few-cluster inference."
        )
    if variance == 0:
        result["warnings"].append(
            "All estimated cluster scores are zero; zero estimated variance does "
            "not establish zero population uncertainty."
        )
    return result


def leave_one_dataset_out(frame: pd.DataFrame, **kwargs) -> list[dict]:
    """Recompute the full estimand and its weights after omitting each source."""
    data = _validated_deltas(frame)
    if data.horizon.nunique() > 1:
        raise ValueError("Leave-one-dataset-out comparisons require one horizon")
    result = []
    for name in sorted(data.dataset.unique()):
        estimate = pooled_estimate(data[data.dataset.ne(name)], **kwargs)
        estimate["omitted_dataset"] = str(name)
        result.append(estimate)
    return result


def pooled_by_horizon(frame: pd.DataFrame, **kwargs) -> list[dict]:
    """Keep horizon-specific targets separate rather than duplicating cases."""
    data = _validated_deltas(frame)
    return [pooled_estimate(group, **kwargs)
            for _, group in data.groupby("horizon", sort=True)]
