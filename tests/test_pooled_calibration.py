"""Mathematical and scope checks for conditional pooled Brier comparisons."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from scipy.stats import t

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from pooled_calibration import (
    leave_one_dataset_out, paired_brier_data, pooled_by_horizon, pooled_estimate,
)


def toy():
    return pd.DataFrame(dict(
        dataset=["a", "a", "b", "c"], horizon=[24] * 4,
        incident_id=["a1", "a2", "b1", "c1"], fold=["f50"] * 4,
        first_observed_at=["2020-12-28", "2021-01-03", "2020-12-29", "2021-01-04"],
        delta=[-.3, -.1, .2, .6],
    ))


def test_hand_computed_equal_dataset_cluster_scores():
    # Source means are -.2,.2,.6; equal-source mean=.2. Normalized cluster
    # scores are -2/15,0,2/15, so variance=(3/2)*2*(2/15)^2=4/75.
    result = pooled_estimate(toy())
    assert result["estimate"] == pytest.approx(.2)
    assert result["variance"] == pytest.approx(4 / 75)
    assert result["standard_error"] == pytest.approx(np.sqrt(4 / 75))
    assert result["t_reference_df"] == 2
    assert result["low"] == pytest.approx(.2 - t.ppf(.975, 2) * np.sqrt(4 / 75))
    assert result["high"] == pytest.approx(.2 + t.ppf(.975, 2) * np.sqrt(4 / 75))
    assert result["effective_cluster_count"] == pytest.approx(3)
    assert any("Only 3 clusters" in x for x in result["warnings"])


def test_case_weighting_is_different_with_unequal_source_sizes():
    result = pooled_estimate(toy(), weighting="case")
    assert result["estimate"] == pytest.approx(.1)
    # Cluster scores: a=-.15,b=.025,c=.125.
    assert result["variance"] == pytest.approx(1.5 * (.15 ** 2 + .025 ** 2 + .125 ** 2))
    assert result["largest_cluster_weight"] == pytest.approx(.5)
    assert result["effective_cluster_count"] == pytest.approx(1 / (.5 ** 2 + .25 ** 2 + .25 ** 2))


def test_equal_source_cr1_equals_sample_variance_of_source_means_over_sources():
    data = toy()
    means = data.groupby("dataset").delta.mean().to_numpy()
    result = pooled_estimate(data)
    assert result["variance"] == pytest.approx(means.var(ddof=1) / len(means))


@pytest.mark.parametrize("weighting", ["equal_dataset", "case"])
def test_repeating_all_cases_with_new_ids_does_not_invent_information(weighting):
    data = toy()
    copies = data.copy()
    copies.incident_id += "-copy"
    duplicated = pd.concat([data, copies], ignore_index=True)
    first = pooled_estimate(data, weighting=weighting)
    second = pooled_estimate(duplicated, weighting=weighting)
    for name in ["estimate", "variance", "standard_error", "low", "high"]:
        assert second[name] == pytest.approx(first[name])
    assert second["n_clusters"] == first["n_clusters"]


def test_source_week_clusters_are_qualified_and_iso_year_is_correct():
    result = pooled_estimate(toy(), clustering="dataset_week")
    # Dec 28 and Jan 3 are both ISO2020-W53, with a separate b cluster
    # even though it has the same week. Jan 4 is ISO2021-W01.
    assert result["n_clusters"] == 3
    rows = {(r["dataset"], r["iso_year"], r["iso_week"]): r for r in result["cluster_summaries"]}
    assert rows[("a", 2020, 53)]["n_cases"] == 2
    assert rows[("b", 2020, 53)]["n_cases"] == 1
    assert rows[("c", 2021, 1)]["n_cases"] == 1
    assert any("serial dependence" in x for x in result["warnings"])


def test_source_week_variance_uses_week_scores_not_source_scores():
    data = toy()
    data.loc[1, "first_observed_at"] = "2021-01-04"
    result = pooled_estimate(data, clustering="dataset_week")
    # With mu=.2, case weights 1/6,1/6,1/3,1/3, scores are
    # -1/12,-1/20,0,2/15, with four independent hypothetical weeks.
    expected = 4 / 3 * ((1 / 12) ** 2 + (1 / 20) ** 2 + (2 / 15) ** 2)
    assert result["n_clusters"] == 4
    assert result["variance"] == pytest.approx(expected)


def test_row_order_and_shift_invariance():
    first = pooled_estimate(toy())
    changed = toy().sample(frac=1, random_state=73)
    changed.delta += .1
    second = pooled_estimate(changed)
    assert second["estimate"] == pytest.approx(first["estimate"] + .1)
    assert second["variance"] == pytest.approx(first["variance"])


def test_leave_one_source_recomputes_equal_source_weights():
    rows = leave_one_dataset_out(toy())
    omitted_a = next(r for r in rows if r["omitted_dataset"] == "a")
    assert omitted_a["estimate"] == pytest.approx(.4)
    omitted_b = next(r for r in rows if r["omitted_dataset"] == "b")
    assert omitted_b["estimate"] == pytest.approx(.2)
    assert omitted_b["n_cases"] == 3
    assert all(r["weight"] == pytest.approx(.5) for r in omitted_b["cluster_summaries"])


def test_one_cluster_keeps_point_estimate_but_has_no_interval():
    result = pooled_estimate(toy().query("dataset == 'a'"))
    assert result["status"] == "insufficient_clusters"
    assert result["estimate"] == pytest.approx(-.2)
    assert result["standard_error"] is None and result["low"] is None


def test_zero_cluster_score_variance_is_explicit_and_does_not_claim_certainty():
    result = pooled_estimate(toy().assign(delta=0.))
    assert result["standard_error"] == 0
    assert result["low"] == result["high"] == 0
    assert any("zero population uncertainty" in x for x in result["warnings"])


def test_empty_sample_has_explicit_unsupported_status():
    result = pooled_estimate(toy().iloc[:0])
    assert result["status"] == "empty_sample"
    assert result["estimate"] is None and result["n_clusters"] == 0


def test_separate_horizons_cannot_be_accidentally_stacked():
    data = toy()
    other = toy().assign(horizon=4, delta=lambda x: -x.delta)
    stacked = pd.concat([data, other], ignore_index=True)
    with pytest.raises(ValueError, match="one horizon"):
        pooled_estimate(stacked)
    with pytest.raises(ValueError, match="one horizon"):
        leave_one_dataset_out(stacked)
    rows = pooled_by_horizon(stacked)
    assert [r["horizon"] for r in rows] == [4, 24]
    assert [r["estimate"] for r in rows] == pytest.approx([-.2, .2])


def test_paired_losses_match_hand_calculation_and_keep_input_unchanged():
    data = toy().drop(columns="delta")
    data["y"] = [0, 1, 1, 0]
    data["terminal"] = [.1, .6, .8, .3]
    data["followup"] = [.2, .9, .7, .1]
    result = paired_brier_data(data)
    assert result.delta.tolist() == pytest.approx([.03, -.15, .05, -.08])
    assert "delta" not in data


@pytest.mark.parametrize("column,value", [("delta", np.nan), ("delta", np.inf),
    ("delta", 1.1), ("dataset", None), ("dataset", ""), ("incident_id", None),
    ("horizon", 0), ("horizon", 4.5), ("fold", None)])
def test_invalid_deltas_and_identifiers_are_rejected(column, value):
    data = toy().astype({"horizon": float})
    data.loc[0, column] = value
    with pytest.raises(ValueError):
        pooled_estimate(data)


def test_duplicated_case_across_folds_is_rejected():
    data = toy()
    copied = data.iloc[[0]].assign(fold="f70")
    with pytest.raises(ValueError, match="only once"):
        pooled_estimate(pd.concat([data, copied], ignore_index=True))


@pytest.mark.parametrize("column,value", [("y", .5), ("terminal", -0.1),
    ("followup", 1.01), ("followup", np.nan)])
def test_paired_losses_do_not_drop_invalid_predictions(column, value):
    data = toy().assign(y=0., terminal=.2, followup=.3)
    data.loc[0, column] = value
    with pytest.raises(ValueError):
        paired_brier_data(data)


@pytest.mark.parametrize("kwargs", [dict(weighting="largest"), dict(clustering="week"),
    dict(confidence=1), dict(confidence=np.nan)])
def test_invalid_options_are_rejected(kwargs):
    with pytest.raises(ValueError):
        pooled_estimate(toy(), **kwargs)


def test_missing_or_invalid_week_does_not_silently_create_a_cluster():
    with pytest.raises(ValueError, match="first_observed_at"):
        pooled_estimate(toy().drop(columns="first_observed_at"), clustering="dataset_week")
    data = toy()
    data.loc[0, "first_observed_at"] = "not a date"
    with pytest.raises(ValueError, match="timestamp"):
        pooled_estimate(data, clustering="dataset_week")
