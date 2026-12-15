"""Boundary and support checks for the saved-score analysis, with no original-data writes."""
import importlib.util
from pathlib import Path

import numpy as np

SPEC = importlib.util.spec_from_file_location("saved_scores", Path(__file__).with_name("analyze_saved_scores.py"))
M = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(M)


def test_probability_bin_edges_include_zero_and_one():
    edges = np.arange(11)/10
    np.testing.assert_array_equal(M.bin_membership(edges), [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9])


def test_evaluation_clipping_is_machine_epsilon_not_sigmoid_clipping():
    result = M.binary_metrics(np.array([1, 0]), np.array([0., 1.]))
    np.testing.assert_allclose(result["logloss"], -np.log(np.finfo(float).eps), rtol=0, atol=1e-13)
    assert result["logloss"] > -np.log(1e-6)


def test_shared_week_multiplicity_gives_case_weighted_ratio():
    y = np.array([0, 1, 1])
    p = np.array([.01, .07, .09])
    groups = np.array([0, 1, 1])
    draws = np.array([[0, 0], [0, 1], [1, 1]])
    row, samples = M.summarize_bin(y, p, np.ones(3, bool), groups, draws, 2)
    np.testing.assert_allclose(samples.observed, [0., 2/3, 1.])
    np.testing.assert_array_equal(samples.n, [2, 3, 4])
    assert row["occupied_weeks"] == 2
    assert row["effective_weeks"] == 9/5
    assert row["thin_week_support"]


def test_empty_resamples_are_excluded_and_counted_without_zero_fill():
    y = np.array([1, 0])
    p = np.array([.05, .15])
    groups = np.array([0, 1])
    draws = np.array([[1, 1], [0, 1], [0, 0]])
    row, samples = M.summarize_bin(y, p, np.array([True, False]), groups, draws, 2)
    assert row["nonempty_resamples"] == row["finite_resamples"] == 2
    assert row["empty_resamples"] == 1
    assert np.isnan(samples.observed.iloc[0])
    assert row["observed_low"] == row["observed_high"] == 1
    assert row["observed_degenerate"] and row["all_one_outcomes"]
    assert not row["display_vertical_range"]


def test_empty_original_and_zero_success_remain_null_and_flagged():
    y, p, group = np.array([1, 0]), np.array([.05, .15]), np.array([0, 1])
    draws = np.array([[1, 1], [1, 1]])
    empty, _ = M.summarize_bin(y, p, np.array([False, False]), group, draws, 2)
    failed, _ = M.summarize_bin(y, p, np.array([True, False]), group, draws, 2)
    assert empty["n"] == 0 and "empty_original_bin" in empty["support_status"]
    assert failed["n"] == 1 and failed["finite_resamples"] == 0
    for row in [empty, failed]:
        assert row["observed_low"] is None and row["predicted_high"] is None
        assert "zero_success" in row["support_status"]


def test_degenerate_zero_outcomes_do_not_produce_eligible_whiskers():
    y, p, group = np.zeros(40), np.full(40, .05), np.repeat([0, 1], 20)
    draws = np.tile([0, 1], (1000, 1))
    row, _ = M.summarize_bin(y, p, np.ones(40, bool), group, draws, 2)
    assert row["all_zero_outcomes"] and row["observed_degenerate"]
    assert not row["display_vertical_range"]


def test_original_paper_table_snapshot_has_exact_final_grid():
    import json
    protocol = json.loads(Path(__file__).with_name("saved_scores_protocol.json").read_text())
    rows = M.parse_main_table(protocol["paper_table_snapshot"])
    assert len(rows) == 12
    assert len({(r["dataset"], r["horizon"]) for r in rows}) == 12
    assert rows[0]["raw"] == "0.1354"
    assert rows[2]["terminal"] == "--"


def test_summary_counts_sparse_column_and_excludes_empty_bins():
    import pandas as pd
    bins = pd.DataFrame(dict(n=[0, 5, 40], sparse=[True, True, False],
                             thin_week_support=[True, True, False], finite_resamples=[0, 600, 1000],
                             display_vertical_range=[False, False, True],
                             observed_degenerate=[False, True, False]))
    result = M.reliability_support_summary(bins)
    assert result["occupied_bins"] == 2 and result["empty_bins"] == 1
    assert result["sparse_occupied_bins"] == result["thin_occupied_bins"] == 1
    assert result["zero_success_bins"] == 1 and result["zero_success_occupied_bins"] == 0
    assert result["minimum_occupied_bin_finite_resamples"] == 600
