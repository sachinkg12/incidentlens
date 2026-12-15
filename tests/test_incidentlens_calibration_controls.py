"""Focused mathematical controls: scale dependence, support, ordering and bounds."""
import sys
from pathlib import Path

import numpy as np
import pytest
import pandas as pd
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from incidentlens_calibration_controls import fit_map, probabilities, separated, unknown_bounds
from verify_incidentlens_calibration_controls import check_c1_record


def fixture_scores():
    z = np.tile(np.linspace(-2, 2, 50), 4)
    # Every score occurs in both classes; finite positive logistic optimum.
    y = np.concatenate([np.zeros(50), np.ones(50), np.arange(50) >= 20, np.arange(50) >= 30]).astype(int)
    return y, z


def test_unpenalized_is_affine_score_invariant_and_stationary():
    y, z = fixture_scores()
    first = fit_map(y, z, 'unpenalized')
    changed = fit_map(y, 13*z+27, 'unpenalized')
    assert first['status'] == changed['status'] == 'ok'
    assert np.allclose(probabilities(first, z), probabilities(changed, 13*z+27), atol=1e-8)
    residual = probabilities(first, z)-y
    assert abs(residual.mean()) < 1e-7
    assert abs((residual*z).mean()) < 1e-7


def test_intercept_only_preserves_raw_odds_ratio_and_matches_calibration_mean():
    y, z = fixture_scores()
    m = fit_map(y, z, 'intercept_only')
    p = probabilities(m, z)
    assert m['slope'] == 1
    assert abs(p.mean()-y.mean()) < 1e-10
    assert np.allclose(np.log(p/(1-p))-z, m['intercept'])


def test_complete_and_quasi_separation_are_not_finite_maps():
    y = np.repeat([0, 1], 30)
    assert separated(y, np.r_[np.zeros(30), np.ones(30)])
    z = np.r_[np.zeros(20), np.ones(10), np.ones(10), np.full(20, 2.)]
    assert fit_map(y, z, 'unpenalized')['status'] == 'separated_no_finite_mle'
    assert not separated(y, np.ones(60))


def test_no_fallback_for_small_or_singleclass_sigmoid_but_constants_explicit():
    y, z = fixture_scores()
    assert fit_map(y[:29], z[:29], 'intercept_only')['status'] == 'insufficient_calibration_support'
    assert fit_map(np.ones(50), z[:50], 'unpenalized')['status'] == 'insufficient_calibration_support'
    m = fit_map(np.ones(50), z[:50], 'pool_constant')
    assert np.array_equal(probabilities(m, z), np.ones(len(z)))
    assert fit_map([], [], 'pool_constant')['status'] == 'empty_calibration_pool'
    assert fit_map(y, z, 'intercept_only', 'linear_svm')['status'].startswith('not_applicable')


def test_negative_slope_rejected_without_reversing_ranking():
    y, z = fixture_scores()
    m = fit_map(1-y, z, 'unpenalized')
    assert m['status'] == 'nonpositive_calibration_slope'
    assert probabilities(m, z) is None


def test_unknown_bounds_include_extreme_missing_case_contrasts():
    lo, hi = unknown_bounds(100, 2, -.04)
    assert lo == pytest.approx((-4-2)/102)
    assert hi == pytest.approx((-4+2)/102)
    assert unknown_bounds(100, 0, -.04) == (-.04, -.04)
    with pytest.raises(ValueError):
        unknown_bounds(0, 0, 0)


@pytest.mark.parametrize('forged_status',['insufficient_calibration_support','calibration_nonconverged','arbitrary_failure'])
def test_deleted_week_verifier_rejects_forged_failure_status(forged_status):
    y,z = fixture_scores()
    c = pd.DataFrame({'y':y,'z':z})
    m = fit_map(y,z,'refit_c1')
    record = dict(terminal_n=len(y),terminal_status=m['status'],terminal_slope=m['slope'],terminal_intercept=m['intercept'])
    assert check_c1_record(c,z,record,'terminal') is not None
    record['terminal_status'] = forged_status
    with pytest.raises(AssertionError):
        check_c1_record(c,z,record,'terminal')
