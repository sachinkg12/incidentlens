"""Adversarial guards for score semantics and fitting isolation."""
from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import incidentlens_robustness as r

CAL = dict(C=1, max_iter=2000, min_cases=30)


def test_margins_are_not_native_probabilities():
    y = np.array([0, 0, 1, 1])
    result = r.ranking_metrics(y, np.array([-20., -10., 10., 20.]))
    assert result['auroc'] == 1 and result['brier'] is None
    assert result['mean_probability'] is None


def test_svm_calibration_requires_training_scale():
    np.testing.assert_allclose(r.calibration_input([10, 12, 14], 'linear_svm', 12, 2), [-1, 0, 1])
    with pytest.raises(ValueError):
        r.calibration_input([1, 2], 'linear_svm', 0, 0)


def test_rf_logit_is_finite_at_probability_boundaries():
    z = r.calibration_input([0., .5, 1.], 'rf')
    assert np.isfinite(z).all() and z[0] < 0 and z[1] == 0 and z[2] > 0


def test_calibration_test_perturbation_cannot_change_fitted_map():
    z = np.linspace(-3, 3, 60); y = (z > 0).astype(int)
    p, m = r.calibrate(y, z, [-1, 0, 1], CAL)
    _, attacked = r.calibrate(y, z, [-1e8, 1e8], CAL)
    assert m == attacked and m['status'] == 'ok'
    assert np.all(np.diff(p) > 0)


def test_single_class_or_small_calibration_fails_without_fallback():
    for y in [np.zeros(60, dtype=int), np.array([0, 1] * 14)]:
        p, m = r.calibrate(y, np.arange(len(y)), [1, 2], CAL)
        assert p is None and m['status'] == 'insufficient_calibration_support'


def test_inverted_map_rejected():
    z = np.linspace(-3, 3, 60); y = (z < 0).astype(int)
    p, m = r.calibrate(y, z, [0, 1], CAL)
    assert p is None and m['status'] == 'nonpositive_calibration_slope'


@pytest.mark.parametrize('family', ['rf', 'linear_svm'])
def test_fit_does_not_update_scaling_on_future_inputs(family):
    x = np.c_[np.linspace(-2, 2, 60), np.arange(60)]; y = (x[:, 0] > 0).astype(int)
    params = dict(n_estimators=10, min_samples_leaf=2, random_state=42, n_jobs=1) if family == 'rf' else dict(C=1, dual='auto', max_iter=20000, random_state=42)
    score, meta = r.fit_family(family, x, y, params)
    before = score(x[:3]); score(np.full((5, 2), 1e8)); after = score(x[:3])
    np.testing.assert_array_equal(before, after)
    assert meta['status'] == 'ok'
    if family == 'linear_svm':
        np.testing.assert_allclose(meta['scaler']['mean'], x.mean(axis=0))
        assert meta['scaler']['n_samples_seen'] == len(x)


def test_rank_metrics_reject_unknown_y_instead_of_imputing_zero():
    with pytest.raises((ValueError, TypeError)):
        r.ranking_metrics([0, None, 1], [0., .5, 1.])
