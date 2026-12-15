"""Numerical and support controls for saved-score calibration families."""
import sys
from pathlib import Path
import json
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.optimize._numdiff import approx_derivative
from scipy.special import expit

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import calibration_families as cf


def repeated_binary(p, rates, repetitions=100):
    counts = [int(round(repetitions*q)) for q in rates]
    y = np.concatenate([np.r_[np.ones(n), np.zeros(repetitions-n)] for n in counts])
    return y, np.repeat(p, repetitions)


@pytest.mark.parametrize("method", cf.METHODS)
def test_identity_bins_monotone_and_json_roundtrip(method):
    grid = np.linspace(.1, .9, 9)
    y, p = repeated_binary(grid, grid)
    model = cf.fit(y, p, method)
    assert model["status"] == "ok"
    assert np.max(np.abs(cf.predict(model, grid)-grid)) < 2e-6
    assert np.all(np.diff(cf.predict(model, np.linspace(0, 1, 1001))) >= -1e-14)
    saved = json.loads(json.dumps(model, allow_nan=False))
    assert np.array_equal(cf.predict(model, grid), cf.predict(saved, grid))


def test_full_beta_recovers_unequal_shape_and_improves_restricted_family():
    grid = np.linspace(.03, .97, 25)
    truth = expit(2*np.log(grid)-.5*np.log1p(-grid)+.4)
    y, p = repeated_binary(grid, truth, repetitions=2000)
    beta = cf.fit(y, p, "beta_mle_monotone")
    restricted = cf.fit(y, p, "sigmoid_mle_monotone")
    assert beta["status"] == restricted["status"] == "ok"
    assert beta["a"] == pytest.approx(2, abs=.015)
    assert beta["b"] == pytest.approx(.5, abs=.015)
    assert beta["c"] == pytest.approx(.4, abs=.015)
    assert np.max(np.abs(cf.predict(beta, grid)-truth)) < .001
    assert beta["objective"] < restricted["objective"]-.001


def test_isotonic_ties_raw_scores_and_endpoint_interpolation():
    # One bin at .2 has 25% positives, one at .8 has 75%; use all 40 rows.
    y, p = repeated_binary(np.array([.2,.8]), np.array([.25,.75]), 20)
    model = cf.fit(y, p, "isotonic")
    assert model["status"] == "ok"
    assert np.allclose(cf.predict(model, [0,.2,.5,.8,1]), [.25,.25,.5,.75,.75])
    # No epsilon clipping in isotonic fitting: two distinct extreme raw scores.
    y, p = repeated_binary(np.array([0,1e-8]), np.array([.25,.75]), 20)
    model = cf.fit(y, p, "isotonic")
    assert model["unique_scores"] == 2
    assert cf.predict(model, [0,1e-8]).tolist() == [.25,.75]


@pytest.mark.parametrize("method", cf.METHODS)
def test_reversed_labels_allow_constant_boundary_fit(method):
    y = np.r_[np.ones(30), np.zeros(30)]
    p = np.r_[np.full(30,.2), np.full(30,.8)]
    model = cf.fit(y, p, method)
    assert model["status"] == "ok"
    assert model["constant"]
    assert np.allclose(cf.predict(model, [0,.2,.8,1]), .5, atol=1e-9)


@pytest.mark.parametrize("method", cf.METHODS)
def test_constant_score_with_two_classes_is_valid(method):
    model = cf.fit(np.r_[np.zeros(40),np.ones(20)], np.full(60,.3), method)
    assert model["status"] == "ok" and model["constant"]
    assert np.allclose(cf.predict(model, [0,.1,.9,1]), 1/3, atol=1e-12)


@pytest.mark.parametrize("method", cf.METHODS[1:])
@pytest.mark.parametrize("tied", [False, True])
def test_parametric_complete_and_quasi_separation_have_no_finite_mle(method,tied):
    y = np.r_[np.zeros(30),np.ones(30)]
    p = np.r_[np.repeat([.1,.5 if tied else .4],15), np.repeat([.5,.9],15)]
    model = cf.fit(y,p,method)
    assert model["status"] == "separated_no_finite_mle"
    assert cf.predict(model, [.1,.5,.9]) is None


@pytest.mark.parametrize("method", cf.METHODS)
@pytest.mark.parametrize("size,positive", [(0,0),(29,10),(50,0),(50,50)])
def test_support_failures_have_no_raw_fallback(method,size,positive):
    model = cf.fit(np.r_[np.ones(positive),np.zeros(size-positive)], np.full(size,.5), method)
    assert model["status"] == "insufficient_calibration_support"
    assert cf.predict(model,[.1,.8]) is None
    json.dumps(model,allow_nan=False)


@pytest.mark.parametrize("method", cf.METHODS[1:])
def test_parametric_endpoints_are_clipped_finitely(method):
    y,p = repeated_binary(np.array([0,.2,.8,1]),np.array([.1,.3,.7,.9]))
    model = cf.fit(y,p,method)
    assert model["status"] == "ok"
    assert np.isfinite(cf.predict(model,[0,1])).all()
    assert np.allclose(cf.predict(model,[0,1]),cf.predict(model,[cf.EPSILON,1-cf.EPSILON]))


@pytest.mark.parametrize("bad", [[-.1,.5],[.1,1.1],[.1,np.nan],[.1,np.inf],[[.1,.5]]])
def test_invalid_probability_inputs_raise(bad):
    with pytest.raises(ValueError): cf.fit([0,1],bad,"isotonic")
    with pytest.raises(ValueError): cf.predict({"status":"insufficient_calibration_support"},bad)


@pytest.mark.parametrize("bad", [[0,.5],[0,np.nan],[0,2],[[0,1]],[0]])
def test_invalid_labels_raise_without_truncating_or_broadcasting(bad):
    with pytest.raises(ValueError): cf.fit(bad,[.2,.8],"beta_mle_monotone")


def test_stable_logloss_gradient_matches_independent_finite_difference():
    x=np.array([[-2,-1],[0,.1],[1,2],[3,1.]])
    y=np.array([0,1,0,1]);v=np.array([.7,.2,-.5])
    _,gradient=cf._objective(v,x,y)
    numeric=approx_derivative(lambda z:cf._objective(z,x,y)[0],v,method="3-point").ravel()
    assert np.allclose(gradient,numeric,rtol=1e-7,atol=1e-9)
    value,gradient=cf._objective(np.array([1000,1000,-1000]),x,y)
    assert np.isfinite(value) and np.isfinite(gradient).all()


def test_optimizer_success_alone_is_not_accepted(monkeypatch):
    monkeypatch.setattr(cf,"minimize",lambda *a,**kw:SimpleNamespace(x=np.array([100.,100.,100.]),success=True,nit=1,message="claimed convergence"))
    y,p=repeated_binary(np.array([.1,.5,.9]),np.array([.2,.4,.8]))
    model=cf.fit(y,p,"beta_mle_monotone")
    assert model["status"] == "calibration_nonconverged"
    assert cf.predict(model,[.2,.8]) is None
    json.dumps(model,allow_nan=False)


def test_optimizer_error_is_retained_without_prediction(monkeypatch):
    def fail(*args,**kwargs):raise RuntimeError("controlled failure")
    monkeypatch.setattr(cf,"minimize",fail)
    y,p=repeated_binary(np.array([.1,.5,.9]),np.array([.2,.4,.8]))
    model=cf.fit(y,p,"beta_mle_monotone")
    assert model["status"] == "calibration_optimizer_error"
    assert "controlled failure" in model["optimizer_message"]
    assert cf.predict(model,[.2,.8]) is None
    json.dumps(model,allow_nan=False)


def test_nonfinite_optimizer_result_is_serializable_failure(monkeypatch):
    monkeypatch.setattr(cf,"minimize",lambda *a,**kw:SimpleNamespace(x=np.array([np.nan,0.,0.]),success=False,nit=1,message="nonfinite"))
    y,p=repeated_binary(np.array([.1,.5,.9]),np.array([.2,.4,.8]))
    model=cf.fit(y,p,"beta_mle_monotone")
    assert model["status"] == "calibration_nonconverged"
    assert cf.predict(model,[.2,.8]) is None
    json.dumps(model,allow_nan=False)


@pytest.mark.parametrize("method",cf.METHODS)
def test_row_order_does_not_change_predictions(method):
    y,p=repeated_binary(np.array([.1,.3,.6,.9]),np.array([.2,.4,.5,.8]))
    order=np.random.default_rng(19).permutation(len(y))
    a,b=cf.fit(y,p,method),cf.fit(y[order],p[order],method)
    assert a["status"] == b["status"] == "ok"
    assert np.allclose(cf.predict(a,np.linspace(0,1,101)),cf.predict(b,np.linspace(0,1,101)),rtol=0,atol=1e-7)
