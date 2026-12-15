"""Monotone calibration fits on saved probabilities, without classifier fitting.

The beta family is ``sigmoid(a*log(p) - b*log(1-p) + c)`` with ``a,b >= 0``.
The unpenalized sigmoid control restricts ``a == b >= 0``. Isotonic regression
uses raw probabilities, with an explicitly increasing direction. Constant fits
are valid for all three families; unsupported fits have no prediction fallback.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.isotonic import IsotonicRegression

METHODS = ("isotonic", "beta_mle_monotone", "sigmoid_mle_monotone")
EPSILON = 1e-6
MIN_CASES = 30
MAX_ITERATIONS = 2000
KKT_TOLERANCE = 1e-7


def _probabilities(p):
    x = np.asarray(p, dtype=float)
    if x.ndim != 1 or not np.isfinite(x).all() or ((x < 0) | (x > 1)).any():
        raise ValueError("Probabilities must be a finite one-dimensional vector in [0,1]")
    return x


def _labels(y, size):
    x = np.asarray(y, dtype=float)
    if x.ndim != 1 or len(x) != size or not np.isfinite(x).all() or not np.isin(x, [0, 1]).all():
        raise ValueError("Labels must be a matching one-dimensional binary vector")
    return x.astype(int)


def _features(p, method):
    clipped = np.clip(p, EPSILON, 1 - EPSILON)
    if method == "beta_mle_monotone":
        return np.column_stack([np.log(clipped), -np.log1p(-clipped)])
    return (np.log(clipped) - np.log1p(-clipped))[:, None]


def _objective(v, x, y):
    eta = x @ v[:-1] + v[-1]
    residual = expit(eta) - y
    return float(np.mean(np.logaddexp(0, eta) - y * eta)), np.r_[x.T @ residual / len(y), residual.mean()]


def _projected_gradient(v, gradient):
    # At a nonnegative slope's lower bound, a positive derivative satisfies KKT.
    result = np.asarray(gradient, float).copy()
    for j in range(len(v) - 1):
        if v[j] == 0 and result[j] > 0:
            result[j] = 0
    return result


def _constant(model, prior):
    c = float(np.log(prior) - np.log1p(-prior))
    return dict(model, status="ok", a=0., b=0., c=c, constant=True,
                boundary_coefficients=["a", "b"], objective_name="mean_binary_log_loss",
                objective=float(-prior*np.log(prior) - (1-prior)*np.log1p(-prior)),
                kkt_max=0., optimizer_success=True, optimizer_iterations=0,
                optimizer_message="All transformed calibration scores are identical")


def fit(y, p, method):
    """Fit one declared method using calibration labels/scores only.

    Returned dictionaries are JSON serializable. A finite convex optimum is
    accepted by its projected gradient (KKT tolerance), rather than trusting an
    optimizer's success flag alone. Positive-order complete/quasi separation
    has no finite parametric MLE and is retained as an explicit failure.
    """
    if method not in METHODS:
        raise ValueError(f"Unknown calibration method: {method}")
    p = _probabilities(p)
    y = _labels(y, len(p))
    model = dict(method=method, n_cal=len(y), positive_cal=int(y.sum()),
                 epsilon=EPSILON, min_cases=MIN_CASES, a=None, b=None, c=None,
                 constant=None, status="insufficient_calibration_support")
    if len(y) < MIN_CASES or len(np.unique(y)) < 2:
        return model
    if method == "isotonic":
        iso = IsotonicRegression(increasing=True, out_of_bounds="clip", y_min=0., y_max=1.)
        iso.fit(p, y)
        fitted = iso.predict(p)
        return dict(model, status="ok", increasing=True, out_of_bounds="clip",
                    input_transform="raw_probability", x_knots=iso.X_thresholds_.tolist(),
                    y_knots=iso.y_thresholds_.tolist(), constant=bool(np.ptp(fitted) == 0),
                    objective_name="mean_squared_error", objective=float(np.mean((fitted-y)**2)),
                    unique_scores=int(len(np.unique(p))))
    x = _features(p, method)
    if np.ptp(x[:, 0]) == 0:
        return _constant(model, float(y.mean()))
    # A nonconstant monotone beta/sigmoid score is strictly ordered in p.
    # Thus an unbounded separating direction exists iff the class ranges do
    # not overlap, allowing equality for a quasi-separated tied score.
    clipped = np.clip(p, EPSILON, 1-EPSILON)
    if clipped[y == 0].max() <= clipped[y == 1].min():
        return dict(model, status="separated_no_finite_mle", input_transform="clipped_log_basis")
    center, scale = x.mean(axis=0), x.std(axis=0)
    assert np.all(scale > 0)
    standardized = (x-center)/scale
    start = np.r_[np.zeros(x.shape[1]), np.log(y.mean())-np.log1p(-y.mean())]
    try:
        result = minimize(_objective, start, args=(standardized, y), jac=True,
                          method="L-BFGS-B", bounds=[(0., None)]*x.shape[1]+[(None, None)],
                          options={"maxiter": MAX_ITERATIONS, "gtol": 1e-10,
                                   "ftol": 1e-15, "maxls": 50})
    except (ValueError, FloatingPointError, RuntimeError) as error:
        return dict(model, status="calibration_optimizer_error", optimizer_message=str(error))
    v = np.asarray(result.x, float)
    common = dict(input_transform="clipped_log_basis", fit_center=center.tolist(),
                  fit_scale=scale.tolist(), optimizer_success=bool(result.success),
                  optimizer_iterations=int(result.nit), optimizer_message=str(result.message),
                  optimizer="L-BFGS-B", max_iterations=MAX_ITERATIONS,
                  kkt_tolerance=KKT_TOLERANCE, objective_name="mean_binary_log_loss")
    if not np.isfinite(v).all():
        return dict(model, **common, status="calibration_nonconverged", kkt_max=None)
    with np.errstate(over="ignore", invalid="ignore"):
        objective, gradient = _objective(v, standardized, y)
    if not np.isfinite(objective) or not np.isfinite(gradient).all():
        return dict(model, **common, status="calibration_nonconverged",
                    objective=None, kkt_max=None, standardized_coefficients=v.tolist())
    projected = _projected_gradient(v, gradient)
    kkt = float(np.max(np.abs(projected)))
    common.update(objective=objective if np.isfinite(objective) else None,
                  kkt_max=kkt if np.isfinite(kkt) else None,
                  standardized_coefficients=v.tolist(), gradient=gradient.tolist())
    if not np.isfinite(kkt) or kkt > KKT_TOLERANCE:
        return dict(model, **common, status="calibration_nonconverged")
    coef = v[:-1]/scale
    c = float(v[-1]-np.dot(coef, center))
    a, b = (float(coef[0]), float(coef[1])) if len(coef) == 2 else (float(coef[0]), float(coef[0]))
    boundary = [name for name, val in [("a", a), ("b", b)] if val == 0]
    return dict(model, **common, status="ok", a=a, b=b, c=c,
                constant=bool(a == b == 0), boundary_coefficients=boundary)


def predict(model, p):
    """Apply a saved map; returns None for unsupported/failed fitting status."""
    p = _probabilities(p)
    if model["status"] != "ok":
        return None
    if model["method"] == "isotonic":
        return np.interp(p, np.asarray(model["x_knots"]), np.asarray(model["y_knots"]))
    if model["method"] not in METHODS:
        raise ValueError("Unknown saved calibration method")
    p = np.clip(p, model["epsilon"], 1-model["epsilon"])
    return expit(model["a"]*np.log(p) - model["b"]*np.log1p(-p) + model["c"])
