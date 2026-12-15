"""Post-hoc calibrator falsification using immutable saved scores, never base fits."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize
from scipy.special import expit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'configs/incidentlens_calibration_controls_20261117.json'
RULES = ['trace_complete', 'terminal_observed', 'horizon_witness']


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def tree_hashes(roots):
    return {str(p.relative_to(ROOT)): digest(p) for root in roots
            for p in sorted((ROOT / root).rglob('*')) if p.is_file()}


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + '\n')


def input_z(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def separated(y, z):
    """Finite 1D logistic MLE absent with strict complete/quasi separation."""
    neg, pos = z[y == 0], z[y == 1]
    return bool(np.ptp(z) > 0 and
                (neg.max() <= pos.min() or pos.max() <= neg.min()))


def fit_map(y, z, recipe, family='gb'):
    y, z = np.asarray(y, int), np.asarray(z, float)
    m = dict(n_cal=len(y), positive_cal=int(y.sum()), slope=None, intercept=None)
    if recipe == 'intercept_only' and family == 'linear_svm':
        return dict(m, status='not_applicable_svm_no_native_probability')
    if recipe == 'pool_constant':
        return dict(m, status='ok' if len(y) else 'empty_calibration_pool',
                    constant=float(y.mean()) if len(y) else None)
    if len(y) < 30 or len(np.unique(y)) < 2:
        return dict(m, status='insufficient_calibration_support')
    if not np.isfinite(z).all():
        return dict(m, status='nonfinite_input')
    if recipe == 'intercept_only':
        b = brentq(lambda b: float(expit(z + b).mean() - y.mean()),
                   -float(np.max(np.abs(z))) - 40, float(np.max(np.abs(z))) + 40,
                   xtol=1e-12)
        return dict(m, status='ok', slope=1., intercept=float(b),
                    gradient_max=float(abs((expit(z + b) - y).mean())))
    if recipe == 'unpenalized':
        if separated(y, z):
            return dict(m, status='separated_no_finite_mle')
        center, scale = float(z.mean()), float(z.std())
        if scale == 0:
            return dict(m, status='constant_calibration_score')
        t = (z - center) / scale
        def fun(v):
            eta = v[0] * t + v[1]
            residual = expit(eta) - y
            return float(np.mean(np.logaddexp(0, eta) - y * eta)), np.array([
                np.mean(residual * t), np.mean(residual)])
        start = np.array([0., np.log(y.mean() / (1 - y.mean()))])
        opt = minimize(fun, start, jac=True, method='BFGS',
                       options={'gtol': 1e-9, 'maxiter': 2000})
        gradient = float(np.max(np.abs(fun(opt.x)[1])))
        a = float(opt.x[0] / scale)
        b = float(opt.x[1] - a * center)
        status = ('calibration_nonconverged' if not np.isfinite(opt.x).all() or gradient > 1e-7
                  else 'nonpositive_calibration_slope' if a <= 0 else 'ok')
        return dict(m, status=status, slope=a, intercept=b, gradient_max=gradient,
                    optimizer_success=bool(opt.success), optimizer_message=str(opt.message),
                    optimizer_iterations=int(opt.nit), fit_center=center, fit_scale=scale)
    if recipe == 'refit_c1':
        with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=1):
            warnings.simplefilter('always', ConvergenceWarning)
            fit = LogisticRegression(C=1, max_iter=2000).fit(z[:, None], y)
        a, b = float(fit.coef_[0, 0]), float(fit.intercept_[0])
        status = ('calibration_nonconverged' if any(issubclass(w.category, ConvergenceWarning) for w in caught)
                  else 'nonpositive_calibration_slope' if a <= 0 else 'ok')
        return dict(m, status=status, slope=a, intercept=b)
    raise ValueError(recipe)


def probabilities(m, z):
    if m['status'] != 'ok':
        return None
    if 'constant' in m:
        return np.full(len(z), m['constant'])
    return expit(m['slope'] * z + m['intercept'])


def metrics(y, p):
    return dict(n_test=len(y), brier=float(np.mean((p-y)**2)),
                logloss=float(log_loss(y, p, labels=[0, 1])),
                mean_probability=float(p.mean()), prevalence=float(y.mean()))


def unknown_bounds(n, u, delta):
    if n + u == 0:
        raise ValueError('empty eligible population')
    return (n * delta - u) / (n + u), (n * delta + u) / (n + u)


def source_paths(ds, family, fold, horizon):
    ext = ds == 'external_helpdesk'
    base = ROOT / ('outputs/incidentlens_external_helpdesk_20261117' if ext else 'outputs/incidentlens_horizon_20261117')
    run = base if family == 'gb' else ROOT / ('outputs/incidentlens_external_robustness_20261117' if ext else 'outputs/incidentlens_robustness_20261117')
    key = f'{ds}_{fold}_h{horizon}_' + ('horizon_witness_dynamic' if family == 'gb' else family)
    bkey = f'{ds}_{fold}_h{horizon}_horizon_witness_dynamic'
    return base, run, key, bkey


def load_setting(ds, family, fold, horizon):
    base, run, key, bkey = source_paths(ds, family, fold, horizon)
    read = lambda p: pd.read_csv(p, dtype={'incident_id': str}).set_index('incident_id')
    pred = read(run / 'predictions' / f'{key}.csv.gz')
    cal = pd.read_csv(run / 'predictions' / f'{key}_calibration.csv.gz', dtype={'incident_id': str})
    meta = json.loads((run / 'predictions' / f'{key}.meta.json').read_text())
    bm = json.loads((base / 'predictions' / f'{bkey}.meta.json').read_text())
    cases = read(base / f'{ds}_h{horizon}_cases.csv.gz')
    for col in ['first_observed_at', 'deadline_at', 'label_available_at']:
        cases[col] = pd.to_datetime(cases[col])
    assert np.array_equal(cases.loc[pred.index, 'y'].to_numpy(int), pred.y.to_numpy(int))
    if family == 'gb':
        pred['z'] = input_z(pred.p)
        cal['z'] = input_z(cal.p)
    return pred, cal, meta, bm, cases


def run(out, config):
    rows, contrasts, bounds, concentration, test_delete, lag, cal_delete = ([] for _ in range(7))
    pred_dir = out / 'predictions'
    pred_dir.mkdir()
    for ds in config['datasets']:
        for horizon in config['horizons']:
            for fold in config['folds']:
                for family in config['families']:
                    common = dict(dataset=ds, horizon=horizon, fold=fold, family=family)
                    pred, cal, meta, bm, cases = load_setting(ds, family, fold, horizon)
                    y, z = pred.y.to_numpy(int), pred.z.to_numpy(float)
                    known = cases.loc[pred.index]
                    test = cases[cases.eligible & cases.first_observed_at.ge(pd.Timestamp(bm['calibration_end']))
                                 & cases.first_observed_at.lt(pd.Timestamp(bm['test_stop']))]
                    assert set(test[test.y.notna()].index) == set(pred.index)
                    u = int(test.y.isna().sum())
                    weeks = known.first_observed_at.dt.to_period('W').astype(str)
                    counts = weeks.value_counts()
                    concentration.append(dict(**common, n_test=len(y), unknown=u,
                                              occupied_weeks=len(counts), max_week_fraction=float(counts.max()/len(y)),
                                              effective_weeks=float(len(y)**2/(counts**2).sum())))
                    ps, statuses = {}, {}
                    saved = pred[['y', 'z']].copy()
                    for rule in RULES:
                        c = cal[cal.rule.eq(rule)]
                        assert list(c.incident_id) == meta['calibration'][rule]['ids']
                        assert np.array_equal(c.y.to_numpy(int), cases.loc[c.incident_id, 'y'].to_numpy(int))
                        for recipe in config['recipes']:
                            if recipe == 'existing_c1':
                                orig = meta['calibration'][rule]
                                m = dict(n_cal=len(c), positive_cal=int(c.y.sum()),
                                         status=orig['status'], slope=orig.get('slope'), intercept=orig.get('intercept'))
                            else:
                                m = fit_map(c.y.to_numpy(int), c.z.to_numpy(float), recipe, family)
                            col = f'{recipe}__{rule}'
                            p = probabilities(m, z)
                            if recipe == 'existing_c1' and p is not None:
                                assert np.allclose(p, pred[f'p_cal_{rule}'], atol=2e-14, rtol=2e-14)
                            statuses[col] = m['status']
                            row = dict(**common, rule=rule, recipe=recipe, **m)
                            if p is not None:
                                ps[col] = p
                                saved[col] = p
                                row.update(metrics(y, p))
                            rows.append(row)
                        if family == 'gb':
                            pos = c[c.y.eq(1)]
                            ccase = cases.loc[pos.incident_id]
                            hours = (ccase.label_available_at - ccase.deadline_at).dt.total_seconds()/3600
                            lag.append(dict(**common, rule=rule, positive_cal=len(pos),
                                            median_lag_hours=float(hours.median()) if len(hours) else None,
                                            p90_lag_hours=float(hours.quantile(.9)) if len(hours) else None,
                                            lag_le6=int(hours.le(6).sum()), lag_6to24=int((hours.gt(6)&hours.le(24)).sum()),
                                            lag_gt24=int(hours.gt(24).sum())))
                    for recipe, col in [('training_prior', 'prior'), ('raw', 'p' if family == 'gb' else 'p_raw')]:
                        row = dict(**common, rule='none', recipe=recipe, status='ok' if col in pred else 'not_applicable_svm_no_native_probability')
                        if col in pred:
                            ps[recipe] = pred[col].to_numpy(float)
                            saved[recipe] = ps[recipe]
                            row.update(metrics(y, ps[recipe]))
                        rows.append(row)
                    for recipe in config['recipes']:
                        a = f'{recipe}__horizon_witness'
                        for reference in ['terminal_observed', 'trace_complete', 'raw', 'training_prior']:
                            b = f'{recipe}__{reference}' if reference in RULES else reference
                            row = dict(**common, recipe=recipe, reference=reference,
                                       witness_status=statuses[a], reference_status=statuses.get(b, 'ok' if b in ps else 'not_applicable_svm_no_native_probability'))
                            if a in ps and b in ps:
                                delta = (ps[a]-y)**2 - (ps[b]-y)**2
                                row.update(delta_brier=float(delta.mean()), status='ok')
                                low, high = unknown_bounds(len(y), u, float(delta.mean()))
                                bounds.append(dict(**row, n_known=len(y), n_unknown=u, low=low, high=high))
                                if reference == 'terminal_observed':
                                    grouped = pd.DataFrame({'week': weeks.to_numpy(), 'delta': delta}).groupby('week').delta.agg(['sum', 'count'])
                                    for week, g in grouped.iterrows():
                                        if len(y) > g['count']:
                                            test_delete.append(dict(**common, recipe=recipe, removed_week=week,
                                                                    removed_n=int(g['count']), delta_brier=float((delta.sum()-g['sum'])/(len(y)-g['count']))))
                            else:
                                row['status'] = 'unsupported_comparison'
                            contrasts.append(row)
                    saved.to_csv(pred_dir / f'{ds}_{fold}_h{horizon}_{family}.csv.gz', compression='gzip')
                    if family == 'gb' and fold == 'f70':
                        witness = cal[cal.rule.eq('horizon_witness')]
                        cw = cases.loc[witness.incident_id].first_observed_at.dt.to_period('W').astype(str)
                        for week in sorted(cw.unique()):
                            deleted = set(cw.index[cw.eq(week)])
                            pp, mm = {}, {}
                            for rule in ['terminal_observed', 'horizon_witness']:
                                c = cal[cal.rule.eq(rule)&~cal.incident_id.isin(deleted)]
                                m = fit_map(c.y.to_numpy(int), c.z.to_numpy(float), 'refit_c1')
                                mm[rule] = m
                                pp[rule] = probabilities(m, z)
                            row = dict(**common, removed_week=week,
                                       terminal_status=mm['terminal_observed']['status'], witness_status=mm['horizon_witness']['status'],
                                       terminal_n=mm['terminal_observed']['n_cal'], witness_n=mm['horizon_witness']['n_cal'])
                            for rule, short in [('terminal_observed', 'terminal'), ('horizon_witness', 'witness')]:
                                row[f'{short}_slope'] = mm[rule].get('slope')
                                row[f'{short}_intercept'] = mm[rule].get('intercept')
                            if all(p is not None for p in pp.values()):
                                row['delta_brier'] = float(np.mean((pp['horizon_witness']-y)**2-(pp['terminal_observed']-y)**2))
                            cal_delete.append(row)
                    print(ds, horizon, fold, family, 'complete', flush=True)
    data = dict(metrics=rows, contrasts=contrasts, unknown_bounds=bounds, week_concentration=concentration,
                leave_one_test_week=test_delete, witness_lag=lag, leave_one_calibration_week=cal_delete)
    for name, records in data.items():
        pd.DataFrame(records).to_csv(out / f'{name}.csv', index=False)
    return {name: len(records) for name, records in data.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', default='outputs/incidentlens_calibration_controls_20261117')
    args = parser.parse_args()
    out = ROOT / args.out
    if out.exists():
        raise ValueError('Immutable run directory already exists; choose a new path')
    config = json.loads(CONFIG.read_text())
    before = tree_hashes(config['preservation_roots'])
    out.mkdir(parents=True)
    manifest = dict(protocol=config, protocol_sha256=digest(CONFIG), immutable_input_tree=before,
                    source_sha256=digest(__file__), python=platform.python_version(),
                    verifier_sha256=digest(ROOT / 'scripts/verify_incidentlens_calibration_controls.py'),
                    test_sha256=digest(ROOT / 'tests/test_incidentlens_calibration_controls.py'))
    write_json(out / 'manifest.json', manifest)
    write_json(out / 'STARTED.json', {'manifest_sha256': digest(out / 'manifest.json')})
    counts = run(out, config)
    assert before == tree_hashes(config['preservation_roots']), 'Prior runs changed during execution'
    write_json(out / 'COMPLETE.json', dict(counts=counts, prior_runs_unchanged=True))


if __name__ == '__main__':
    main()
