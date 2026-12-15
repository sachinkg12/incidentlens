"""Independently reconstruct priors with scalar concave-likelihood optimization."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import platform
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
import scipy
from scipy.optimize import brentq
from scipy.special import expit
from scipy.stats import ks_2samp
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ['raw', 'terminal', 'witness', 'terminal_corrected_em',
            'terminal_corrected_known_reference_prior', 'terminal_corrected_oracle_test_prior']
GOOD = {'ok', 'ok_boundary'}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def scalar_optimum(q, source_prior, epsilon):
    """Derivative root of the mixture log likelihood; not the driver's EM."""
    q = np.clip(np.asarray(q, float), epsilon, 1-epsilon)
    positive, negative = q/source_prior, (1-q)/(1-source_prior)
    def derivative(pi):
        return float(np.mean((positive-negative)/(pi*positive+(1-pi)*negative)))
    if derivative(epsilon) <= 0:
        return epsilon
    if derivative(1-epsilon) >= 0:
        return 1-epsilon
    return brentq(derivative, epsilon, 1-epsilon, xtol=1e-14)


def adjusted(q, source, target, epsilon):
    p = np.clip(np.asarray(q, float), epsilon, 1-epsilon)
    target = np.clip(target, epsilon, 1-epsilon)
    a, b = p*target/source, (1-p)*(1-target)/(1-source)
    return a/(a+b)


def check_grid(frame, columns, expected):
    rows = list(frame[columns].itertuples(index=False, name=None))
    assert len(rows) == len(set(rows)), 'Duplicate result keys'
    assert set(rows) == set(expected), 'Incomplete or mislabeled result grid'


def check_number(a, b, atol=2e-12):
    if b is None:
        assert pd.isna(a)
    else:
        np.testing.assert_allclose(a, b, rtol=2e-10, atol=atol, equal_nan=True)


def verify(out):
    out = Path(out).resolve()
    m = json.loads((out/'manifest.json').read_text())
    p = m['protocol']
    protocol_path = ROOT/m['protocol_path']
    assert json.loads(protocol_path.read_text()) == p
    assert digest(protocol_path) == m['protocol_sha256']
    expected_sources = {m['protocol_path'], 'scripts/incidentlens_prior_shift.py', 'scripts/verify_incidentlens_prior_shift.py',
                        'scripts/incidentlens_calibration_controls.py', 'tests/test_incidentlens_prior_shift.py'}
    assert set(m['source_hashes']) == expected_sources
    for name, sha in m['source_hashes'].items():
        assert digest(ROOT/name) == sha, name
        assert digest(out/'frozen_sources'/Path(name).name) == sha, name
    actual_runtime = dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                          scipy=scipy.__version__, sklearn=sklearn.__version__)
    assert m['runtime'] == actual_runtime
    assert json.loads((out/'STARTED.json').read_text())['manifest_sha256'] == digest(out/'manifest.json')
    hashes = json.loads((out/'result_hashes.json').read_text())
    for name, sha in hashes.items():
        assert digest(out/name) == sha, name
    complete = json.loads((out/'COMPLETE.json').read_text())
    assert complete['result_hashes_sha256'] == digest(out/'result_hashes.json')
    contexts = pd.read_csv(out/'contexts.csv'); metrics = pd.read_csv(out/'metrics.csv')
    contrasts = pd.read_csv(out/'contrasts.csv'); checks = pd.read_csv(out/'conditional_score_checks.csv')
    for frame in [contexts, metrics, contrasts, checks]:
        for row in frame.itertuples(index=False):
            assert row.key == f'{row.dataset}_{row.fold}_h{row.horizon}', 'Context key/coordinate mismatch'
    keys = list(itertools.product(p['datasets'], p['horizons'], p['folds']))
    check_grid(contexts, ['dataset', 'horizon', 'fold'], keys)
    check_grid(metrics, ['dataset', 'horizon', 'fold', 'variant'], [(*k, v) for k in keys for v in VARIANTS])
    check_grid(contrasts, ['dataset', 'horizon', 'fold', 'variant', 'reference'],
               [(*k, v, r) for k in keys for v in ['raw', *VARIANTS[3:]] for r in ['terminal', 'witness']])
    check_grid(checks, ['dataset', 'horizon', 'fold', 'label'], [(*k, y) for k in keys for y in [0, 1]])
    expected_inputs = set(); max_prior_discrepancy = 0.; verified_metrics = 0
    expected_files = {'manifest.json', 'STARTED.json', 'input_hashes.json', 'metrics.csv', 'contexts.csv',
                      'contrasts.csv', 'conditional_score_checks.csv'} | {
        f'frozen_sources/{Path(name).name}' for name in expected_sources}
    eps, tol = p['em']['epsilon'], p['em']['tolerance']
    for dataset, horizon, fold in keys:
        key = f'{dataset}_{fold}_h{horizon}'
        root = ROOT/'outputs'/('incidentlens_external_helpdesk_20261117' if dataset == 'external_helpdesk' else 'incidentlens_horizon_20261117')
        prefix = root/'predictions'/f'{key}_horizon_witness_dynamic'
        paths = [Path(str(prefix)+s) for s in ['.csv.gz', '_calibration.csv.gz', '.meta.json']] + [root/f'{dataset}_h{horizon}_cases.csv.gz']
        expected_inputs |= {str(path.relative_to(ROOT)) for path in paths}
        original = pd.read_csv(paths[0], dtype={'incident_id': str}).set_index('incident_id')
        cal = pd.read_csv(paths[1], dtype={'incident_id': str})
        meta = json.loads(paths[2].read_text())
        cases = pd.read_csv(paths[3], dtype={'incident_id': str}).set_index('incident_id')
        for name in ['first_observed_at', 'deadline_at', 'label_available_at']:
            cases[name] = pd.to_datetime(cases[name])
        test = pd.read_csv(out/'predictions'/f'{key}.csv.gz', dtype={'incident_id': str})
        reference = pd.read_csv(out/'references'/f'{key}.csv.gz', dtype={'incident_id': str})
        expected_files |= {f'predictions/{key}.csv.gz', f'references/{key}.csv.gz'}
        assert original.index.is_unique and test.incident_id.is_unique
        assert test.incident_id.tolist() == original.index.tolist()
        np.testing.assert_array_equal(test.y, original.y)
        np.testing.assert_array_equal(original.y, cases.loc[original.index, 'y'])
        cx = contexts[contexts.key.eq(key)].iloc[0]
        source = cal[cal.rule.eq('terminal_observed')]
        known = cal[cal.rule.eq('horizon_witness')]
        assert source.incident_id.is_unique and known.incident_id.is_unique
        assert reference.incident_id.tolist() == known.incident_id.tolist()
        np.testing.assert_array_equal(reference.diagnostic_y, known.y)
        np.testing.assert_array_equal(reference.in_terminal, reference.incident_id.isin(source.incident_id))
        np.testing.assert_allclose(reference.raw.to_numpy(float), known.p.to_numpy(float), atol=1e-15)
        assert set(source.incident_id) <= set(known.incident_id)
        cutoff = pd.Timestamp(meta['calibration_end'])
        for pool, rule in [(source, 'terminal_observed'), (known, 'horizon_witness')]:
            assert pool.incident_id.tolist() == meta['calibration'][rule]['ids']
            c = cases.loc[pool.incident_id]
            assert c.eligible.all() and c.deadline_at.lt(cutoff).all() and c.label_available_at.lt(cutoff).all()
            assert c.first_observed_at.ge(pd.Timestamp(meta['train_cut'])).all()
            np.testing.assert_array_equal(pool.y, c.y)
        sp, rp, tp = (float(source.y.mean()) if len(source) else None,
                      float(known.y.mean()) if len(known) else None, float(original.y.mean()))
        assert cx.n_source == len(source) and cx.n_reference == len(known) and cx.source_positives == int(source.y.sum())
        check_number(cx.source_prior, sp); check_number(cx.known_reference_prior, rp); check_number(cx.oracle_test_prior, tp)
        values, statuses = {'raw': original.p.to_numpy(float)}, {'raw': 'ok'}
        for rule, variant in [('terminal_observed', 'terminal'), ('horizon_witness', 'witness')]:
            saved = meta['calibration'][rule]
            pool = cal[cal.rule.eq(rule)]
            assert getattr(cx, 'source_status' if rule == 'terminal_observed' else 'witness_status') == saved['status']
            prefix_name = 'source' if rule == 'terminal_observed' else 'witness'
            check_number(getattr(cx, prefix_name+'_slope'), saved.get('slope'))
            check_number(getattr(cx, prefix_name+'_intercept'), saved.get('intercept'))
            statuses[variant] = saved['status']
            if len(pool) < 30 or pool.y.nunique() < 2:
                assert saved['status'] == 'insufficient_calibration_support'
            else:
                z = np.log(np.clip(pool.p.to_numpy(float), 1e-6, 1-1e-6)/(1-np.clip(pool.p.to_numpy(float), 1e-6, 1-1e-6)))
                with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=1):
                    warnings.simplefilter('always',ConvergenceWarning)
                    fit = LogisticRegression(C=1, max_iter=2000).fit(z[:, None], pool.y.to_numpy(int))
                check_number(fit.coef_[0, 0], saved['slope']); check_number(fit.intercept_[0], saved['intercept'])
                expected_status=('calibration_nonconverged' if any(issubclass(w.category,ConvergenceWarning) for w in caught)
                                 else 'nonpositive_calibration_slope' if fit.coef_[0,0]<=0 else 'ok')
                assert saved['status']==expected_status
            if saved['status'] == 'ok':
                assert saved['slope'] > 0
                zt = np.log(np.clip(values['raw'],1e-6,1-1e-6)/(1-np.clip(values['raw'],1e-6,1-1e-6)))
                values[variant] = expit(saved['slope']*zt+saved['intercept'])
                np.testing.assert_allclose(values[variant], original[f'p_cal_{rule}'], rtol=2e-13, atol=2e-14)
        if statuses['terminal'] == 'ok':
            sm = meta['calibration']['terminal_observed']
            zref = np.log(np.clip(reference.raw.to_numpy(float),1e-6,1-1e-6)/(1-np.clip(reference.raw.to_numpy(float),1e-6,1-1e-6)))
            q = expit(sm['slope']*zref+sm['intercept'])
            np.testing.assert_allclose(reference.terminal_probability,q,rtol=2e-13,atol=2e-14)
            zsource=np.log(np.clip(source.p.to_numpy(float),1e-6,1-1e-6)/(1-np.clip(source.p.to_numpy(float),1e-6,1-1e-6)))
            check_number(cx.source_map_mean_calibration_residual,float(expit(sm['slope']*zsource+sm['intercept']).mean()-sp))
            clipped = np.clip(q, eps, 1-eps); positive,negative=clipped/sp,(1-clipped)/(1-sp)
            # Independently reproduce stopping and status while root optimization
            # validates the estimated prior's likelihood, not merely a fixed point.
            prior=sp; expected_status='em_nonconverged'; last=None
            if len(q)==0:
                expected_status='empty_reference'; iteration=0
            elif np.max(np.abs(positive-negative))<=p['em']['flat_tolerance']:
                expected_status='unidentifiable_reference'; iteration=0
            else:
                for iteration in range(1,p['em']['max_iterations']+1):
                    update=float(np.clip((prior*positive/(prior*positive+(1-prior)*negative)).mean(),eps,1-eps))
                    if abs(update-prior)<=tol:
                        boundary=update<=eps+tol or update>=1-eps-tol
                        expected_status='ok_boundary' if boundary else 'ok';last=update;break
                    prior=update
            assert cx.em_status==expected_status and cx.em_iterations==iteration
            assert cx.em_n_reference==len(q);check_number(cx.em_source_prior,sp)
            statuses[VARIANTS[3]]=expected_status
            if expected_status in GOOD:
                check_number(cx.em_estimated_prior,last)
                optimum=scalar_optimum(q,sp,eps)
                max_prior_discrepancy=max(max_prior_discrepancy,abs(optimum-last))
                likelihood=lambda v:float(np.log(v*positive+(1-v)*negative).mean())
                assert likelihood(optimum)-likelihood(last)<2e-9
                check_number(cx.em_objective,likelihood(last));check_number(cx.em_objective_change,likelihood(last)-likelihood(sp))
                assert bool(cx.em_boundary)==(expected_status=='ok_boundary')
                next_prior=float(np.clip((last*positive/(last*positive+(1-last)*negative)).mean(),eps,1-eps))
                check_number(cx.em_fixed_point_residual,abs(next_prior-last))
                assert abs(next_prior-last)<=tol
                values[VARIANTS[3]]=adjusted(values['terminal'],sp,last,eps)
            else:
                assert pd.isna(cx.em_estimated_prior)
            for variant, prior in [(VARIANTS[4],rp),(VARIANTS[5],tp)]:
                statuses[variant]='ok';values[variant]=adjusted(values['terminal'],sp,prior,eps)
        else:
            expected='source_map_'+statuses['terminal'];assert cx.em_status==expected
            assert cx.em_iterations==0 and pd.isna(cx.em_estimated_prior)
            assert cx.em_n_reference==len(known) and not bool(cx.em_boundary)
            check_number(cx.em_source_prior,sp)
            for field in ['em_objective','em_objective_change','em_fixed_point_residual']:
                assert pd.isna(getattr(cx,field))
            statuses.update({v:expected for v in VARIANTS[3:]})
        assert set(reference.columns)==({'incident_id','diagnostic_y','raw','in_terminal'} |
                                       ({'terminal_probability'} if statuses['terminal']=='ok' else set()))
        assert set(test.columns)=={'incident_id','y'}|set(values)
        for variant in VARIANTS:
            row=metrics[metrics.key.eq(key)&metrics.variant.eq(variant)].iloc[0]
            assert row.status==statuses[variant] and row.n_test==len(original)
            if variant in values:
                v=values[variant];np.testing.assert_allclose(test[variant],v,rtol=2e-12,atol=2e-14)
                y=original.y.to_numpy(int);cl=np.clip(v,np.finfo(float).eps,1-np.finfo(float).eps)
                check_number(row.brier,float(np.mean((v-y)**2)))
                check_number(row.logloss,float(-np.mean(y*np.log(cl)+(1-y)*np.log1p(-cl))))
                check_number(row.mean_probability,float(v.mean()));check_number(row.prevalence,float(y.mean()))
            else:
                assert all(pd.isna(getattr(row,name)) for name in ['brier','logloss','mean_probability','prevalence'])
            verified_metrics+=1
        for _,row in contrasts[contrasts.key.eq(key)].iterrows():
            assert row.variant_status==statuses[row.variant] and row.reference_status==statuses[row.reference]
            good=row.variant in values and row.reference in values
            assert row.status==('ok' if good else 'unsupported') and row.n_test==len(original)
            delta=float(np.mean((values[row.variant]-original.y.to_numpy(int))**2-
                                (values[row.reference]-original.y.to_numpy(int))**2)) if good else None
            check_number(row.delta_brier,delta)
        for label in [0,1]:
            row=checks[checks.key.eq(key)&checks.label.eq(label)].iloc[0]
            a=source.loc[source.y.eq(label),'p'];b=known.loc[known.y.eq(label),'p']
            assert row.n_terminal==len(a) and row.n_reference==len(b)
            assert row.status==('ok' if len(a) and len(b) else 'empty_class')
            check_number(row.ks_distance,float(ks_2samp(a,b).statistic) if len(a) and len(b) else None)
    inputs=json.loads((out/'input_hashes.json').read_text());assert set(inputs)==expected_inputs
    for name,sha in inputs.items():assert digest(ROOT/name)==sha,name
    assert set(hashes)==expected_files
    actual={str(f.relative_to(out)) for f in out.rglob('*') if f.is_file()}
    assert actual-expected_files-{'result_hashes.json','COMPLETE.json','verification.json'}==set()
    assert complete==dict(contexts=p['expected_contexts'],metric_rows=p['expected_metric_rows'],
                          contrast_rows=p['expected_contrast_rows'],classifier_fits=0,
                          result_hashes_sha256=digest(out/'result_hashes.json'))
    assert len(keys)==p['expected_contexts'] and len(metrics)==p['expected_metric_rows'] and len(contrasts)==p['expected_contrast_rows']
    report=dict(all_checks_passed=True,contexts=len(keys),metric_rows=verified_metrics,
                contrasts=len(contrasts),classifier_fits=0,source_input_files=len(inputs),
                estimated_successful=int(contexts.em_status.isin(GOOD).sum()),
                estimated_failed=int((~contexts.em_status.isin(GOOD)).sum()),
                maximum_em_vs_scalar_optimum_prior_difference=max_prior_discrepancy,
                independent_likelihood_optimum_checked=True,
                limitation='EM targets witnessed historical calibration-score population, not future test prior or all arrivals',
                manifest_sha256=digest(out/'manifest.json'),result_hashes_sha256=digest(out/'result_hashes.json'))
    (out/'verification.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',required=True,type=Path)
    print(json.dumps(verify(parser.parse_args().run),indent=2))
