"""Independent mathematical reconstruction of frozen-score calibration controls.

Does not call the driver's fitting, probability, metric or bound helpers.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import itertools
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def check_c1_record(c, ztest, record, prefix):
    """Reconstruct support/status and refit a deleted pool; never trust its flag."""
    assert len(c) == record[f'{prefix}_n']
    if len(c) < 30 or c.y.nunique() < 2:
        expected = 'insufficient_calibration_support'
        a = b = None
    else:
        with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=1):
            warnings.simplefilter('always',ConvergenceWarning)
            fitted = LogisticRegression(C=1,max_iter=2000).fit(c[['z']],c.y)
        a,b = float(fitted.coef_[0,0]),float(fitted.intercept_[0])
        expected = ('calibration_nonconverged' if any(issubclass(w.category,ConvergenceWarning) for w in caught)
                    else 'nonpositive_calibration_slope' if a <= 0 else 'ok')
    assert record[f'{prefix}_status'] == expected
    if a is None:
        assert pd.isna(record[f'{prefix}_slope']) and pd.isna(record[f'{prefix}_intercept'])
    else:
        assert np.isclose(a,record[f'{prefix}_slope'],atol=1e-8,rtol=1e-8)
        assert np.isclose(b,record[f'{prefix}_intercept'],atol=1e-8,rtol=1e-8)
    return expit(a*ztest+b) if expected == 'ok' else None


def verify(out):
    manifest = json.loads((out/'manifest.json').read_text())
    protocol = manifest['protocol']
    assert sha(ROOT/'scripts/incidentlens_calibration_controls.py') == manifest['source_sha256']
    assert sha(ROOT/'scripts/verify_incidentlens_calibration_controls.py') == manifest['verifier_sha256']
    assert sha(ROOT/'tests/test_incidentlens_calibration_controls.py') == manifest['test_sha256']
    assert sha(ROOT/'configs/incidentlens_calibration_controls_20261117.json') == manifest['protocol_sha256']
    original = manifest['immutable_input_tree']
    current_names = {str(p.relative_to(ROOT)) for r in protocol['preservation_roots'] for p in (ROOT/r).rglob('*') if p.is_file()}
    assert set(original) == current_names
    for name, digest in original.items():
        assert sha(ROOT/name) == digest, name
    ms = pd.read_csv(out/'metrics.csv')
    cs = pd.read_csv(out/'contrasts.csv')
    bs = pd.read_csv(out/'unknown_bounds.csv')
    cc = pd.read_csv(out/'week_concentration.csv')
    td = pd.read_csv(out/'leave_one_test_week.csv')
    cd = pd.read_csv(out/'leave_one_calibration_week.csv')
    lag = pd.read_csv(out/'witness_lag.csv')
    expected = len(protocol['datasets'])*len(protocol['horizons'])*len(protocol['folds'])*len(protocol['families'])
    assert len(ms) == expected*(3*4+2)
    assert len(cs) == expected*4*4
    assert len(cc) == expected
    assert not ms.duplicated(['dataset','horizon','fold','family','rule','recipe']).any()
    setting_keys = set(itertools.product(protocol['datasets'],protocol['horizons'],protocol['folds'],protocol['families']))
    expected_metric_keys = {(*s,r,recipe) for s in setting_keys for r in protocol['rules'] for recipe in protocol['recipes']}
    expected_metric_keys |= {(*s,'none',recipe) for s in setting_keys for recipe in ['raw','training_prior']}
    metric_cols = ['dataset','horizon','fold','family','rule','recipe']
    contrast_cols = ['dataset','horizon','fold','family','recipe','reference']
    assert set(ms[metric_cols].itertuples(index=False,name=None)) == expected_metric_keys
    expected_contrast_keys = {(*s,recipe,r) for s in setting_keys for recipe in protocol['recipes'] for r in ['terminal_observed','trace_complete','raw','training_prior']}
    assert set(cs[contrast_cols].itertuples(index=False,name=None)) == expected_contrast_keys
    assert not cs.duplicated(contrast_cols).any()
    assert set(cc[['dataset','horizon','fold','family']].itertuples(index=False,name=None)) == setting_keys
    allowed = {'ok','insufficient_calibration_support','nonpositive_calibration_slope',
               'not_applicable_svm_no_native_probability','empty_calibration_pool',
               'nonfinite_input','separated_no_finite_mle','constant_calibration_score','calibration_nonconverged'}
    assert set(ms.status) <= allowed
    expected_bounds,expected_td,expected_lag,expected_cd = set(),set(),set(),set()
    checked, derivatives, refitted = 0, 0, 0
    largest_c1_prediction_error = 0.
    read = lambda p: pd.read_csv(p, dtype={'incident_id':str}).set_index('incident_id')
    for ds in protocol['datasets']:
        ext = ds == 'external_helpdesk'
        base = ROOT/('outputs/incidentlens_external_helpdesk_20261117' if ext else 'outputs/incidentlens_horizon_20261117')
        for horizon in protocol['horizons']:
            cases = read(base/f'{ds}_h{horizon}_cases.csv.gz')
            first = pd.to_datetime(cases.first_observed_at)
            for fold in protocol['folds']:
                base_key = f'{ds}_{fold}_h{horizon}_horizon_witness_dynamic'
                bm = json.loads((base/'predictions'/f'{base_key}.meta.json').read_text())
                for family in protocol['families']:
                    setting = (ds,horizon,fold,family)
                    run = base if family == 'gb' else ROOT/('outputs/incidentlens_external_robustness_20261117' if ext else 'outputs/incidentlens_robustness_20261117')
                    key = base_key if family == 'gb' else f'{ds}_{fold}_h{horizon}_{family}'
                    source = read(run/'predictions'/f'{key}.csv.gz')
                    cal = pd.read_csv(run/'predictions'/f'{key}_calibration.csv.gz', dtype={'incident_id':str})
                    meta = json.loads((run/'predictions'/f'{key}.meta.json').read_text())
                    result = read(out/'predictions'/f'{ds}_{fold}_h{horizon}_{family}.csv.gz')
                    assert list(result.index) == list(source.index)
                    y = source.y.to_numpy(int)
                    assert np.array_equal(y, result.y)
                    if family == 'gb':
                        p = np.clip(source.p.to_numpy(float),1e-6,1-1e-6)
                        z = np.log(p/(1-p))
                        p = np.clip(cal.p.to_numpy(float),1e-6,1-1e-6)
                        cal['z'] = np.log(p/(1-p))
                    else:
                        z = source.z.to_numpy(float)
                    assert np.allclose(z,result.z,atol=1e-13)
                    for rule in protocol['rules']:
                        c = cal[cal.rule.eq(rule)]
                        orig = meta['calibration'][rule]
                        if len(c) < 30 or c.y.nunique() < 2:
                            assert orig['status'] == 'insufficient_calibration_support'
                            continue
                        with threadpool_limits(limits=1):
                            fitted = LogisticRegression(C=1,max_iter=2000).fit(c[['z']],c.y)
                        assert np.isclose(fitted.coef_[0,0],orig['slope'],atol=1e-6,rtol=1e-6)
                        assert np.isclose(fitted.intercept_[0],orig['intercept'],atol=1e-6,rtol=1e-6)
                        if orig['status'] == 'ok':
                            rp = expit(fitted.coef_[0,0]*z+fitted.intercept_[0])
                            error = float(np.max(np.abs(rp-source[f'p_cal_{rule}'].to_numpy())))
                            largest_c1_prediction_error = max(error,largest_c1_prediction_error)
                            assert error < 1e-7
                        else:
                            assert orig['status'] == 'nonpositive_calibration_slope' and fitted.coef_[0,0] <= 0
                        refitted += 1
                    mask = lambda frame: frame.dataset.eq(ds)&frame.horizon.eq(horizon)&frame.fold.eq(fold)&frame.family.eq(family)
                    sel = ms[mask(ms)]
                    weeks = first.loc[source.index].dt.to_period('W').astype(str)
                    counts = weeks.value_counts()
                    eligible = cases.eligible & first.ge(pd.Timestamp(bm['calibration_end'])) & first.lt(pd.Timestamp(bm['test_stop']))
                    unknown = int((eligible&cases.y.isna()).sum())
                    assert set(cases[eligible&cases.y.notna()].index) == set(source.index)
                    wc = cc[mask(cc)].iloc[0]
                    assert int(wc.unknown) == unknown
                    assert int(wc.occupied_weeks) == len(counts)
                    assert np.isclose(wc.max_week_fraction,counts.max()/len(y))
                    assert np.isclose(wc.effective_weeks,len(y)**2/(counts**2).sum())
                    for _, row in sel.iterrows():
                        col = row.recipe if row.rule == 'none' else f'{row.recipe}__{row.rule}'
                        if row.recipe == 'existing_c1':
                            assert row.status == meta['calibration'][row.rule]['status']
                        if row.rule != 'none':
                            c = cal[cal.rule.eq(row.rule)]
                            assert row.n_cal == len(c) and row.positive_cal == int(c.y.sum())
                            if row.recipe == 'pool_constant':
                                assert row.status == ('ok' if len(c) else 'empty_calibration_pool')
                            elif row.recipe == 'intercept_only':
                                expected_status = ('not_applicable_svm_no_native_probability' if family == 'linear_svm'
                                                   else 'insufficient_calibration_support' if len(c)<30 or c.y.nunique()<2 else 'ok')
                                assert row.status == expected_status
                            elif row.recipe == 'unpenalized':
                                if len(c)<30 or c.y.nunique()<2:
                                    assert row.status == 'insufficient_calibration_support'
                                elif not np.isfinite(c.z).all():
                                    assert row.status == 'nonfinite_input'
                                elif c.z.max() == c.z.min():
                                    assert row.status == 'constant_calibration_score'
                                else:
                                    z0,z1=c.loc[c.y.eq(0),'z'],c.loc[c.y.eq(1),'z']
                                    if z0.max() <= z1.min() or z1.max() <= z0.min():
                                        assert row.status == 'separated_no_finite_mle'
                                    else:
                                        cz=c.z.to_numpy(float)
                                        t=(cz-cz.mean())/cz.std()
                                        with warnings.catch_warnings(record=True) as caught,threadpool_limits(limits=1):
                                            warnings.simplefilter('always',ConvergenceWarning)
                                            independent=LogisticRegression(C=np.inf,max_iter=10000,tol=1e-10).fit(t[:,None],c.y)
                                        assert not any(issubclass(w.category,ConvergenceWarning) for w in caught)
                                        aa=float(independent.coef_[0,0]/cz.std())
                                        bb=float(independent.intercept_[0]-aa*cz.mean())
                                        assert row.status == ('ok' if aa>0 else 'nonpositive_calibration_slope')
                                        assert np.allclose(expit(aa*cz+bb),expit(row.slope*cz+row.intercept),atol=2e-6,rtol=2e-6)
                        if row.status != 'ok':
                            assert col not in result
                            if row.recipe == 'intercept_only' and family == 'linear_svm':
                                assert row.status == 'not_applicable_svm_no_native_probability'
                            if row.recipe == 'unpenalized' and row.status == 'separated_no_finite_mle':
                                c = cal[cal.rule.eq(row.rule)]
                                zz0,zz1 = c.loc[c.y.eq(0),'z'],c.loc[c.y.eq(1),'z']
                                assert c.z.max() > c.z.min()
                                assert zz0.max() <= zz1.min() or zz1.max() <= zz0.min()
                            if row.status == 'insufficient_calibration_support':
                                c = cal[cal.rule.eq(row.rule)]
                                assert len(c) < 30 or c.y.nunique() < 2
                            if row.status == 'nonpositive_calibration_slope':
                                assert row.slope <= 0
                            if row.status == 'empty_calibration_pool':
                                assert row.recipe == 'pool_constant' and len(c) == 0
                            if row.status == 'constant_calibration_score':
                                assert row.recipe == 'unpenalized' and c.z.max() == c.z.min()
                            if row.status == 'nonfinite_input':
                                assert not np.isfinite(c.z).all()
                            if row.status == 'calibration_nonconverged' and row.recipe == 'unpenalized':
                                assert row.gradient_max > 1e-7 or not np.isfinite([row.slope,row.intercept]).all()
                            if row.rule == 'none':
                                assert row.recipe == 'raw' and family == 'linear_svm'
                            continue
                        if row.rule == 'none':
                            name = 'prior' if row.recipe == 'training_prior' else 'p' if family == 'gb' else 'p_raw'
                            p = source[name].to_numpy(float)
                        else:
                            c = cal[cal.rule.eq(row.rule)]
                            cy, cz = c.y.to_numpy(int),c.z.to_numpy(float)
                            assert len(c) == row.n_cal and int(c.y.sum()) == row.positive_cal
                            if row.recipe == 'pool_constant':
                                assert np.isclose(row.constant,cy.mean())
                                p = np.repeat(cy.mean(),len(y))
                            else:
                                p = expit(float(row.slope)*z+float(row.intercept))
                                assert row.slope > 0 and len(c)>=30 and len(np.unique(cy)) == 2
                                if row.recipe == 'existing_c1':
                                    assert np.allclose(p,source[f'p_cal_{row.rule}'],atol=3e-14,rtol=3e-14)
                                    assert np.isclose(row.slope,meta['calibration'][row.rule]['slope'],atol=1e-14,rtol=1e-14)
                                else:
                                    residual = expit(float(row.slope)*cz+float(row.intercept))-cy
                                    assert abs(residual.mean()) < 1.1e-7
                                    if row.recipe == 'unpenalized':
                                        assert abs((residual*((cz-cz.mean())/cz.std())).mean()) < 1.1e-7
                                    else:
                                        assert row.slope == 1 and family != 'linear_svm'
                                    derivatives += 1
                        assert np.allclose(p,result[col],atol=2e-14,rtol=2e-14)
                        assert np.isclose(np.mean((p-y)**2),row.brier,atol=1e-13)
                        assert np.isclose(p.mean(),row.mean_probability,atol=1e-13)
                        clipped = np.clip(p,np.finfo(np.float64).eps,1-np.finfo(np.float64).eps)
                        loss = -np.mean(y*np.log(clipped)+(1-y)*np.log(1-clipped))
                        assert np.isclose(loss,row.logloss,atol=1e-12)
                        checked += 1
                    for _, row in cs[mask(cs)].iterrows():
                        a = f'{row.recipe}__horizon_witness'
                        b = f'{row.recipe}__{row.reference}' if row.reference in protocol['rules'] else row.reference
                        assert (row.status == 'ok') == (a in result and b in result)
                        if row.status != 'ok':
                            continue
                        expected_bounds.add((*setting,row.recipe,row.reference))
                        diff = (result[a].to_numpy()-y)**2-(result[b].to_numpy()-y)**2
                        assert np.isclose(diff.mean(),row.delta_brier,atol=1e-13)
                        br = bs[mask(bs)&bs.recipe.eq(row.recipe)&bs.reference.eq(row.reference)].iloc[0]
                        assert int(br.n_known) == len(y) and int(br.n_unknown) == unknown
                        assert np.isclose(br.low,(diff.sum()-unknown)/(len(y)+unknown),atol=1e-13)
                        assert np.isclose(br.high,(diff.sum()+unknown)/(len(y)+unknown),atol=1e-13)
                        if row.reference == 'terminal_observed':
                            expected_td.update((*setting,row.recipe,w) for w in weeks.unique() if weeks.ne(w).any())
                            for _, d in td[mask(td)&td.recipe.eq(row.recipe)].iterrows():
                                keep = weeks.ne(d.removed_week).to_numpy()
                                assert int((~keep).sum()) == d.removed_n
                                assert np.isclose(diff[keep].mean(),d.delta_brier,atol=1e-13)
                    if family == 'gb':
                        expected_lag.update((*setting,r) for r in protocol['rules'])
                        for _, row in lag[mask(lag)].iterrows():
                            ids = cal.loc[cal.rule.eq(row.rule)&cal.y.eq(1),'incident_id']
                            hrs = (pd.to_datetime(cases.loc[ids,'label_available_at'])-pd.to_datetime(cases.loc[ids,'deadline_at'])).dt.total_seconds()/3600
                            assert len(hrs) == row.positive_cal
                            assert int(hrs.le(6).sum()) == row.lag_le6
                            assert int((hrs.gt(6)&hrs.le(24)).sum()) == row.lag_6to24
                            assert int(hrs.gt(24).sum()) == row.lag_gt24
                        for _, row in cd[mask(cd)].iterrows():
                            pp = {}
                            for rule,short in [('terminal_observed','terminal'),('horizon_witness','witness')]:
                                c = cal[cal.rule.eq(rule)]
                                cw = first.loc[c.incident_id].dt.to_period('W').astype(str).to_numpy()
                                c = c.loc[cw != row.removed_week]
                                independent_p = check_c1_record(c,z,row,short)
                                if independent_p is not None:
                                    a,b = row[f'{short}_slope'],row[f'{short}_intercept']
                                    r = expit(a*c.z.to_numpy()+b)-c.y.to_numpy()
                                    # C1 penalized logistic first-order conditions, normalized by n.
                                    assert max(abs(r.mean()),abs((r*c.z.to_numpy()).mean()+a/len(c))) < .002
                                    pp[short] = expit(a*z+b)
                            if len(pp) == 2:
                                assert pd.notna(row.delta_brier)
                                assert np.isclose(np.mean((pp['witness']-y)**2-(pp['terminal']-y)**2),row.delta_brier,atol=1e-13)
                            else:
                                assert pd.isna(row.delta_brier)
                        if fold == 'f70':
                            ids = cal.loc[cal.rule.eq('horizon_witness'),'incident_id']
                            expected_cd.update((*setting,w) for w in first.loc[ids].dt.to_period('W').astype(str).unique())
    for frame,columns,keys in [
        (bs,contrast_cols,expected_bounds),
        (td,['dataset','horizon','fold','family','recipe','removed_week'],expected_td),
        (lag,['dataset','horizon','fold','family','rule'],expected_lag),
        (cd,['dataset','horizon','fold','family','removed_week'],expected_cd)]:
        assert not frame.duplicated(columns).any()
        assert set(frame[columns].itertuples(index=False,name=None)) == keys
    record = dict(all_checks_passed=True, settings=expected, metric_grid_rows=len(ms),
                  reconstructed_supported_metrics=checked, new_map_stationarity_checks=derivatives,
                  original_c1_map_refits=refitted, largest_c1_prediction_error=largest_c1_prediction_error,
                  immutable_files=len(original), prior_runs_exact_file_tree_unchanged=True,
                  verification_scope='Independent probability/loss/gradient/bound/calendar reconstruction; no base model refits',
                  verifier_sha256=sha(__file__))
    (out/'verification.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(record,indent=2))


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',default='outputs/incidentlens_calibration_controls_20261117')
    verify(ROOT/parser.parse_args().out)
