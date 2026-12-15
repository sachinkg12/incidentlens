"""Independent checks for saved-score calibration and paired-Brier pooling.

Does not import the experiment driver, calibration-family fitting code, or pooled
variance code. PAVA, logistic objectives, fitting and CR1 are reconstructed here.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[1]
METHODS = ['sigmoid_c1_saved', 'isotonic', 'beta_mle_monotone', 'sigmoid_mle_monotone']
RULES = ['trace_complete', 'terminal_observed', 'horizon_witness']
EPSILON = 1e-6


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def close(a, b, atol=2e-10, rtol=2e-9):
    assert np.allclose(np.asarray(a, float), np.asarray(b, float), atol=atol, rtol=rtol, equal_nan=True), (a, b)


def independent_pava(y, p, target):
    """Aggregate duplicate scores by counts, pool violating blocks, interpolate."""
    y, p, target = np.asarray(y, float), np.asarray(p, float), np.asarray(target, float)
    values = sorted(set(p.tolist()))
    blocks = []
    for j, score in enumerate(values):
        observations = y[p == score]
        blocks.append([j, j, float(observations.sum()), len(observations)])
        while len(blocks) >= 2 and blocks[-2][2] / blocks[-2][3] > blocks[-1][2] / blocks[-1][3]:
            right, left = blocks.pop(), blocks.pop()
            blocks.append([left[0], right[1], left[2] + right[2], left[3] + right[3]])
    fitted = np.empty(len(values))
    for start, stop, positives, n in blocks:
        fitted[start:stop+1] = positives/n
    return np.interp(target, values, fitted)


def logistic_design(p, method):
    clipped = np.maximum(EPSILON, np.minimum(1-EPSILON, np.asarray(p, float)))
    if method == 'beta_mle_monotone':
        return np.stack((np.log(clipped), -np.log(1-clipped)), axis=1)
    return np.log(clipped/(1-clipped)).reshape(-1, 1)


def logistic_loss_gradient(v, x, y):
    augmented = np.column_stack((x, np.ones(len(x))))
    eta = np.einsum('ij,j->i', augmented, v)
    loss = float(np.sum(np.logaddexp(0., eta) - y*eta)/len(y))
    gradient = np.sum(augmented*(expit(eta)-y)[:, None], axis=0)/len(y)
    return loss, gradient


def independent_optimum(y, p, method):
    """Different solver, SLSQP, with explicit linear inequality bounds."""
    y = np.asarray(y, float)
    x = logistic_design(p, method)
    center = np.mean(x, axis=0)
    scale = np.std(x, axis=0)
    x = (x-center)/scale
    initial = np.r_[np.zeros(x.shape[1]), np.log(y.mean()/(1-y.mean()))]
    result = minimize(lambda v: logistic_loss_gradient(v, x, y), initial,
                      jac=True, method='SLSQP', bounds=[(0, None)]*x.shape[1]+[(None, None)],
                      options={'maxiter': 4000, 'ftol': 1e-13})
    assert np.isfinite(result.fun), result.message
    return float(result.fun)


def verify_map(model, y, p, target, saved=None):
    """Validate every saved map against original calibration observations."""
    y, p, target = np.asarray(y, float), np.asarray(p, float), np.asarray(target, float)
    method = model['method']
    assert model['n_cal'] == len(y) and model['positive_cal'] == int(y.sum())
    if method == 'sigmoid_c1_saved':
        if model['status'] != 'ok':
            assert saved is None
            return None
        z = np.log(np.clip(target, EPSILON, 1-EPSILON)/(1-np.clip(target, EPSILON, 1-EPSILON)))
        prediction = expit(model['slope']*z + model['intercept'])
        if saved is not None: close(prediction, saved)
        return prediction
    supported = len(y) >= 30 and len(set(y)) == 2
    if not supported:
        assert model['status'] == 'insufficient_calibration_support' and saved is None
        return None
    assert model['epsilon'] == EPSILON and model['min_cases'] == 30
    if method == 'isotonic':
        assert model['status'] == 'ok' and model['increasing'] is True
        assert model['input_transform'] == 'raw_probability' and model['out_of_bounds'] == 'clip'
        prediction = independent_pava(y, p, target)
        reconstruction = np.interp(target, model['x_knots'], model['y_knots'])
        close(prediction, reconstruction)
        close(np.mean((independent_pava(y, p, p)-y)**2), model['objective'])
        assert model['constant'] == bool(np.ptp(independent_pava(y, p, p)) == 0)
        assert model['unique_scores'] == len(set(p))
    else:
        assert method in ['beta_mle_monotone', 'sigmoid_mle_monotone']
        clipped = np.clip(p, EPSILON, 1-EPSILON)
        constant_input = np.ptp(clipped) == 0
        separated = not constant_input and max(clipped[y == 0]) <= min(clipped[y == 1])
        if separated:
            assert model['status'] == 'separated_no_finite_mle' and saved is None
            return None
        if model['status'] != 'ok':
            assert model['status'] in ['calibration_nonconverged', 'calibration_optimizer_error']
            assert saved is None
            # Require the saved iterate to substantiate a numerical failure.
            if model['status']=='calibration_optimizer_error':
                assert model.get('optimizer_message'), 'Unexplained optimizer error'
            elif model.get('standardized_coefficients') is not None:
                xx=logistic_design(p,method)
                standardized=(xx-xx.mean(axis=0))/xx.std(axis=0)
                vv=np.asarray(model['standardized_coefficients'],float)
                objective,gradient=logistic_loss_gradient(vv,standardized,y)
                close(gradient,model['gradient']);close(objective,model['objective'])
                projected=gradient.copy()
                projected[:-1]=np.where((vv[:-1]==0)&(gradient[:-1]>0),0,gradient[:-1])
                certificate=float(np.max(np.abs(projected)))
                close(certificate,model['kkt_max'])
                assert certificate>1e-7, 'Fabricated nonconvergence of a certified optimum'
            else:
                raise AssertionError('Saved failure has no independently checkable iterate')
            return None
        a, b, c = [model[x] for x in ['a', 'b', 'c']]
        assert np.isfinite([a, b, c]).all() and a >= 0 and b >= 0
        assert model['constant'] == bool(a == b == 0)
        assert set(model['boundary_coefficients']) == {name for name, v in [('a', a), ('b', b)] if v == 0}
        if method == 'sigmoid_mle_monotone': close(a, b)
        x = logistic_design(p, method)
        coefficient = np.array([a, b, c]) if x.shape[1] == 2 else np.array([a, c])
        objective, gradient = logistic_loss_gradient(coefficient, x, y)
        close(objective, model['objective'])
        if constant_input:
            assert model['constant'] and model['kkt_max'] == 0
            close(expit(c), y.mean())
        else:
            center, scale = np.mean(x, axis=0), np.std(x, axis=0)
            close(center, model['fit_center']); close(scale, model['fit_scale'])
            standardized_v = np.r_[coefficient[:-1]*scale, c + np.dot(coefficient[:-1], center)]
            close(standardized_v, model['standardized_coefficients'])
            _, grad = logistic_loss_gradient(standardized_v, (x-center)/scale, y)
            close(grad, model['gradient'])
            projected = grad.copy()
            projected[:-1] = np.where((standardized_v[:-1] == 0) & (grad[:-1] > 0), 0, grad[:-1])
            kkt = float(np.max(np.abs(projected)))
            close(kkt, model['kkt_max'])
            assert kkt <= 1.0001e-7
            alternative = independent_optimum(y, p, method)
            close(objective, alternative, atol=2e-7, rtol=0)
        target_clip = np.clip(target, EPSILON, 1-EPSILON)
        prediction = expit(a*np.log(target_clip)-b*np.log(1-target_clip)+c)
        grid = np.linspace(0, 1, 10001)
        grid = np.clip(grid, EPSILON, 1-EPSILON)
        assert np.diff(expit(a*np.log(grid)-b*np.log(1-grid)+c)).min() >= -1e-14
    if saved is not None: close(prediction, saved)
    return prediction


def independent_pool(frame, weighting='equal_dataset', clustering='dataset', confidence=.95):
    """Direct row loops plus a separate sample-variance identity for sources."""
    assert frame.horizon.nunique() <= 1
    assert not frame.duplicated(['dataset', 'horizon', 'incident_id']).any()
    sizes = frame.dataset.value_counts().to_dict()
    delta = frame.delta.to_numpy(float)
    if not len(delta):
        return dict(status='empty_sample', n_cases=0, n_datasets=0, n_clusters=0, estimate=None)
    weights = np.array([1/(len(sizes)*sizes[d]) if weighting == 'equal_dataset' else 1/len(frame) for d in frame.dataset])
    weights /= sum(weights)
    mu = float(sum(w*x for w, x in zip(weights, delta)))
    groups = {}
    for j, row in enumerate(frame.itertuples(index=False)):
        key = (row.dataset,)
        if clustering == 'dataset_week':
            date = pd.Timestamp(row.first_observed_at)
            if date.tzinfo is not None: date = date.tz_convert('UTC')
            iso = date.isocalendar()
            key += (int(iso.year), int(iso.week))
        group = groups.setdefault(key, {'weight': 0., 'score': 0., 'n_cases': 0})
        group['weight'] += weights[j]
        group['score'] += weights[j]*(delta[j]-mu)
        group['n_cases'] += 1
    g = len(groups)
    result = dict(status='ok' if g >= 2 else 'insufficient_clusters', estimate=mu,
                  n_cases=len(frame), n_datasets=len(sizes), n_clusters=g,
                  effective_cluster_count=1/sum(x['weight']**2 for x in groups.values()),
                  largest_cluster_weight=max(x['weight'] for x in groups.values()))
    if g >= 2:
        variance = g/(g-1)*sum(x['score']**2 for x in groups.values())
        if weighting == 'equal_dataset' and clustering == 'dataset':
            means = np.array([np.mean(frame[frame.dataset.eq(d)].delta) for d in sizes])
            close(variance, np.var(means, ddof=1)/g)
        se = np.sqrt(variance)
        critical = t.ppf(1-(1-confidence)/2, g-1)
        result.update(variance=variance, standard_error=se, low=mu-critical*se,
                      high=mu+critical*se, t_reference_df=g-1)
    result['cluster_summaries'] = [dict(dataset=k[0], **({'iso_year': k[1], 'iso_week': k[2]} if len(k) == 3 else {}), **v) for k, v in sorted(groups.items())]
    return result


def json_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str, allow_nan=False).encode()).hexdigest()


def read(path):
    return pd.read_csv(path, dtype={'incident_id': str}, float_precision='round_trip')


def expected_contexts(config, pilot=False):
    import itertools
    return [(d,h,f,c,w) for d,h,f in itertools.product(config['datasets'], config['horizons'], config['folds'])
            for c,w in [('original',0),*[('calendar',x) for x in config['calendar_windows_days']]]
            if not pilot or (d,h,f)==('uci',24,'f70')]


def original_context(dataset, horizon, fold, cohort, window):
    base = ROOT/('outputs/incidentlens_external_helpdesk_20261117' if dataset=='external_helpdesk' else 'outputs/incidentlens_horizon_20261117')
    source = base if cohort=='original' else ROOT/'outputs/incidentlens_calendar_windows_20261117_v3'
    stem = f'{dataset}_{fold}_h{horizon}' + ('_horizon_witness_dynamic' if cohort=='original' else '')
    paths = [source/'predictions'/f'{stem}{suffix}' for suffix in ['.csv.gz','_calibration.csv.gz','.meta.json']]
    paths.append(base/f'{dataset}_h{horizon}_cases.csv.gz')
    pred, calibration = [read(x) for x in paths[:2]]
    meta = json.loads(paths[2].read_text())
    assert meta['prediction_sha256']==digest(paths[0]) and meta['calibration_sha256']==digest(paths[1])
    assert meta['fingerprint']==json_digest({k:x for k,x in meta.items() if k!='fingerprint'})
    cases=read(paths[3]).set_index('incident_id')
    assert cases.index.is_unique and pred.incident_id.is_unique
    for col in ['first_observed_at','decision_at','deadline_at','first_terminal_at','last_record_at','label_available_at']:
        cases[col]=pd.to_datetime(cases[col],format='mixed')
    cutoff = pd.Timestamp(meta['calibration_end'] if cohort=='original' else meta['test_start'])
    start = pd.Timestamp(meta['train_cut']) if cohort=='original' else cutoff-pd.Timedelta(days=window)
    stop = pd.Timestamp(meta['test_stop'])
    test = cases.eligible & cases.y.notna() & (cases.first_observed_at>=cutoff) & (cases.first_observed_at<stop)
    assert cases.loc[test].sort_values('decision_at',kind='mergesort').index.tolist()==pred.incident_id.tolist()
    if 'test_ids' in meta:assert meta['test_ids']==pred.incident_id.tolist()
    assert np.array_equal(cases.loc[pred.incident_id,'y'], pred.y)
    if cohort=='calendar':calibration=calibration[calibration.window_days.eq(window)]
    oldmaps = meta['calibration'] if cohort=='original' else {x['rule']:x for x in meta['calibration'] if x['window_days']==window}
    pools={}
    for rule in RULES:
        allowed=cases.eligible & cases.y.notna() & (cases.first_observed_at>=start) & (cases.first_observed_at<cutoff)
        allowed &= (cases.deadline_at<cutoff) & (cases.label_available_at<cutoff)
        if rule=='terminal_observed':allowed &= cases.first_terminal_at<cutoff
        if rule=='trace_complete':allowed &= cases.first_terminal_at.notna() & (cases.last_record_at<cutoff)
        ids=cases.loc[allowed].sort_values('decision_at',kind='mergesort').index.tolist()
        pool=calibration[calibration.rule.eq(rule)]
        assert ids==pool.incident_id.tolist()==oldmaps[rule]['ids'], (dataset,horizon,fold,cohort,window,rule)
        assert pool.incident_id.is_unique and not set(ids).intersection(pred.incident_id)
        assert np.array_equal(pool.y,cases.loc[ids,'y'])
        probabilities=pool.p.to_numpy(float)
        assert np.isfinite(probabilities).all() and ((probabilities>=0)&(probabilities<=1)).all()
        pools[rule]=pool
    combined=pd.concat(pools.values())
    if len(combined):assert combined.groupby('incident_id').p.nunique().max()<=1
    raw=pred.p.to_numpy(float) if cohort=='original' else pred.raw.to_numpy(float)
    detail=dict(train_cut=str(meta['train_cut']),calibration_start=str(start),cutoff=str(cutoff),test_stop=str(stop),n_test=len(pred))
    return paths,pred,raw,pools,oldmaps,cases,detail


def verify_metric(row, y, prediction):
    if prediction is None:
        for name in ['brier','logloss','mean_probability','prevalence','auroc']:
            assert pd.isna(row[name])
        return
    close(row['brier'],np.mean((prediction-y)**2))
    clipped=np.clip(prediction,1e-15,1-1e-15)
    close(row['logloss'],-np.mean(y*np.log(clipped)+(1-y)*np.log1p(-clipped)))
    close(row['mean_probability'],np.mean(prediction));close(row['prevalence'],np.mean(y))
    if len(set(y))==2:
        # Mann-Whitney form independently handles ties in rank-based AUROC.
        rank=pd.Series(prediction).rank(method='average').to_numpy()
        npos=int(y.sum());nneg=len(y)-npos
        close(row['auroc'],(rank[y==1].sum()-npos*(npos+1)/2)/(npos*nneg))
    else:assert pd.isna(row['auroc'])


def verify_pool_record(saved, data, weighting, clustering, confidence):
    expected=independent_pool(data,weighting,clustering,confidence)
    assert saved['weighting']==weighting and saved['clustering']==clustering
    assert saved['confidence']==confidence
    assert saved['datasets']==sorted(data.dataset.unique().tolist())
    if len(data):assert saved['horizon']==int(data.horizon.iloc[0])
    for key in ['status','n_cases','n_datasets','n_clusters']:
        assert saved[key]==expected[key],(key,saved[key],expected[key])
    for key in ['estimate','variance','standard_error','low','high','t_reference_df','effective_cluster_count','largest_cluster_weight']:
        wanted=expected.get(key)
        if wanted is None:assert pd.isna(saved[key]),(key,saved[key])
        else:close(saved[key],wanted)
    actual=saved['cluster_summaries'];wanted=expected.get('cluster_summaries',[])
    assert len(actual)==len(wanted)
    for a,b in zip(actual,wanted):
        assert set(a)==set(b)
        for name in b:
            if isinstance(b[name],str):assert a[name]==b[name]
            else:close(a[name],b[name])


def exact_rows(frame, fields, expected):
    actual=[tuple(x) for x in frame[fields].itertuples(index=False,name=None)]
    assert len(actual)==len(set(actual)) and set(actual)==set(expected), ('Unexpected row grid',fields)


def verify_saved_input_lock(inputs, locked_inputs, pilot):
    if pilot:
        assert all(name in locked_inputs and sha==locked_inputs[name] for name,sha in inputs.items()), 'Pilot input differs from pre-run saved-input lock'
    else:
        assert inputs==locked_inputs, 'Run input inventory differs from pre-run saved-input lock'


def verify(out, write_report=False, check_sources=True, check_protocol=True):
    """Audit immutable inputs, all outputs and an independent numerical fit."""
    import itertools
    out=Path(out)
    manifest=json.loads((out/'manifest.json').read_text());config=manifest['protocol']
    if check_protocol:assert config==json.loads((ROOT/'configs/incidentlens_calibrator_pooling_20261119.json').read_text())
    if check_sources:
        import scipy, sklearn
        expected_runtime={'source_hashes':{str(p.relative_to(ROOT)):digest(p) for p in sorted((ROOT/'src').rglob('*.py'))+[ROOT/'scripts/run_incidentlens_audit.py']},
                          'versions':{'python':sys.version,'numpy':np.__version__,'pandas':pd.__version__,'sklearn':sklearn.__version__,'scipy':scipy.__version__}}
        assert manifest['runtime']==expected_runtime, 'Runtime/source tree changed'
    contexts=expected_contexts(config,manifest['pilot'])
    assert manifest['contexts']==[list(x) for x in contexts]
    assert json.loads((out/'STARTED.json').read_text())=={'manifest_sha256':digest(out/'manifest.json')}
    source_hashes=manifest['source_hashes']
    mandatory={'scripts/incidentlens_calibrator_pooling.py','configs/incidentlens_calibrator_pooling_20261119.json',
               'scripts/calibration_families.py','scripts/pooled_calibration.py',
               'tests/test_calibration_families.py','tests/test_pooled_calibration.py'}
    mandatory|={'scripts/verify_incidentlens_calibrator_pooling.py','tests/test_calibrator_pooling_verifier.py',
                'src/incidentlens/evaluation/provenance.py','scripts/run_incidentlens_audit.py'}
    if not manifest['pilot']:assert set(source_hashes)==mandatory
    else:assert mandatory-set(source_hashes)<= {'scripts/verify_incidentlens_calibrator_pooling.py','tests/test_calibrator_pooling_verifier.py','src/incidentlens/evaluation/provenance.py','scripts/run_incidentlens_audit.py'}
    for name,sha in source_hashes.items():
        if check_sources:assert digest(ROOT/name)==sha, ('Source changed',name)
        assert digest(out/'frozen_sources'/Path(name).name)==sha
    hashes=json.loads((out/'result_hashes.json').read_text())
    for name,sha in hashes.items():assert digest(out/name)==sha, ('Result hash',name)
    expected_files={'manifest.json','STARTED.json','metrics.csv','contexts.csv','pooled.json','pooled.csv',
                    'leave_one_dataset_out.json','leave_one_dataset_out.csv','pooled_source_effects.csv','pool_membership.csv','input_hashes.json'}
    expected_files|={'frozen_sources/'+Path(x).name for x in source_hashes}
    keys=[f'{c}_{d}_{f}_h{h}_w{w}' for d,h,f,c,w in contexts]
    expected_files|={f'{directory}/{k}{suffix}' for k in keys for directory,suffix in [('maps','.json'),('predictions','.csv.gz')]}
    assert set(hashes)==expected_files
    actual_files={str(p.relative_to(out)) for p in out.rglob('*') if p.is_file()}
    assert actual_files<=expected_files|{'COMPLETE.json','result_hashes.json','verification.json','summary.json','REPORT.txt'}, 'Untracked output file'
    inputs=json.loads((out/'input_hashes.json').read_text())
    extra_inputs={'outputs/incidentlens_review_extension_20261118_v2/'+x for x in ['manifest.json','result_hashes.json','verification.json','input_hashes.json']}
    extra_inputs|={'outputs/incidentlens_calendar_windows_20261117_v3/'+x for x in ['manifest.json','verification.json']}
    anchors=config.get('existing_verified_input_anchors',{})
    if anchors:
        assert set(anchors)==extra_inputs|{'outputs/incidentlens_calendar_windows_20261117_v3/initial_lock_manifest.json'}
        extra_inputs=set(anchors)
        for name,sha in anchors.items():assert digest(ROOT/name)==sha, ('Trusted input anchor',name)
    required_inputs=set(extra_inputs)
    for name,sha in inputs.items():assert digest(ROOT/name)==sha, ('Input changed',name)
    # This earlier hash list is itself fixed by a pre-run config anchor. Unlike
    # the current run's input list, it cannot legitimize modified old scores.
    prior_lock=ROOT/'outputs/incidentlens_review_extension_20261118_v2/input_hashes.json'
    for name,sha in json.loads(prior_lock.read_text()).items():
        assert digest(ROOT/name)==sha, ('Previously verified original input changed',name)
        if name in inputs:assert inputs[name]==sha
    # Calendar v3 has no result-hash file; freeze its saved inputs in this
    # experiment's config before fitting rather than infer authenticity from
    # recalculable metadata fingerprints or a successful old verification.
    locked_inputs=config.get('saved_input_hashes')
    if not manifest['pilot']:assert locked_inputs is not None, 'Missing pre-run saved-input lock'
    if locked_inputs is not None:
        verify_saved_input_lock(inputs,locked_inputs,manifest['pilot'])

    metrics=read(out/'metrics.csv');context_table=read(out/'contexts.csv')
    methods=[config['saved_reference'],*config['new_calibrators']]
    exact_rows(context_table,['context'],[(x,) for x in keys])
    exact_rows(metrics,['context','calibrator','rule'],[(k,m,r) for k in keys for m,r in [('raw','raw'),*itertools.product(methods,RULES)]])
    forecasts={};supported={};fit_counts={};source_contexts={};failed_numerical=[]
    for (dataset,horizon,fold,cohort,window),key in zip(contexts,keys):
        paths,source,raw,pools,oldmaps,cases,timing=original_context(dataset,horizon,fold,cohort,window)
        required_inputs.update(str(p.relative_to(ROOT)) for p in paths)
        saved=read(out/'predictions'/f'{key}.csv.gz')
        assert saved.incident_id.tolist()==source.incident_id.tolist()
        assert set(saved)=={'incident_id','y','raw','first_observed_at'}|{m+'__'+r for m,r in itertools.product(methods,RULES)}
        close(saved.y,source.y);close(saved.raw,raw)
        assert pd.to_datetime(saved.first_observed_at,format='mixed').tolist()==cases.loc[source.incident_id,'first_observed_at'].tolist()
        maps=json.loads((out/'maps'/f'{key}.json').read_text())
        assert set(maps['maps'])=={m+'__'+r for m,r in itertools.product(methods,RULES)}
        base=dict(context=key,dataset=dataset,horizon=horizon,fold=fold,cohort=cohort,window_days=window,n_test=len(source))
        assert maps['context']==base and maps['timing']==timing
        row=context_table[context_table.context.eq(key)].iloc[0]
        for field,value in {**base,**timing}.items():assert row[field]==value,(key,field)
        local=metrics[metrics.context.eq(key)]
        for field,value in base.items():assert local[field].eq(value).all(),(key,field)
        verify_metric(local[local.calibrator.eq('raw')].iloc[0],source.y.to_numpy(),raw)
        for method,rule in itertools.product(methods,RULES):
            model=maps['maps'][method+'__'+rule];pool=pools[rule]
            metric=local[local.calibrator.eq(method)&local.rule.eq(rule)].iloc[0]
            assert metric.status==model['status'] and metric.n_cal==len(pool) and metric.positive_cal==int(pool.y.sum())
            actual=saved[method+'__'+rule].to_numpy(float)
            available=model['status']=='ok'
            if not available:assert np.isnan(actual).all()
            if method==config['saved_reference']:
                assert model==dict(oldmaps[rule],method=method)
                original_col='p_cal_'+rule if cohort=='original' else f'p_w{window}_{rule}'
                if original_col in source:close(actual,source[original_col])
                else:assert not available and np.isnan(actual).all()
                if available:
                    clipped=np.clip(raw,EPSILON,1-EPSILON)
                    close(actual,expit(model['slope']*np.log(clipped/(1-clipped))+model['intercept']))
            else:
                assert model['method']==method
                assert model['calibration_ids_sha256']==json_digest(pool.incident_id.tolist())
                assert model['distinct_scores']==pool.p.nunique()
                assert model['test_below_calibration_range']==(int((raw<pool.p.min()).sum()) if len(pool) else None)
                assert model['test_above_calibration_range']==(int((raw>pool.p.max()).sum()) if len(pool) else None)
                verify_map(model,pool.y,pool.p,raw,actual if available else None)
                if model['status'] in ['calibration_nonconverged','calibration_optimizer_error']:failed_numerical.append((key,method,rule,model['status']))
                fit_counts[model['status']]=fit_counts.get(model['status'],0)+1
                if available:assert metric['constant']==model['constant']
            verify_metric(metric,source.y.to_numpy(),actual if available else None)
            supported[(key,method,rule)]=available
        forecasts[key]=saved;source_contexts[key]=(dataset,horizon,fold,cohort,window)
    assert set(inputs)==required_inputs,('Input inventory mismatch',set(inputs)^required_inputs)
    pooled=json.loads((out/'pooled.json').read_text());loo=json.loads((out/'leave_one_dataset_out.json').read_text())
    membership=read(out/'pool_membership.csv');effects=read(out/'pooled_source_effects.csv')
    pooled_frame=pd.DataFrame(pooled);loo_frame=pd.DataFrame(loo)
    group_fields=['cohort','window_days','calibrator','support_panel','horizon']
    expected_groups=[(c,w,m,p,h) for c,w in [('original',0),*[('calendar',x) for x in config['calendar_windows_days']]] for m,p,h in itertools.product(methods,config['pooling']['support_panels'],config['horizons'])]
    expected_pool=[(*group,w,c) for group in expected_groups for w,c in itertools.product(config['pooling']['weightings'],config['pooling']['clustering'])]
    exact_rows(pooled_frame,[*group_fields,'weighting','clustering'],expected_pool)
    expected_members=[];expected_effects=[];expected_loo=[]
    for group in expected_groups:
        cohort,window,method,panel,horizon=group
        matching=[k for k,vv in source_contexts.items() if vv[1]==horizon and vv[3:]==(cohort,window)]
        selected=[]
        for key in matching:
            checks=methods if panel=='common_all_families' else [method]
            included=all(supported[(key,m,r)] for m,r in itertools.product(checks,['terminal_observed','horizon_witness']))
            dataset,_,fold,_,_=source_contexts[key]
            expected_members.append((*group,key,dataset,fold,included))
            if included:
                frame=forecasts[key].copy();frame['dataset']=dataset;frame['horizon']=horizon;frame['fold']=fold
                frame['delta']=(frame[method+'__horizon_witness']-frame.y)**2-(frame[method+'__terminal_observed']-frame.y)**2
                selected.append(frame)
        data=pd.concat(selected,ignore_index=True) if selected else pd.DataFrame(columns=['dataset','horizon','fold','incident_id','first_observed_at','delta'])
        local=pooled_frame
        for name,value in zip(group_fields,group):local=local[local[name].eq(value)]
        assert local.included_contexts.eq(len(selected)).all()
        for record in local.to_dict('records'):
            verify_pool_record(record,data,record['weighting'],record['clustering'],config['pooling']['confidence'])
        for dataset,frame in data.groupby('dataset'):
            expected_effects.append((*group,dataset,len(frame),frame.fold.nunique(),float(frame.delta.mean()),len(selected)))
        for weighting,dataset in itertools.product(config['pooling']['weightings'],sorted(data.dataset.unique())):
            expected_loo.append((*group,weighting,'dataset',dataset))
            local=loo_frame
            for name,value in zip(group_fields,group):local=local[local[name].eq(value)]
            row=local[local.weighting.eq(weighting)&local.omitted_dataset.eq(dataset)]
            assert len(row)==1
            assert row.iloc[0].included_contexts==len(selected)
            verify_pool_record(row.iloc[0].to_dict(),data[data.dataset.ne(dataset)],weighting,'dataset',config['pooling']['confidence'])
    exact_rows(membership,[*group_fields,'context','dataset','fold','included'],expected_members)
    exact_rows(effects,[*group_fields,'dataset'],[x[:6] for x in expected_effects])
    for item in expected_effects:
        local=effects
        for name,value in zip([*group_fields,'dataset'],item[:6]):local=local[local[name].eq(value)]
        row=local.iloc[0]
        for name,value in zip(['n_test','n_contexts','delta_brier','included_contexts'],item[6:]):close(row[name],value)
    exact_rows(loo_frame,[*group_fields,'weighting','clustering','omitted_dataset'],expected_loo)
    for filename,json_rows in [('pooled.csv',pooled),('leave_one_dataset_out.csv',loo)]:
        expected=pd.DataFrame([{k:v for k,v in row.items() if not isinstance(v,(dict,list))} for row in json_rows])
        actual=read(out/filename)
        assert set(actual)==set(expected) and len(actual)==len(expected)
        for name in expected:
            assert actual[name].isna().tolist()==expected[name].isna().tolist()
            present=expected[name].notna()
            if pd.api.types.is_numeric_dtype(actual[name]):close(actual.loc[present,name],expected.loc[present,name])
            else:assert actual.loc[present,name].tolist()==expected.loc[present,name].tolist()
    assert json.loads((out/'COMPLETE.json').read_text())==dict(contexts=len(contexts),new_calibration_attempts=len(contexts)*9,saved_reference_maps=len(contexts)*3,classifier_fits=0,pilot=manifest['pilot'])
    report=dict(auditor_file=str(Path(__file__).resolve().relative_to(ROOT)),auditor_sha256=digest(Path(__file__)),
                checker_repairs=['Convert empty calibration CSV probability columns to float before validation','Skip duplicate-score uniqueness maximum when all calibration pools are empty'],
                all_checks_passed=True,current_sources_checked=check_sources,current_protocol_checked=check_protocol,contexts=len(contexts),new_calibration_attempts=len(contexts)*9,
                metric_rows=len(metrics),pooled_rows=len(pooled),leave_one_dataset_out_rows=len(loo),
                fit_statuses=fit_counts,numerical_failures=failed_numerical,
                independent_pava=True,independent_optimizer='SLSQP',independent_cr1=True,
                original_inputs_bound=True,exact_output_grid=True,
                manifest_sha256=digest(out/'manifest.json'),result_hashes_sha256=digest(out/'result_hashes.json'))
    if write_report:(out/'verification.json').write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+'\n')
    return report


def adversarial_checks(run, destination, check_sources=True, check_protocol=True):
    """Full valid run passes before each altered, consistently rehashed copy fails."""
    import shutil
    destination=Path(destination);destination.mkdir(parents=True,exist_ok=True)
    original=verify(run,check_sources=check_sources,check_protocol=check_protocol)
    attacks=['coefficient','isotonic_knots','status','identity','prediction','cluster','weight','input_source','pool_membership','source_effect','metric']
    outcomes=[]
    for attack in attacks:
        target=destination/attack
        assert not target.exists()
        shutil.copytree(run,target)
        maps=sorted((target/'maps').glob('*.json'))
        predictions=sorted((target/'predictions').glob('*.csv.gz'))
        if attack in ['coefficient','isotonic_knots','status']:
            path=maps[0];bundle=json.loads(path.read_text())
            method='isotonic' if attack=='isotonic_knots' else 'beta_mle_monotone'
            name=next(k for k,m in bundle['maps'].items() if k.startswith(method+'__') and m['status']=='ok')
            if attack=='coefficient':bundle['maps'][name]['c']+=.1
            elif attack=='isotonic_knots':bundle['maps'][name]['y_knots'][0]+=.01
            else:bundle['maps'][name]['status']='calibration_nonconverged'
            path.write_text(json.dumps(bundle,sort_keys=True,allow_nan=False))
        elif attack in ['identity','prediction']:
            path=predictions[0];frame=read(path)
            if attack=='identity':frame.loc[0,'incident_id']='forged-case-identity'
            else:
                column=next(x for x in frame if x.startswith('beta_mle_monotone__') and frame[x].notna().all())
                frame.loc[0,column]=float(frame.loc[0,column])*.9
            frame.to_csv(path,index=False,compression='gzip')
        elif attack in ['cluster','weight']:
            path=target/'pooled.json';records=json.loads(path.read_text())
            record=next(x for x in records if x['cluster_summaries'])
            if attack=='cluster':record['cluster_summaries'][0]['dataset']='forged-source'
            else:record['cluster_summaries'][0]['weight']*=.8
            path.write_text(json.dumps(records,sort_keys=True,allow_nan=False))
        elif attack=='input_source':
            path=target/'input_hashes.json';records=json.loads(path.read_text())
            name=next(x for x in records if x.endswith('_calibration.csv.gz'))
            records.pop(name);replacement=name.replace('_calibration.csv.gz','.csv.gz')
            records[replacement]=digest(ROOT/replacement)
            path.write_text(json.dumps(records,sort_keys=True,allow_nan=False))
        else:
            path=target/({'pool_membership':'pool_membership.csv','source_effect':'pooled_source_effects.csv','metric':'metrics.csv'}[attack]);frame=read(path)
            if attack=='pool_membership':frame.loc[0,'included']=not bool(frame.loc[0,'included'])
            elif attack=='source_effect':frame.loc[0,'delta_brier']+=.1
            else:frame.loc[0,'brier']+=.1
            frame.to_csv(path,index=False)
        inventory=json.loads((target/'result_hashes.json').read_text())
        (target/'result_hashes.json').write_text(json.dumps({name:digest(target/name) for name in inventory},sort_keys=True))
        # The attack has repaired every ordinary file hash. A numerical or
        # identity check, rather than a stale hash, must reject the result.
        assert all(digest(target/name)==sha for name,sha in json.loads((target/'result_hashes.json').read_text()).items())
        try:
            verify(target,check_sources=check_sources,check_protocol=check_protocol)
        except (AssertionError,KeyError,ValueError) as error:
            outcomes.append(dict(attack=attack,all_result_hashes_repaired=True,rejected=True,reason=str(error)[:300]))
        else:raise AssertionError('Rehashed attack escaped verification: '+attack)
        shutil.rmtree(target)
    report=dict(valid_run_passed_first=True,baseline=original,attacks=outcomes,all_attacks_rejected=True)
    (destination/'adversarial_report.json').write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+'\n')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',required=True,type=Path)
    parser.add_argument('--write-report',action='store_true')
    args=parser.parse_args();print(json.dumps(verify(args.run,write_report=args.write_report),indent=2))
