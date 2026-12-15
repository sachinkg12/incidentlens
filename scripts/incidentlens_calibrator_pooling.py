"""Saved-score calibrator sensitivity and explicitly weighted pooled comparisons.

Writes a new run directory only; never trains a classifier or edits a paper.
"""
from pathlib import Path
import argparse,itertools,json,shutil,sys
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from calibration_families import fit,predict,METHODS,EPSILON,MIN_CASES,MAX_ITERATIONS,KKT_TOLERANCE
from pooled_calibration import paired_brier_data,pooled_estimate,leave_one_dataset_out
from incidentlens.evaluation.provenance import digest_file,json_digest,write_json_atomic
from run_incidentlens_audit import runtime_signature
CONFIG=ROOT/'configs/incidentlens_calibrator_pooling_20261119.json'


def read(path):return pd.read_csv(path,dtype={'incident_id':str},float_precision='round_trip')


def base_path(ds):return ROOT/('outputs/incidentlens_external_helpdesk_20261117' if ds=='external_helpdesk' else 'outputs/incidentlens_horizon_20261117')


def load_context(ds,horizon,fold,cohort,window,inputs):
    base=base_path(ds);key=f'{ds}_{fold}_h{horizon}'
    run=base if cohort=='original' else ROOT/'outputs/incidentlens_calendar_windows_20261117_v3'
    stem=key+'_horizon_witness_dynamic' if cohort=='original' else key
    pp=run/'predictions'/f'{stem}.csv.gz';cp=run/'predictions'/f'{stem}_calibration.csv.gz';mp=run/'predictions'/f'{stem}.meta.json'
    cf=base/f'{ds}_h{horizon}_cases.csv.gz'
    for f in [pp,cp,mp,cf]:inputs[str(f.relative_to(ROOT))]=digest_file(f)
    meta=json.loads(mp.read_text());assert meta['prediction_sha256']==digest_file(pp)
    assert meta['calibration_sha256']==digest_file(cp)
    assert json_digest({k:v for k,v in meta.items() if k!='fingerprint'})==meta['fingerprint']
    pred=read(pp).set_index('incident_id');cal=read(cp);cases=read(cf).set_index('incident_id')
    assert pred.index.is_unique and cases.index.is_unique
    for col in ['first_observed_at','decision_at','deadline_at','first_terminal_at','last_record_at','label_available_at']:
        cases[col]=pd.to_datetime(cases[col],format='mixed')
    start=pd.Timestamp(meta['train_cut']) if cohort=='original' else pd.Timestamp(meta['test_start'])-pd.Timedelta(days=window)
    cutoff=pd.Timestamp(meta['calibration_end'] if cohort=='original' else meta['test_start'])
    stop=pd.Timestamp(meta['test_stop'])
    test=cases.eligible & cases.y.notna() & cases.first_observed_at.ge(cutoff) & cases.first_observed_at.lt(stop)
    assert cases.loc[test].sort_values('decision_at',kind='mergesort').index.tolist()==pred.index.tolist()
    if 'test_ids' in meta:assert pred.index.tolist()==meta['test_ids']
    np.testing.assert_array_equal(cases.loc[pred.index,'y'].to_numpy(int),pred.y.to_numpy(int))
    raw=pred.p.to_numpy(float) if cohort=='original' else pred.raw.to_numpy(float)
    assert np.isfinite(raw).all() and ((raw>=0)&(raw<=1)).all()
    if cohort=='calendar':cal=cal[cal.window_days.eq(window)].copy()
    maps={r:meta['calibration'][r] for r in ['trace_complete','terminal_observed','horizon_witness']} if cohort=='original' else {x['rule']:x for x in meta['calibration'] if x['window_days']==window}
    pools={};saved={}
    for rule in maps:
        mask=cases.eligible & cases.y.notna() & cases.first_observed_at.ge(start) & cases.first_observed_at.lt(cutoff)
        mask &= cases.deadline_at.lt(cutoff) & cases.label_available_at.lt(cutoff)
        if rule in ['terminal_observed','trace_complete']:mask &= cases.first_terminal_at.lt(cutoff)
        if rule=='trace_complete':mask &= cases.last_record_at.lt(cutoff)
        pool=cal[cal.rule.eq(rule)].copy()
        assert pool.incident_id.is_unique
        assert cases.loc[mask].sort_values('decision_at',kind='mergesort').index.tolist()==pool.incident_id.tolist()
        if cohort=='original':assert pool.incident_id.tolist()==maps[rule]['ids']
        assert set(pool.incident_id).isdisjoint(pred.index)
        np.testing.assert_array_equal(pool.y.to_numpy(int),cases.loc[pool.incident_id,'y'].to_numpy(int))
        assert maps[rule].get('n_cal',len(pool))==len(pool)
        col='p_cal_'+rule if cohort=='original' else f'p_w{window}_{rule}'
        old=pred[col].to_numpy(float) if col in pred else np.full(len(pred),np.nan)
        if maps[rule]['status']=='ok':
            assert col in pred
            reconstructed=expit(maps[rule]['slope']*np.log(np.clip(raw,1e-6,1-1e-6)/(1-np.clip(raw,1e-6,1-1e-6)))+maps[rule]['intercept'])
            np.testing.assert_allclose(old,reconstructed,rtol=0,atol=2e-13)
            saved[rule]=old
        else:assert np.isnan(old).all()
        pools[rule]=pool
    combined=pd.concat(list(pools.values()),ignore_index=True)
    if len(combined):
        assert combined.groupby('incident_id').y.nunique().max()==1
        ranges=combined.groupby('incident_id').p.agg(['min','max']);assert ((ranges['max']-ranges['min']).abs()<2e-14).all()
    assert set(pools['trace_complete'].incident_id)<=set(pools['terminal_observed'].incident_id)<=set(pools['horizon_witness'].incident_id)
    identity=pd.DataFrame(dict(incident_id=pred.index,y=pred.y.to_numpy(int),raw=raw,first_observed_at=cases.loc[pred.index,'first_observed_at'].astype(str).to_numpy()))
    return identity,pools,maps,saved,dict(train_cut=str(meta['train_cut']),calibration_start=str(start),cutoff=str(cutoff),test_stop=str(stop),n_test=len(pred))


def metric(y,p):
    q=np.clip(p,1e-15,1-1e-15)
    return dict(brier=float(np.mean((p-y)**2)),logloss=float(-np.mean(y*np.log(q)+(1-y)*np.log1p(-q))),mean_probability=float(p.mean()),prevalence=float(y.mean()),auroc=float(roc_auc_score(y,p)) if len(np.unique(y))==2 else None)


def make_pooling(out,metrics,config):
    methods=[config['saved_reference'],*config['new_calibrators']];records=[];loo=[];by_source=[];members=[]
    for cohort,window in [('original',0),*[('calendar',w) for w in config['calendar_windows_days']]]:
        print('Pooling',cohort,'window',window,flush=True)
        prediction_cache={}
        met=metrics[metrics.cohort.eq(cohort)&metrics.window_days.eq(window)]
        eligible={}
        for method in methods:
            sm=met[met.calibrator.eq(method)&met.rule.isin(['terminal_observed','horizon_witness'])]
            supported=sm.pivot(index='context',columns='rule',values='status').eq('ok').all(axis=1)
            eligible[method]=set(supported.index[supported])
        common=set.intersection(*eligible.values())
        for method,panel,horizon in itertools.product(methods,config['pooling']['support_panels'],config['horizons']):
            selected=eligible[method] if panel=='family_pair' else common
            rows=[]
            for ctx in met.context.unique():
                cx=met[met.context.eq(ctx)].iloc[0]
                if cx.horizon!=horizon:continue
                included=ctx in selected
                members.append(dict(cohort=cohort,window_days=window,calibrator=method,support_panel=panel,horizon=horizon,context=ctx,dataset=cx.dataset,fold=cx.fold,included=included))
                if included:
                    if ctx not in prediction_cache:prediction_cache[ctx]=read(out/'predictions'/f'{ctx}.csv.gz')
                    p=prediction_cache[ctx].copy();p['dataset']=cx.dataset;p['horizon']=horizon;p['fold']=cx.fold
                    p=paired_brier_data(p,terminal_col=method+'__terminal_observed',followup_col=method+'__horizon_witness')
                    rows.append(p[['dataset','horizon','fold','incident_id','first_observed_at','delta']])
            data=pd.concat(rows,ignore_index=True) if rows else pd.DataFrame(columns=['dataset','horizon','fold','incident_id','first_observed_at','delta'])
            group=dict(cohort=cohort,window_days=window,calibrator=method,support_panel=panel,horizon=horizon,included_contexts=len(rows))
            for ds,sub in data.groupby('dataset',sort=True):by_source.append(dict(**group,dataset=ds,n_test=len(sub),n_contexts=sub.fold.nunique(),delta_brier=float(sub.delta.mean())))
            for weighting,clustering in itertools.product(config['pooling']['weightings'],config['pooling']['clustering']):
                result=pooled_estimate(data,weighting=weighting,clustering=clustering,confidence=config['pooling']['confidence']);result.update(group);records.append(result)
                if clustering=='dataset':
                    for rr in leave_one_dataset_out(data,weighting=weighting,clustering=clustering,confidence=config['pooling']['confidence']):rr.update(group);loo.append(rr)
    write_json_atomic(out/'pooled.json',records);write_json_atomic(out/'leave_one_dataset_out.json',loo)
    for filename,rows in [('pooled.csv',records),('leave_one_dataset_out.csv',loo)]:
        pd.DataFrame([{k:v for k,v in r.items() if not isinstance(v,(dict,list))} for r in rows]).to_csv(out/filename,index=False)
    pd.DataFrame(by_source).to_csv(out/'pooled_source_effects.csv',index=False);pd.DataFrame(members).to_csv(out/'pool_membership.csv',index=False)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',required=True,type=Path);ap.add_argument('--pilot',action='store_true');a=ap.parse_args()
    out=a.out.resolve();assert not out.exists();assert out.is_relative_to(ROOT/'outputs')
    config=json.loads(CONFIG.read_text())
    for name,value in {**config['existing_verified_input_anchors'],**config['saved_input_hashes']}.items():assert digest_file(ROOT/name)==value,name
    assert tuple(config['new_calibrators'])==METHODS
    assert (config['minimum_cases'],config['parameter_log_epsilon'],config['parametric_max_iterations'],config['parametric_kkt_tolerance'])==(MIN_CASES,EPSILON,MAX_ITERATIONS,KKT_TOLERANCE)
    contexts=[(ds,h,fold,cohort,w) for ds,h,fold in itertools.product(config['datasets'],config['horizons'],config['folds']) for cohort,w in [('original',0),*[('calendar',w) for w in config['calendar_windows_days']]]]
    if a.pilot:contexts=[x for x in contexts if x[0]=='uci' and x[1]==24 and x[2]=='f70']
    sources=[Path(__file__),CONFIG,ROOT/'scripts/calibration_families.py',ROOT/'scripts/pooled_calibration.py',ROOT/'tests/test_calibration_families.py',ROOT/'tests/test_pooled_calibration.py',ROOT/'scripts/verify_incidentlens_calibrator_pooling.py',ROOT/'tests/test_calibrator_pooling_verifier.py',ROOT/'src/incidentlens/evaluation/provenance.py',ROOT/'scripts/run_incidentlens_audit.py']
    out.mkdir();(out/'frozen_sources').mkdir();(out/'predictions').mkdir();(out/'maps').mkdir()
    for f in sources:shutil.copy2(f,out/'frozen_sources'/f.name)
    manifest=dict(protocol=config,pilot=a.pilot,contexts=contexts,source_hashes={str(f.relative_to(ROOT)):digest_file(f) for f in sources},runtime=runtime_signature())
    write_json_atomic(out/'manifest.json',manifest);write_json_atomic(out/'STARTED.json',dict(manifest_sha256=digest_file(out/'manifest.json')))
    inputs=dict(config['existing_verified_input_anchors']);allmetrics=[];allcontexts=[]
    verified=ROOT/'outputs/incidentlens_review_extension_20261118_v2'
    for f in [verified/'manifest.json',verified/'result_hashes.json',verified/'verification.json',verified/'input_hashes.json',ROOT/'outputs/incidentlens_calendar_windows_20261117_v3/manifest.json',ROOT/'outputs/incidentlens_calendar_windows_20261117_v3/verification.json']:
        inputs[str(f.relative_to(ROOT))]=digest_file(f)
    assert json.loads((verified/'verification.json').read_text())['all_checks_passed']
    assert json.loads((ROOT/'outputs/incidentlens_calendar_windows_20261117_v3/verification.json').read_text())['all_checks_passed']
    for name,value in json.loads((verified/'input_hashes.json').read_text()).items():assert digest_file(ROOT/name)==value,name
    with threadpool_limits(limits=1):
        for ds,horizon,fold,cohort,window in contexts:
            identity,pools,oldmaps,saved,detail=load_context(ds,horizon,fold,cohort,window,inputs)
            key=f'{cohort}_{ds}_{fold}_h{horizon}_w{window}';base=dict(context=key,dataset=ds,horizon=horizon,fold=fold,cohort=cohort,window_days=window,n_test=len(identity))
            y=identity.y.to_numpy(int);raw=identity.raw.to_numpy(float);maps={};allmetrics.append(dict(**base,calibrator='raw',rule='raw',status='ok',n_cal=0,positive_cal=0,**metric(y,raw)))
            for rule in config['rules']:
                pool=pools[rule];p=pool.p.to_numpy(float);yy=pool.y.to_numpy(int)
                reference=config['saved_reference'];model=dict(oldmaps[rule]);model['method']=reference
                maps[reference+'__'+rule]=model
                identity[reference+'__'+rule]=saved.get(rule,np.full(len(identity),np.nan))
                allmetrics.append(dict(**base,calibrator=reference,rule=rule,status=model['status'],n_cal=len(pool),positive_cal=int(yy.sum()),**(metric(y,saved[rule]) if rule in saved else {})))
                fitted={}
                for method in config['new_calibrators']:
                    model=fit(yy,p,method);fitted[method]=model
                    model['calibration_ids_sha256']=json_digest(pool.incident_id.tolist());model['distinct_scores']=int(np.unique(p).size)
                    model['test_below_calibration_range']=int((raw<p.min()).sum()) if len(p) else None;model['test_above_calibration_range']=int((raw>p.max()).sum()) if len(p) else None
                    cp=predict(model,raw);maps[method+'__'+rule]=model
                    identity[method+'__'+rule]=cp if cp is not None else np.full(len(identity),np.nan)
                    allmetrics.append(dict(**base,calibrator=method,rule=rule,status=model['status'],n_cal=len(pool),positive_cal=int(yy.sum()),constant=model.get('constant'),**(metric(y,cp) if cp is not None else {})))
                b=fitted['beta_mle_monotone'];s=fitted['sigmoid_mle_monotone']
                if b['status']==s['status']=='ok':assert b['objective']<=s['objective']+1e-7
            identity.to_csv(out/'predictions'/f'{key}.csv.gz',index=False,compression='gzip')
            write_json_atomic(out/'maps'/f'{key}.json',dict(context=base,timing=detail,maps=maps));allcontexts.append({**base,**detail})
            print('Calibrated',key,'n_test',len(identity),flush=True)
    m=pd.DataFrame(allmetrics);m.to_csv(out/'metrics.csv',index=False);pd.DataFrame(allcontexts).to_csv(out/'contexts.csv',index=False)
    make_pooling(out,m,config)
    write_json_atomic(out/'input_hashes.json',inputs)
    write_json_atomic(out/'result_hashes.json',{str(f.relative_to(out)):digest_file(f) for f in sorted(out.rglob('*')) if f.is_file()})
    write_json_atomic(out/'COMPLETE.json',dict(contexts=len(contexts),new_calibration_attempts=len(contexts)*9,saved_reference_maps=len(contexts)*3,classifier_fits=0,pilot=a.pilot))
    print('COMPLETE',out,flush=True)


if __name__=='__main__':main()
