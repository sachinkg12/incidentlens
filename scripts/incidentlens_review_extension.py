"""Recover original scores, compare all-arrival EM and hypothetical timer labels.

Original output trees are read-only. Recovery is accepted only if the fitted
objects reproduce all saved raw calibration/test scores and their provenance.
"""
from pathlib import Path
import argparse
import itertools
import json
import sys
import joblib
import shutil

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'src')]
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
import incidentlens_horizon_v3 as h
import incidentlens_prior_shift as prior
import incidentlens_calibration_controls as controls
from incidentlens.data.loader import load_event_log
from incidentlens.features.builder import make_encoder
from incidentlens.evaluation.provenance import digest_file,frame_digest,json_digest,write_json_atomic
from run_incidentlens_audit import runtime_signature

CONFIG=ROOT/'configs/incidentlens_review_extension_20261118.json'
OLD_PRIOR=ROOT/'outputs/incidentlens_prior_shift_20261118_v1'


def all_arrival_ids(cases,start,cutoff):
    """No outcomes, evidence times, or future test values enter membership."""
    mask=cases.eligible & cases.first_observed_at.ge(pd.Timestamp(start))
    mask &= cases.first_observed_at.lt(pd.Timestamp(cutoff)) & cases.deadline_at.lt(pd.Timestamp(cutoff))
    return h.case_ids(cases,mask)


def hypothetical_labels(cases,ids,cutoff):
    """Hypothesis only; this does not modify unknown historical outcomes."""
    c=cases.loc[ids]
    if not c.deadline_at.lt(pd.Timestamp(cutoff)).all():raise ValueError('Unmatured deadline')
    return (~c.first_terminal_at.le(c.deadline_at)).astype(int)


def require_match(a,b,protocol):
    assert np.asarray(a).shape==np.asarray(b).shape
    assert np.isfinite(np.asarray(a,float)).all() and np.isfinite(np.asarray(b,float)).all()
    np.testing.assert_allclose(np.asarray(a,float),np.asarray(b,float),
        rtol=protocol['recovery_rtol'],atol=protocol['recovery_atol'])
    return float(np.max(np.abs(np.asarray(a,float)-np.asarray(b,float)))) if len(a) else 0.


def validate_saved(base,key,pred,meta,protocol):
    assert digest_file(base/'predictions'/f'{key}.csv.gz')==meta['prediction_sha256']
    assert digest_file(base/'predictions'/f'{key}_calibration.csv.gz')==meta['calibration_sha256']
    assert json_digest({k:v for k,v in meta.items() if k!='fingerprint'})==meta['fingerprint']
    for rule in h.RULES:
        cm=meta['calibration'][rule]
        if cm['status']=='ok':require_match(pred['p_cal_'+rule],expit(cm['slope']*controls.input_z(pred.p)+cm['intercept']),protocol)


def recover(raw,frame,cfg,ds,fold,horizon,protocol):
    base,run,key,_=controls.source_paths(ds,'gb',fold,horizon)
    pred,cal,meta,_,saved_cases=controls.load_setting(ds,'gb',fold,horizon)
    manifest=json.loads((base/'manifest.json').read_text())
    validate_saved(base,key,pred,meta,protocol)
    for name,sha in {**manifest['runtime']['source_hashes'],**manifest['horizon_sources'],**manifest.get('helper_sources',{})}.items():assert digest_file(ROOT/name)==sha,name
    assert runtime_signature()['versions']==manifest['runtime']['versions']
    assert digest_file(ROOT/cfg['dataset']['path'])==manifest['data_hashes'][ds]
    cases=h.observed_cases(raw,manifest['protocol']['terminal_states'][ds],horizon,h.decision_hours(manifest['protocol']))
    cases.index.name='incident_id'
    assert cases.index.tolist()==saved_cases.index.tolist()
    assert cases.eligible.tolist()==saved_cases.eligible.tolist()
    assert cases.y.astype('string').fillna('unknown').tolist()==saved_cases.y.astype('Int64').astype('string').fillna('unknown').tolist()
    cut,end,stop=[pd.Timestamp(meta[n]) for n in ['train_cut','calibration_end','test_stop']]
    train=h.case_ids(cases,cases.first_observed_at.lt(cut)&h.available_mask(cases,cut,'horizon_witness'))
    test=h.case_ids(cases,cases.first_observed_at.ge(end)&cases.first_observed_at.lt(stop)&cases.eligible&cases.y.notna())
    assert train.tolist()==meta['train_ids'] and test.tolist()==pred.index.tolist()
    features=h.selected_frame(frame,'dynamic')
    assert list(features)==meta['features']
    assert frame_digest(features.loc[train])==meta['train_frame_sha256']
    assert frame_digest(features.loc[test])==meta['test_frame_sha256']
    assert frame_digest(cases.loc[train,'y'])==meta['train_labels_sha256']
    encoder=make_encoder(cfg).fit(features.loc[train])
    xt,names=encoder.transform(features.loc[train]);xte,_=encoder.transform(features.loc[test])
    assert names==meta['encoded_names']
    model=HistGradientBoostingClassifier(**meta['model_params'])
    with threadpool_limits(limits=1):
        model.fit(np.nan_to_num(xt),cases.loc[train,'y'].to_numpy(int))
        score_test=model.predict_proba(np.nan_to_num(xte))[:,1]
    test_error=require_match(score_test,pred.p,protocol)
    ids=all_arrival_ids(cases,cut,end)
    xall,_=encoder.transform(features.loc[ids])
    with threadpool_limits(limits=1):score_all=model.predict_proba(np.nan_to_num(xall))[:,1] if len(ids) else np.array([])
    lookup=pd.Series(score_all,index=ids)
    cal_error=0.
    for rule in h.RULES:
        pool=h.case_ids(cases,cases.first_observed_at.ge(cut)&cases.first_observed_at.lt(end)&h.available_mask(cases,end,rule))
        assert pool.tolist()==meta['calibration'][rule]['ids']
        c=cal[cal.rule.eq(rule)]
        assert pool.tolist()==c.incident_id.tolist()
        assert np.array_equal(c.y.to_numpy(int),cases.loc[pool,'y'].to_numpy(int))
        assert frame_digest(cases.loc[pool,'y'])==meta['calibration'][rule]['labels_sha256']
        cal_error=max(cal_error,require_match(lookup.loc[pool],c.p,protocol))
    # Unseen scores are returned only after every original score/cohort check.
    scores=cases.loc[ids,['first_observed_at','decision_at','deadline_at','label_available_at','first_terminal_at','y']].copy()
    scores['raw']=score_all
    scores['assumed_complete_label']=hypothetical_labels(cases,ids,end)
    known=scores.y.notna()
    assert np.array_equal(scores.loc[known,'assumed_complete_label'],scores.loc[known,'y'].to_numpy(int))
    record=dict(dataset=ds,fold=fold,horizon=horizon,key=f'{ds}_{fold}_h{horizon}',
        train_n=len(train),test_n=len(test),reference_n=len(ids),reference_export_unknown=int((~known).sum()),
        reference_without_cutoff_evidence=int((~(known & scores.label_available_at.lt(end))).sum()),
        max_test_probability_error=test_error,max_calibration_probability_error=cal_error,
        saved_calibration_rows=len(cal),original_key=key,original_base=str(base.relative_to(ROOT)),
        train_cut=str(cut),calibration_end=str(end),test_stop=str(stop),all_checks_passed=True)
    return scores,pred,cal,meta,model,encoder,record


def compare(scores,pred,cal,meta,em_settings):
    source=cal[cal.rule.eq('terminal_observed')]
    sm=meta['calibration']['terminal_observed']
    values={'raw':pred.p.to_numpy(float)}
    statuses={'raw':'ok'}
    for rule,name in [('terminal_observed','terminal'),('horizon_witness','followup')]:
        status=meta['calibration'][rule]['status'];statuses[name]=status
        if status=='ok':values[name]=pred['p_cal_'+rule].to_numpy(float)
    source_prior=float(source.y.mean()) if len(source) else None
    if sm['status']=='ok':
        ref=expit(sm['slope']*controls.input_z(scores.raw)+sm['intercept'])
        est=prior.estimate_prior(ref,source_prior,em_settings)
        statuses['em_all_arrivals']=est['status']
        if est['status'] in prior.GOOD:
            values['em_all_arrivals']=prior.correction(values['terminal'],source_prior,est['estimated_prior'],em_settings['epsilon'])
    else:
        est={'status':'source_map_'+sm['status'],'estimated_prior':None,'iterations':0}
        statuses['em_all_arrivals']=est['status']
    timer,fit=h.sigmoid(scores.assumed_complete_label.to_numpy(int),scores.raw.to_numpy(float),pred.p.to_numpy(float))
    statuses['timer_assuming_complete_records']=fit['status']
    if timer is not None:values['timer_assuming_complete_records']=timer
    output=pd.DataFrame({'incident_id':pred.index,'y':pred.y.to_numpy(int),**values})
    rows=[]
    for name,status in statuses.items():
        row=dict(variant=name,status=status,n_test=len(pred))
        if name in values:row.update(controls.metrics(pred.y.to_numpy(int),values[name]))
        rows.append(row)
    return output,rows,dict(source_prior=source_prior,em=est,timer_fit=fit)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',required=True,type=Path);parser.add_argument('--pilot',action='store_true')
    args=parser.parse_args();out=args.out.resolve();assert not out.exists()
    protocol=json.loads(CONFIG.read_text());em=json.loads(prior.CONFIG.read_text())['em']
    grid=[('uci',24,'f70')] if args.pilot else list(itertools.product(protocol['datasets'],protocol['horizons'],protocol['folds']))
    sources=[Path(__file__),CONFIG,ROOT/'scripts/verify_incidentlens_review_extension.py',ROOT/'scripts/verify_incidentlens_prior_shift.py',ROOT/'tests/test_incidentlens_review_extension.py',ROOT/'scripts/incidentlens_prior_shift.py',ROOT/'scripts/incidentlens_horizon_v3.py',ROOT/'scripts/incidentlens_calibration_controls.py']
    out.mkdir(parents=True)
    (out/'frozen_sources').mkdir()
    for f in sources:shutil.copy2(f,out/'frozen_sources'/f.name)
    manifest=dict(protocol=protocol,em_settings=em,grid=grid,pilot=args.pilot,
        source_hashes={str(f.relative_to(ROOT)):digest_file(f) for f in sources},runtime=runtime_signature())
    write_json_atomic(out/'manifest.json',manifest)
    write_json_atomic(out/'STARTED.json',dict(manifest_sha256=digest_file(out/'manifest.json')))
    for folder in ['scores','predictions','models','contexts']:(out/folder).mkdir()
    metrics=[];records=[];input_hashes={};loaded={}
    for ds,horizon,fold in grid:
        base,_,original_key,_=controls.source_paths(ds,'gb',fold,horizon)
        bm=json.loads((base/'manifest.json').read_text());cfg=bm['configs'][ds]
        if ds not in loaded:
            raw=load_event_log(cfg)
            fc=h.observed_cases(raw,bm['protocol']['terminal_states'][ds],bm['protocol']['horizons_hours'][0],h.decision_hours(bm['protocol']))
            loaded[ds]=(raw,h.snapshot(raw,fc,cfg,ds))
        raw,frame=loaded[ds]
        scores,pred,cal,meta,model,encoder,record=recover(raw,frame,cfg,ds,fold,horizon,protocol)
        output,rows,detail=compare(scores,pred,cal,meta,em)
        key=record['key'];record.update(detail)
        prior_hashes=json.loads((OLD_PRIOR/'result_hashes.json').read_text())
        for rel in ['contexts.csv',f'predictions/{key}.csv.gz']:assert digest_file(OLD_PRIOR/rel)==prior_hashes[rel]
        original_prior=pd.read_csv(OLD_PRIOR/'predictions'/f'{key}.csv.gz',dtype={'incident_id':str})
        np.testing.assert_array_equal(original_prior.y,pred.y)
        require_match(original_prior.raw,pred.p,protocol)
        assert original_prior.incident_id.tolist()==pred.index.tolist()
        old_context=pd.read_csv(OLD_PRIOR/'contexts.csv').set_index('key').loc[key]
        record['em_followup_reference_status']=old_context.em_status
        if 'terminal_corrected_em' in original_prior:
            output['em_followup_reference']=original_prior.terminal_corrected_em
            rows.append(dict(variant='em_followup_reference',status='ok',**controls.metrics(pred.y.to_numpy(int),original_prior.terminal_corrected_em.to_numpy())))
        else:rows.append(dict(variant='em_followup_reference',status=old_context.em_status,n_test=len(pred)))
        scores.to_csv(out/'scores'/f'{key}.csv.gz',compression='gzip')
        output.to_csv(out/'predictions'/f'{key}.csv.gz',index=False,compression='gzip')
        joblib.dump(dict(model=model,encoder=encoder),out/'models'/f'{key}.joblib',compress=3)
        write_json_atomic(out/'contexts'/f'{key}.json',record)
        metrics.extend(dict(dataset=ds,horizon=horizon,fold=fold,key=key,**r) for r in rows);records.append(record)
        for f in [base/'manifest.json',base/f'{ds}_h{horizon}_cases.csv.gz',*(base/'predictions'/f'{original_key}{s}' for s in ['.csv.gz','_calibration.csv.gz','.meta.json']),OLD_PRIOR/'predictions'/f'{key}.csv.gz',OLD_PRIOR/'contexts.csv',OLD_PRIOR/'result_hashes.json',OLD_PRIOR/'manifest.json',OLD_PRIOR/'verification.json']:
            input_hashes[str(f.relative_to(ROOT))]=digest_file(f)
        print('Recovered and compared',key,'n=',len(scores),'unknown=',record['reference_without_cutoff_evidence'],'max_error=',record['max_test_probability_error'],flush=True)
    pd.DataFrame(metrics).to_csv(out/'metrics.csv',index=False)
    pd.json_normalize(records).to_csv(out/'contexts.csv',index=False)
    write_json_atomic(out/'input_hashes.json',input_hashes)
    write_json_atomic(out/'result_hashes.json',{str(f.relative_to(out)):digest_file(f) for f in sorted(out.rglob('*')) if f.is_file()})
    write_json_atomic(out/'COMPLETE.json',dict(contexts=len(grid),reconstruction_fits=len(grid),new_independent_classifier_fits=0,pilot=args.pilot))
    print('COMPLETE',out,flush=True)


if __name__=='__main__':main()
