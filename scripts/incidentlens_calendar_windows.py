"""Calendar-reserved calibration windows, one new fixed GB per temporal context."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import warnings

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits
import incidentlens_horizon as h
from incidentlens_calibration_controls import digest,tree_hashes,write_json
from incidentlens.data.loader import load_event_log
from incidentlens.features.builder import make_encoder
from incidentlens.evaluation.provenance import array_digest,frame_digest,json_digest

CONFIG=ROOT/'configs/incidentlens_calendar_windows_20261117.json'


def calendar_pools(cases,test_start,test_stop,windows=(7,14,28),reservation=28):
    test_start,test_stop=pd.Timestamp(test_start),pd.Timestamp(test_stop)
    cut=test_start-pd.Timedelta(days=reservation)
    train=h.case_ids(cases,cases.first_observed_at.lt(cut)&h.available_mask(cases,cut,'horizon_witness'))
    test=h.case_ids(cases,cases.first_observed_at.ge(test_start)&cases.first_observed_at.lt(test_stop)&cases.eligible&cases.y.notna())
    pools={}
    for days in windows:
        start=test_start-pd.Timedelta(days=days)
        if start < cut:
            raise ValueError('Calibration window reaches training arrivals')
        arrivals=cases.first_observed_at.ge(start)&cases.first_observed_at.lt(test_start)
        for rule in h.RULES:
            ids=h.case_ids(cases,arrivals&h.available_mask(cases,test_start,rule))
            assert set(ids).isdisjoint(train) and set(ids).isdisjoint(test)
            pools[(days,rule)]=ids
    assert set(train).isdisjoint(test)
    return cut,train,test,pools


def calibrate(y,p,pt):
    y,p,pt=np.asarray(y,int),np.asarray(p,float),np.asarray(pt,float)
    m=dict(n_cal=len(y),positive_cal=int(y.sum()))
    if len(y)<30 or len(np.unique(y))<2:
        return None,dict(m,status='insufficient_calibration_support')
    clip=lambda x: np.log(np.clip(x,1e-6,1-1e-6)/(1-np.clip(x,1e-6,1-1e-6)))
    with warnings.catch_warnings(record=True) as caught,threadpool_limits(limits=1):
        warnings.simplefilter('always',ConvergenceWarning)
        fitted=LogisticRegression(C=1,max_iter=2000).fit(clip(p)[:,None],y)
    a,b=float(fitted.coef_[0,0]),float(fitted.intercept_[0])
    status=('calibration_nonconverged' if any(issubclass(w.category,ConvergenceWarning) for w in caught)
            else 'nonpositive_calibration_slope' if a<=0 else 'ok')
    m.update(status=status,slope=a,intercept=b)
    return (fitted.predict_proba(clip(pt)[:,None])[:,1] if status=='ok' else None),m


def week_stats(first):
    counts=pd.to_datetime(first).dt.to_period('W').astype(str).value_counts()
    return dict(occupied_weeks=len(counts),max_week_fraction=float(counts.max()/counts.sum()) if len(counts) else None,
                concentration_effective_weeks=float(counts.sum()**2/(counts**2).sum()) if len(counts) else None)


def training_status(y):
    return 'ok' if len(y)>=30 and len(np.unique(y))==2 else 'insufficient_training_support'


def run(out,protocol,baselines):
    contexts,cohorts,metrics,contrasts,weeks=[],[],[],[],[]
    attempts=successes=0
    (out/'predictions').mkdir()
    for ds in protocol['datasets']:
        base,bm=baselines[ds]
        cfg=bm['configs'][ds]
        raw=load_event_log(cfg)
        assert raw.dataset_hash==bm['data_hashes'][ds]
        frame=None
        for horizon in protocol['horizons']:
            cases=h.observed_cases(raw,bm['protocol']['terminal_states'][ds],horizon)
            if frame is None:
                frame=h.snapshot(raw,cases,cfg,ds)
            for fold in protocol['folds']:
                oldkey=f'{ds}_{fold}_h{horizon}_horizon_witness_dynamic'
                oldmeta=json.loads((base/'predictions'/f'{oldkey}.meta.json').read_text())
                oldpred=pd.read_csv(base/'predictions'/f'{oldkey}.csv.gz',dtype={'incident_id':str}).set_index('incident_id')
                start,stop=pd.Timestamp(oldmeta['calibration_end']),pd.Timestamp(oldmeta['test_stop'])
                cut,tr,te,pools=calendar_pools(cases,start,stop,protocol['windows_days'],protocol['reservation_days'])
                assert te.equals(oldpred.index) and np.array_equal(oldpred.y,cases.loc[te,'y'].to_numpy(int))
                y,ytr=cases.loc[te,'y'].to_numpy(int),cases.loc[tr,'y'].to_numpy(int)
                status=training_status(ytr)
                key=f'{ds}_{fold}_h{horizon}'
                common=dict(dataset=ds,fold=fold,horizon=horizon)
                meta=dict(**common,key=key,status=status,train_cut=str(cut),test_start=str(start),test_stop=str(stop),
                          original_metadata_sha256=digest(base/'predictions'/f'{oldkey}.meta.json'),
                          train_ids=tr.tolist(),test_ids=te.tolist(),train_frame_sha256=frame_digest(frame.loc[tr]),
                          test_frame_sha256=frame_digest(frame.loc[te]),train_labels_sha256=frame_digest(cases.loc[tr,'y']),
                          features=frame.columns.tolist(),model_params=protocol['model'],calibration=[])
                testframe=cases.loc[te,['decision_at','deadline_at','y']].copy()
                prior=float(ytr.mean()) if len(ytr) else None
                rawp=None
                union=pd.Index(sorted(set().union(*(set(ids) for ids in pools.values()))),name='incident_id')
                cp=pd.Series(index=union,dtype=float)
                if status=='ok':
                    enc=make_encoder(cfg).fit(frame.loc[tr])
                    x,names=enc.transform(frame.loc[tr]);xt,_=enc.transform(frame.loc[te]);xc,_=enc.transform(frame.loc[union])
                    x,xt,xc=[np.nan_to_num(a) for a in [x,xt,xc]]
                    meta.update(encoded_names=names,encoded_train_sha256=array_digest(x),encoded_test_sha256=array_digest(xt),
                                encoded_calibration_sha256=array_digest(xc),calibration_union_ids=union.tolist())
                    model=HistGradientBoostingClassifier(**protocol['model'])
                    attempts+=1
                    with threadpool_limits(limits=1):
                        model.fit(x,ytr)
                        rawp=model.predict_proba(xt)[:,1]
                        if len(union):
                            cp[:]=model.predict_proba(xc)[:,1]
                    successes+=1
                    testframe['raw']=rawp
                if prior is not None:
                    testframe['training_prior']=prior
                for variant,p in [('raw',rawp),('training_prior',np.full(len(y),prior) if prior is not None else None)]:
                    row=dict(**common,window_days=0,rule='none',variant=variant,
                             status='ok' if p is not None else status if variant=='raw' else 'empty_training_pool')
                    if p is not None:
                        row.update(h.score_metrics(y,p))
                    metrics.append(row)
                for phase,ids in [('train',tr),('test',te)]:
                    weeks.append(dict(**common,phase=phase,window_days=0,rule='none',n=len(ids),**week_stats(cases.loc[ids,'first_observed_at'])))
                calrows=[]
                for days in protocol['windows_days']:
                    probs={}
                    for rule in protocol['rules']:
                        ids=pools[(days,rule)]
                        cy=cases.loc[ids,'y'].to_numpy(int)
                        if rawp is None:
                            p,cm=None,dict(status='classifier_unavailable',n_cal=len(ids),positive_cal=int(cy.sum()))
                        else:
                            p,cm=calibrate(cy,cp.loc[ids].to_numpy(float),rawp)
                        cohort=dict(**common,window_days=days,rule=rule,window_start=str(start-pd.Timedelta(days=days)),
                                    window_stop=str(start),n_cal=len(ids),positive_cal=int(cy.sum()),
                                    candidate_n=int((cases.eligible&cases.deadline_at.lt(start)&cases.first_observed_at.ge(start-pd.Timedelta(days=days))&cases.first_observed_at.lt(start)).sum()))
                        candidate=cases.eligible&cases.deadline_at.lt(start)&cases.first_observed_at.ge(start-pd.Timedelta(days=days))&cases.first_observed_at.lt(start)
                        cohort.update(unknown_label_n=int((candidate&cases.y.isna()).sum()),
                                      late_evidence_n=int((candidate&cases.y.notna()&~cases.label_available_at.lt(start)).sum()))
                        cohorts.append(cohort)
                        meta['calibration'].append(dict(window_days=days,rule=rule,ids=ids.tolist(),labels_sha256=frame_digest(cases.loc[ids,'y']),
                                                        frame_sha256=frame_digest(frame.loc[ids]),**cm))
                        row=dict(**common,window_days=days,rule=rule,variant='calibrated',**cm)
                        if p is not None:
                            probs[rule]=p
                            testframe[f'p_w{days}_{rule}']=p
                            row.update(h.score_metrics(y,p))
                        metrics.append(row)
                        weeks.append(dict(**common,phase='calibration',window_days=days,rule=rule,n=len(ids),**week_stats(cases.loc[ids,'first_observed_at'])))
                        calrows.extend(dict(window_days=days,rule=rule,incident_id=i,y=int(cases.loc[i,'y']),p=float(cp.loc[i]) if rawp is not None else None) for i in ids)
                    for ref in ['terminal_observed','trace_complete']:
                        row=dict(**common,window_days=days,reference=ref,status='ok' if ref in probs and 'horizon_witness' in probs else 'unsupported_comparison')
                        if row['status']=='ok':
                            row['delta_brier']=float(np.mean((probs['horizon_witness']-y)**2-(probs[ref]-y)**2))
                        contrasts.append(row)
                ppath=out/'predictions'/f'{key}.csv.gz'
                cpath=out/'predictions'/f'{key}_calibration.csv.gz'
                testframe.to_csv(ppath,compression='gzip')
                pd.DataFrame(calrows,columns=['window_days','rule','incident_id','y','p']).to_csv(cpath,index=False,compression='gzip')
                meta.update(prediction_sha256=digest(ppath),calibration_sha256=digest(cpath))
                meta['fingerprint']=json_digest(meta)
                write_json(out/'predictions'/f'{key}.meta.json',meta)
                contexts.append(dict(**common,key=key,status=status,train_cut=str(cut),test_start=str(start),test_stop=str(stop),
                                     n_train=len(tr),positive_train=int(ytr.sum()),n_test=len(te),
                                     eligible_test_n=int((cases.eligible&cases.first_observed_at.ge(start)&cases.first_observed_at.lt(stop)).sum()),
                                     unknown_test_n=int((cases.eligible&cases.first_observed_at.ge(start)&cases.first_observed_at.lt(stop)&cases.y.isna()).sum()),
                                     classifier_fit_attempted=status=='ok',classifier_fit_successful=status=='ok',
                                     encoder_fit_attempted=status=='ok',metadata_fingerprint=meta['fingerprint']))
                print(key,status,'train',len(tr),'test',len(te),flush=True)
    records=dict(contexts=contexts,cohorts=cohorts,metrics=metrics,contrasts=contrasts,week_concentration=weeks)
    for name,rows in records.items():
        pd.DataFrame(rows).to_csv(out/f'{name}.csv',index=False)
    return dict(context_opportunities=len(contexts),encoder_fits=attempts,classifier_fit_attempts=attempts,
                successful_classifier_fits=successes,skipped_unsupported_contexts=len(contexts)-attempts,
                grid_rows={k:len(v) for k,v in records.items()})


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--out',default='outputs/incidentlens_calendar_windows_20261117')
    out=ROOT/parser.parse_args().out
    if out.exists():
        raise ValueError('Immutable run exists; choose a new directory')
    protocol=json.loads(CONFIG.read_text())
    baselines={}
    for folder in ['incidentlens_horizon_20261117','incidentlens_external_helpdesk_20261117']:
        base=ROOT/'outputs'/folder;bm=json.loads((base/'manifest.json').read_text())
        assert bm['protocol']['decision_hours_after_first_observed_record']==1
        for ds in bm['configs']:
            baselines[ds]=(base,bm)
    hashes=tree_hashes(protocol['preservation_roots'])
    source_files=[Path(__file__),CONFIG,ROOT/'scripts/verify_incidentlens_calendar_windows.py',ROOT/'tests/test_incidentlens_calendar_windows.py',ROOT/'scripts/incidentlens_horizon.py',ROOT/'scripts/incidentlens_calibration_controls.py']
    source_files+=list((ROOT/'src/incidentlens').rglob('*.py'))
    source_files += [ROOT/'scripts/run_incidentlens_audit.py',ROOT/'scripts/evaluate_incidentlens_hourly.py']
    sources={str(p.relative_to(ROOT)):digest(p) for p in source_files}
    data={ds:dict(path=bm['configs'][ds]['dataset']['path'],sha256=bm['data_hashes'][ds]) for ds,(_,bm) in baselines.items()}
    for info in data.values():
        assert digest(ROOT/info['path'])==info['sha256']
    out.mkdir(parents=True)
    write_json(out/'manifest.json',dict(protocol=protocol,source_hashes=sources,immutable_input_tree=hashes,data=data,runtime=h.runtime_signature()))
    write_json(out/'STARTED.json',dict(manifest_sha256=digest(out/'manifest.json')))
    counts=run(out,protocol,baselines)
    assert hashes==tree_hashes(protocol['preservation_roots'])
    write_json(out/'COMPLETE.json',dict(**counts,prior_runs_unchanged=True))


if __name__=='__main__':
    main()
