"""Independent raw-source/cutoff/grid/map verification and all-context GB refits."""
from __future__ import annotations
import argparse
import itertools
import json
from pathlib import Path
import sys
import warnings

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import roc_auc_score,average_precision_score
from threadpoolctl import threadpool_limits
import incidentlens_horizon as h
from incidentlens.data.loader import load_event_log
from incidentlens.features.builder import make_encoder
from incidentlens.evaluation.provenance import array_digest,frame_digest,json_digest
from incidentlens_calibration_controls import digest,tree_hashes,write_json


def reconstruct_source(raw,states,horizon):
    """Source reconstruction independent of observed_cases and calendar_pools."""
    ev=raw.events
    first=ev.groupby('incident_id',sort=False).head(1).set_index('incident_id')
    ids=first.index
    start=first.sys_updated_at
    decision=start+pd.Timedelta(hours=1)
    deadline=decision+pd.Timedelta(hours=horizon)
    terminal=ev[ev.incident_state.isin(states)].groupby('incident_id').sys_updated_at.min().reindex(ids)
    after=ev.sys_updated_at>=ev.incident_id.map(deadline)
    witness=ev[after].groupby('incident_id').sys_updated_at.min().reindex(ids)
    elapsed=(decision-first.opened_at).dt.total_seconds()/3600
    y=pd.Series(pd.NA,index=ids,dtype='Int64')
    y.loc[witness.notna()]=1
    y.loc[terminal.notna()&(terminal<=deadline)]=0
    evidence=witness.copy()
    early=terminal.notna()&(terminal<=deadline)
    evidence.loc[early]=terminal.loc[early]
    return pd.DataFrame(dict(first_observed_at=start,opened_at=first.opened_at,decision_at=decision,deadline_at=deadline,
                             first_terminal_at=terminal,last_record_at=ev.groupby('incident_id').sys_updated_at.max().reindex(ids),
                             witness_at=witness,elapsed_hours=elapsed,y=y,label_available_at=evidence,
                             eligible=elapsed.ge(0)&(terminal.isna()|(terminal>decision))&start.notna()))


def require_keys(frame,columns,expected):
    assert not frame.duplicated(columns).any()
    assert set(frame[columns].itertuples(index=False,name=None))==set(expected)


def verify_protocol_lock(out,manifest,expected_protocol):
    assert json.loads((out/'manifest.json').read_text())==manifest
    assert manifest['protocol']==expected_protocol
    assert json.loads((out/'STARTED.json').read_text())['manifest_sha256']==digest(out/'manifest.json')


def verify_recorded_times(saved,expected):
    assert pd.to_datetime(saved,format='ISO8601').tolist()==list(expected)


def verify_map_record(y,p,pt,record):
    if len(y)<30 or len(np.unique(y))<2:
        assert record['status']=='insufficient_calibration_support'
        assert 'slope' not in record and 'intercept' not in record
        return None
    pp=np.clip(np.asarray(p),1e-6,1-1e-6)
    z=np.log(pp/(1-pp))
    with warnings.catch_warnings(record=True) as caught,threadpool_limits(limits=1):
        warnings.simplefilter('always',ConvergenceWarning)
        m=LogisticRegression(C=1,max_iter=2000).fit(z[:,None],y)
    a,b=float(m.coef_[0,0]),float(m.intercept_[0])
    expected=('calibration_nonconverged' if any(issubclass(w.category,ConvergenceWarning) for w in caught)
              else 'nonpositive_calibration_slope' if a<=0 else 'ok')
    assert record['status']==expected
    assert np.isclose(record['slope'],a,atol=1e-8,rtol=1e-8) and np.isclose(record['intercept'],b,atol=1e-8,rtol=1e-8)
    if expected!='ok':
        return None
    pp=np.clip(np.asarray(pt),1e-6,1-1e-6)
    return expit(a*np.log(pp/(1-pp))+b)


def verify_metric(row,y,p):
    assert row.status=='ok' and int(row.n)==len(y) and int(row.positives)==int(y.sum())
    assert np.isclose(row.prevalence,y.mean(),atol=1e-13)
    assert np.isclose(row.mean_probability,p.mean(),atol=1e-13)
    assert np.isclose(row.brier,np.mean((p-y)**2),atol=1e-13)
    pclip=np.clip(p,np.finfo(float).eps,1-np.finfo(float).eps)
    assert np.isclose(row.logloss,-np.mean(y*np.log(pclip)+(1-y)*np.log1p(-pclip)),atol=1e-12)
    if len(np.unique(y))==2:
        assert np.isclose(row.auroc,roc_auc_score(y,p),atol=1e-13)
    else:
        assert pd.isna(row.auroc)
    if y.sum():
        assert np.isclose(row.ap,average_precision_score(y,p),atol=1e-13)
    else:
        assert pd.isna(row.ap)


def verify_missing_metrics(row):
    assert all(pd.isna(row[k]) for k in ['n','positives','prevalence','auroc','ap','brier','logloss','mean_probability'])


def verify(out):
    manifest=json.loads((out/'manifest.json').read_text());protocol=manifest['protocol']
    verify_protocol_lock(out,manifest,json.loads((ROOT/'configs/incidentlens_calendar_windows_20261117.json').read_text()))
    assert protocol['windows_days']==[7,14,28] and protocol['reservation_days']==28
    assert protocol['calibrator']==dict(C=1,max_iter=2000,min_cases=30,clip=1e-6,both_classes=True,
                                       positive_slope=True,convergence_warning='reject explicitly without fallback')
    required_sources={str(p.relative_to(ROOT)) for p in (ROOT/'src/incidentlens').rglob('*.py')}
    required_sources.update(['scripts/incidentlens_calendar_windows.py','configs/incidentlens_calendar_windows_20261117.json',
                             'scripts/verify_incidentlens_calendar_windows.py','tests/test_incidentlens_calendar_windows.py',
                             'scripts/incidentlens_horizon.py','scripts/incidentlens_calibration_controls.py',
                             'scripts/run_incidentlens_audit.py','scripts/evaluate_incidentlens_hourly.py'])
    assert set(manifest['source_hashes'])==required_sources
    assert manifest['runtime']==h.runtime_signature()
    assert set(manifest['data'])==set(protocol['datasets'])
    for name,sha in manifest['source_hashes'].items():
        assert digest(ROOT/name)==sha,name
    assert tree_hashes(protocol['preservation_roots'])==manifest['immutable_input_tree']
    for info in manifest['data'].values():
        assert digest(ROOT/info['path'])==info['sha256']
    tables={name:pd.read_csv(out/f'{name}.csv') for name in ['contexts','cohorts','metrics','contrasts','week_concentration']}
    ctx,cohort,metric,contrast,week=[tables[k] for k in ['contexts','cohorts','metrics','contrasts','week_concentration']]
    skeys=set(itertools.product(protocol['datasets'],protocol['folds'],protocol['horizons']))
    ccols=['dataset','fold','horizon']
    require_keys(ctx,ccols,skeys)
    require_keys(cohort,ccols+['window_days','rule'],[(*s,w,r) for s in skeys for w in protocol['windows_days'] for r in protocol['rules']])
    expected_metrics=[(*s,w,r,'calibrated') for s in skeys for w in protocol['windows_days'] for r in protocol['rules']]
    expected_metrics += [(*s,0,'none',v) for s in skeys for v in ['raw','training_prior']]
    require_keys(metric,ccols+['window_days','rule','variant'],expected_metrics)
    require_keys(contrast,ccols+['window_days','reference'],[(*s,w,r) for s in skeys for w in protocol['windows_days'] for r in ['terminal_observed','trace_complete']])
    expected_week=[(*s,'calibration',w,r) for s in skeys for w in protocol['windows_days'] for r in protocol['rules']]
    expected_week += [(*s,p,0,'none') for s in skeys for p in ['train','test']]
    require_keys(week,ccols+['phase','window_days','rule'],expected_week)
    completed=json.loads((out/'COMPLETE.json').read_text())
    assert completed['prior_runs_unchanged'] is True
    fit_count=0;map_count=0;source_rows=0;failed_contexts=0
    for ds in protocol['datasets']:
        base=ROOT/('outputs/incidentlens_external_helpdesk_20261117' if ds=='external_helpdesk' else 'outputs/incidentlens_horizon_20261117')
        bm=json.loads((base/'manifest.json').read_text());cfg=bm['configs'][ds]
        expected_model=dict(bm['protocol']['model']);expected_model.pop('family')
        assert protocol['model']==expected_model
        assert manifest['data'][ds]==dict(path=cfg['dataset']['path'],sha256=bm['data_hashes'][ds])
        assert bm['protocol']['decision_hours_after_first_observed_record']==1
        raw=load_event_log(cfg);assert raw.dataset_hash==bm['data_hashes'][ds]
        frame=None
        for horizon in protocol['horizons']:
            cases=reconstruct_source(raw,bm['protocol']['terminal_states'][ds],horizon)
            source_rows+=len(cases)
            if frame is None:
                frame=h.snapshot(raw,cases,cfg,ds)
            ordered=cases.sort_values('first_observed_at',kind='mergesort').index
            for fold in protocol['folds']:
                common=ctx.dataset.eq(ds)&ctx.fold.eq(fold)&ctx.horizon.eq(horizon)
                row=ctx[common].iloc[0]
                key=f'{ds}_{fold}_h{horizon}'
                meta=json.loads((out/'predictions'/f'{key}.meta.json').read_text())
                fp=meta.pop('fingerprint');assert json_digest(meta)==fp==row.metadata_fingerprint
                oldkey=f'{ds}_{fold}_h{horizon}_horizon_witness_dynamic'
                oldmeta=json.loads((base/'predictions'/f'{oldkey}.meta.json').read_text())
                oldpred=pd.read_csv(base/'predictions'/f'{oldkey}.csv.gz',dtype={'incident_id':str}).set_index('incident_id')
                spec=next(f for f in bm['protocol']['folds'] if int(100*f['train_fraction'])==int(fold[1:]))
                start=cases.loc[ordered[int(round(spec['calibration_end']*len(ordered)))],'first_observed_at']
                stop=(cases.loc[ordered[int(round(spec['test_end']*len(ordered)))],'first_observed_at'] if spec['test_end']<1 else pd.Timestamp.max)
                cut=start-pd.Timedelta(days=28)
                for field,value in [('test_start',start),('test_stop',stop),('train_cut',cut)]:
                    assert pd.Timestamp(meta[field])==pd.Timestamp(row[field])==value
                assert pd.Timestamp(oldmeta['calibration_end'])==start and pd.Timestamp(oldmeta['test_stop'])==stop
                assert digest(base/'predictions'/f'{oldkey}.meta.json')==meta['original_metadata_sha256']
                def ids(mask):
                    return cases[mask].sort_values('decision_at',kind='mergesort').index
                available=cases.eligible&cases.y.notna()
                tr=ids(available&cases.first_observed_at.lt(cut)&cases.deadline_at.lt(cut)&cases.label_available_at.lt(cut))
                te=ids(available&cases.first_observed_at.ge(start)&cases.first_observed_at.lt(stop))
                assert list(tr)==meta['train_ids'] and list(te)==meta['test_ids']==list(oldpred.index)
                assert np.array_equal(cases.loc[te,'y'].to_numpy(int),oldpred.y.to_numpy(int))
                assert set(tr).isdisjoint(te)
                y,ytr=cases.loc[te,'y'].to_numpy(int),cases.loc[tr,'y'].to_numpy(int)
                status='ok' if len(tr)>=30 and len(np.unique(ytr))==2 else 'insufficient_training_support'
                assert meta['status']==row.status==status
                assert row.n_train==len(tr) and row.positive_train==int(ytr.sum()) and row.n_test==len(te)
                candidate_test=cases.eligible&cases.first_observed_at.ge(start)&cases.first_observed_at.lt(stop)
                assert row.eligible_test_n==int(candidate_test.sum()) and row.unknown_test_n==int((candidate_test&cases.y.isna()).sum())
                assert bool(row.classifier_fit_attempted)==bool(row.classifier_fit_successful)==bool(row.encoder_fit_attempted)==(status=='ok')
                assert meta['model_params']==protocol['model']
                assert meta['train_frame_sha256']==frame_digest(frame.loc[tr]) and meta['test_frame_sha256']==frame_digest(frame.loc[te])
                assert meta['train_labels_sha256']==frame_digest(cases.loc[tr,'y'])
                assert meta['features']==frame.columns.tolist()
                pp=out/'predictions'/f'{key}.csv.gz';cp=out/'predictions'/f'{key}_calibration.csv.gz'
                assert digest(pp)==meta['prediction_sha256'] and digest(cp)==meta['calibration_sha256']
                pred=pd.read_csv(pp,dtype={'incident_id':str}).set_index('incident_id')
                cal=pd.read_csv(cp,dtype={'incident_id':str})
                assert list(pred.index)==list(te) and np.array_equal(pred.y,y)
                for col in ['decision_at','deadline_at']:
                    verify_recorded_times(pred[col],cases.loc[te,col].tolist())
                subset=lambda t:t.dataset.eq(ds)&t.fold.eq(fold)&t.horizon.eq(horizon)
                mr=metric[subset(metric)];cr=cohort[subset(cohort)];wr=week[subset(week)];dr=contrast[subset(contrast)]
                def verify_week(phase,window,rule,ii):
                    rec=wr[wr.phase.eq(phase)&wr.window_days.eq(window)&wr.rule.eq(rule)].iloc[0]
                    counts=cases.loc[ii,'first_observed_at'].dt.to_period('W').astype(str).value_counts()
                    assert rec.n==len(ii) and rec.occupied_weeks==len(counts)
                    if len(counts):
                        assert np.isclose(rec.max_week_fraction,counts.max()/counts.sum())
                        assert np.isclose(rec.concentration_effective_weeks,counts.sum()**2/(counts**2).sum())
                    else:
                        assert pd.isna(rec.max_week_fraction) and pd.isna(rec.concentration_effective_weeks)
                verify_week('train',0,'none',tr);verify_week('test',0,'none',te)
                pools={}
                expected_cal_keys=[]
                for days in protocol['windows_days']:
                    arrival=cases.first_observed_at.ge(start-pd.Timedelta(days=days))&cases.first_observed_at.lt(start)
                    guard=available&arrival&cases.deadline_at.lt(start)&cases.label_available_at.lt(start)
                    for rule in protocol['rules']:
                        mask=guard.copy()
                        if rule=='trace_complete':
                            mask &= cases.first_terminal_at.notna()&cases.last_record_at.lt(start)
                        elif rule=='terminal_observed':
                            mask &= cases.first_terminal_at.lt(start)
                        ii=ids(mask);pools[(days,rule)]=ii
                        assert set(ii).isdisjoint(tr) and set(ii).isdisjoint(te)
                        expected_cal_keys.extend((days,rule,i) for i in ii)
                        cm=next(m for m in meta['calibration'] if m['window_days']==days and m['rule']==rule)
                        assert cm['ids']==ii.tolist() and cm['n_cal']==len(ii) and cm['positive_cal']==int(cases.loc[ii,'y'].sum())
                        assert cm['frame_sha256']==frame_digest(frame.loc[ii]) and cm['labels_sha256']==frame_digest(cases.loc[ii,'y'])
                        rec=cr[cr.window_days.eq(days)&cr.rule.eq(rule)].iloc[0]
                        assert rec.n_cal==len(ii) and rec.positive_cal==int(cases.loc[ii,'y'].sum())
                        assert pd.Timestamp(rec.window_start)==start-pd.Timedelta(days=days) and pd.Timestamp(rec.window_stop)==start
                        assert rec.candidate_n==int((arrival&cases.eligible&cases.deadline_at.lt(start)).sum())
                        candidate=arrival&cases.eligible&cases.deadline_at.lt(start)
                        assert rec.unknown_label_n==int((candidate&cases.y.isna()).sum())
                        assert rec.late_evidence_n==int((candidate&cases.y.notna()&~cases.label_available_at.lt(start)).sum())
                        verify_week('calibration',days,rule,ii)
                require_keys(cal,['window_days','rule','incident_id'],expected_cal_keys)
                for k,g in cal.groupby('incident_id'):
                    assert g.y.nunique()==1 and int(g.y.iloc[0])==int(cases.loc[k,'y'])
                    assert g.p.dropna().nunique()<=1
                assert len(meta['calibration'])==9
                assert {(m['window_days'],m['rule']) for m in meta['calibration']}==set(itertools.product(protocol['windows_days'],protocol['rules']))
                rawp=None
                if status=='ok':
                    enc=make_encoder(cfg).fit(frame.loc[tr])
                    x,names=enc.transform(frame.loc[tr]);xt,_=enc.transform(frame.loc[te])
                    union=pd.Index(sorted(set().union(*(set(ii) for ii in pools.values()))),name='incident_id')
                    xc,_=enc.transform(frame.loc[union]);x,xt,xc=[np.nan_to_num(a) for a in [x,xt,xc]]
                    assert names==meta['encoded_names'] and union.tolist()==meta['calibration_union_ids']
                    assert array_digest(x)==meta['encoded_train_sha256'] and array_digest(xt)==meta['encoded_test_sha256'] and array_digest(xc)==meta['encoded_calibration_sha256']
                    model=HistGradientBoostingClassifier(**protocol['model'])
                    with threadpool_limits(limits=1):
                        model.fit(x,ytr);rawp=model.predict_proba(xt)[:,1]
                        cprobs=pd.Series(model.predict_proba(xc)[:,1] if len(xc) else [],index=union)
                    fit_count+=1
                    assert np.allclose(rawp,pred.raw,atol=2e-13,rtol=2e-13)
                    if len(cal):
                        assert np.allclose(cal.p,cprobs.loc[cal.incident_id].to_numpy(),atol=2e-13,rtol=2e-13)
                else:
                    failed_contexts+=1
                    assert 'raw' not in pred and cal.p.isna().all()
                for variant in ['raw','training_prior']:
                    rec=mr[mr.variant.eq(variant)].iloc[0]
                    p=rawp if variant=='raw' else np.full(len(y),ytr.mean()) if len(tr) else None
                    if p is None:
                        assert rec.status==(status if variant=='raw' else 'empty_training_pool')
                        assert variant not in pred and pd.isna(rec.brier)
                        verify_missing_metrics(rec)
                    else:
                        assert np.allclose(p,pred[variant],atol=2e-13,rtol=2e-13)
                        verify_metric(rec,y,p)
                for days in protocol['windows_days']:
                    ps={}
                    for rule in protocol['rules']:
                        rec=mr[mr.window_days.eq(days)&mr.rule.eq(rule)].iloc[0]
                        ii=pools[(days,rule)];cy=cases.loc[ii,'y'].to_numpy(int)
                        cm=next(m for m in meta['calibration'] if m['window_days']==days and m['rule']==rule)
                        col=f'p_w{days}_{rule}'
                        assert rec.status==cm['status']
                        assert rec.n_cal==len(ii) and rec.positive_cal==int(cy.sum())
                        for field in ['slope','intercept']:
                            if field in cm:
                                assert np.isclose(rec[field],cm[field],atol=1e-14,rtol=1e-14)
                            else:
                                assert pd.isna(rec[field])
                        if rawp is None:
                            assert cm['status']=='classifier_unavailable';p=None
                        else:
                            c=cal[cal.window_days.eq(days)&cal.rule.eq(rule)].set_index('incident_id').loc[ii]
                            p=verify_map_record(cy,c.p.to_numpy(float),rawp,cm)
                        if p is None:
                            assert col not in pred and pd.isna(rec.brier)
                            verify_missing_metrics(rec)
                        else:
                            assert np.allclose(p,pred[col],atol=2e-8,rtol=2e-8)
                            verify_metric(rec,y,pred[col].to_numpy(float));ps[rule]=pred[col].to_numpy(float)
                            map_count+=1
                    for ref in ['terminal_observed','trace_complete']:
                        rec=dr[dr.window_days.eq(days)&dr.reference.eq(ref)].iloc[0]
                        if ref in ps and 'horizon_witness' in ps:
                            assert rec.status=='ok'
                            assert np.isclose(rec.delta_brier,np.mean((ps['horizon_witness']-y)**2-(ps[ref]-y)**2),atol=1e-13)
                        else:
                            assert rec.status=='unsupported_comparison' and pd.isna(rec.delta_brier)
                print(key,'verified',flush=True)
    assert completed['context_opportunities']==len(skeys)==36
    assert completed['classifier_fit_attempts']==completed['encoder_fits']==completed['successful_classifier_fits']==fit_count
    assert completed['skipped_unsupported_contexts']==failed_contexts
    for name,frame in tables.items():
        assert completed['grid_rows'][name]==len(frame)
    record=dict(all_checks_passed=True,context_opportunities=36,independently_refitted_classifiers=fit_count,
                unsupported_contexts=failed_contexts,reconstructed_source_case_rows=source_rows,supported_calibration_maps=map_count,
                all_grid_rows=completed['grid_rows'],original_input_tree_unchanged=True,
                immutable_files=len(manifest['immutable_input_tree']),verifier_sha256=digest(__file__))
    write_json(out/'verification.json',record);print(json.dumps(record,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',default='outputs/incidentlens_calendar_windows_20261117')
    verify(ROOT/parser.parse_args().out)
