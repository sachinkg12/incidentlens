"""Target-aware label availability, with no oracle resolution eligibility.

The endpoint is the first terminal transition AS RECORDED IN THE LOG. A later
record witnesses follow-up to a horizon; absent follow-up remains unknown.
Frozen older experiments are neither modified nor reinterpreted as fresh tests.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys
import warnings

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import numpy as np
import pandas as pd
import sklearn
import yaml
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import average_precision_score,brier_score_loss,log_loss,roc_auc_score
from threadpoolctl import threadpool_limits

from incidentlens.data.loader import load_event_log
from incidentlens.features.builder import make_encoder
from incidentlens.evaluation.provenance import digest_file,ensure_manifest,frame_digest,json_digest,write_json_atomic
from run_incidentlens_audit import CONFIGS,audit_feature_frame,runtime_signature
from evaluate_incidentlens_hourly import replay

PROTOCOL=ROOT/'configs/incidentlens_horizon_20261117_v2.json'
RULES=['trace_complete','terminal_observed','horizon_witness']

def decision_hours(protocol):
    value=float(protocol['decision_hours_after_first_observed_record'])
    if not np.isfinite(value) or value < 0:
        raise ValueError('Decision hours must be finite and nonnegative')
    return value


def observed_cases(raw,terminal_states,horizon,decision_hours=1):
    """Derive label and the earliest sufficient observation, never imputing zeros."""
    ev=raw.events;g=ev.groupby('incident_id',sort=False)
    first=ev[ev.event_idx.eq(0)].set_index('incident_id')
    out=pd.DataFrame(index=first.index)
    out['first_observed_at']=first.sys_updated_at
    out['opened_at']=first.opened_at
    out['decision_at']=out.first_observed_at+pd.Timedelta(hours=decision_hours)
    out['deadline_at']=out.decision_at+pd.Timedelta(hours=horizon)
    out['first_terminal_at']=ev[ev.incident_state.isin(terminal_states)].groupby('incident_id').sys_updated_at.min().reindex(out.index)
    out['last_record_at']=g.sys_updated_at.max().reindex(out.index)
    out['elapsed_hours']=(out.decision_at-out.opened_at).dt.total_seconds()/3600
    witness=ev[ev.sys_updated_at.ge(ev.incident_id.map(out.deadline_at))].groupby('incident_id').sys_updated_at.min()
    out['witness_at']=witness.reindex(out.index)
    negative=out.first_terminal_at.le(out.deadline_at)
    known=negative|out.witness_at.notna()
    out['y']=pd.Series(pd.NA,index=out.index,dtype='Int64')
    out.loc[known,'y']=(~negative[known]).astype(int)
    out['label_available_at']=out.first_terminal_at.where(negative,out.witness_at)
    out['eligible']=out.first_observed_at.notna()&out.elapsed_hours.ge(0)&(out.first_terminal_at.isna()|out.first_terminal_at.gt(out.decision_at))
    # Operational eligibility uses only terminal RECORDS at/before prediction;
    # neither user resolved_at nor eventual case completion is consulted.
    return out


def available_mask(cases,cutoff,rule):
    common=cases.eligible&cases.y.notna()&cases.deadline_at.lt(cutoff)&cases.label_available_at.lt(cutoff)
    if rule=='trace_complete':return common&cases.first_terminal_at.notna()&cases.last_record_at.lt(cutoff)
    if rule=='terminal_observed':return common&cases.first_terminal_at.lt(cutoff)
    if rule=='horizon_witness':return common
    raise ValueError(rule)


def snapshot(raw,cases,cfg,ds):
    ev=raw.events[raw.events.sys_updated_at.le(raw.events.incident_id.map(cases.decision_at))].copy()
    cut=replace(raw,events=ev)
    frame=audit_feature_frame(cut,int(ev.event_idx.max())+1,cfg,ds)
    frame['elapsed_hours']=cases.elapsed_hours.reindex(frame.index)
    assert not any(any(s in c for s in ['resolved','closed','sla','arrival','backlog','knowledge','notify']) for c in frame)
    return frame


def selected_frame(frame,policy):
    if policy=='dynamic':return frame
    if policy=='static_plus_elapsed':return frame[[c for c in frame if c.endswith('_0') or c.startswith('open_')]+['elapsed_hours']]
    raise ValueError(policy)


def score_metrics(y,p):
    y=np.asarray(y,dtype=int);p=np.asarray(p,dtype=float)
    if not len(y):return dict(n=0,positives=0,prevalence=None,auroc=None,ap=None,brier=None,logloss=None,mean_probability=None)
    return dict(n=len(y),positives=int(y.sum()),prevalence=float(y.mean()),
        auroc=float(roc_auc_score(y,p)) if len(np.unique(y))==2 else None,
        ap=float(average_precision_score(y,p)) if y.sum() else None,
        brier=float(brier_score_loss(y,p)),logloss=float(log_loss(y,p,labels=[0,1])),mean_probability=float(p.mean()))


def sigmoid(cal_y,cal_p,test_p):
    if len(cal_y)<30 or len(np.unique(cal_y))<2:return None,dict(status='insufficient_calibration_support',n=len(cal_y))
    def logit(p):
        p=np.clip(p,1e-6,1-1e-6);return np.log(p/(1-p)).reshape(-1,1)
    model=LogisticRegression(C=1,max_iter=2000)
    with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=1):
        warnings.simplefilter('always',ConvergenceWarning)
        model.fit(logit(cal_p),cal_y)
    meta=dict(n=len(cal_y),slope=float(model.coef_[0,0]),intercept=float(model.intercept_[0]),n_iter=int(model.n_iter_[0]))
    if any(issubclass(w.category,ConvergenceWarning) for w in caught):return None,dict(status='calibration_nonconverged',**meta)
    if meta['slope']<=0:return None,dict(status='nonpositive_calibration_slope',**meta)
    return model.predict_proba(logit(test_p))[:,1],dict(status='ok',**meta)


def case_ids(cases,mask):
    return cases.loc[mask].sort_values('decision_at',kind='mergesort').index


def review_predictions(pred,cases,ds,fold,horizon,rule,policy):
    """Same known hourly inventory, with no future endpoint adjudication."""
    df=pred.reset_index().copy();df['review_at']=pd.to_datetime(df.decision_at).dt.ceil('h')
    df['decision_at']=pd.to_datetime(df.decision_at);df['target_at']=pd.to_datetime(df.deadline_at)
    terminal=cases.first_terminal_at.reindex(df.incident_id).to_numpy()
    allowed=pd.isna(terminal)|(terminal>df.review_at.to_numpy())
    df['score']=df.p
    df['review_eligible']=allowed
    scenarios=[('fraction',.1)] if fold!='f70' else [('fraction',x) for x in [.05,.1,.2]]+[('slots',x) for x in [1,2,5]]
    rows=[]
    for mode,budget in scenarios:
        result=replay(df.loc[allowed].copy(),budget,mode)
        flag=f'selected_{mode}_{budget}'
        df[flag]=False;df.loc[result.index,flag]=result.selected
        chosen=result[result.selected];hits=int(chosen.y.sum())
        rows.append(dict(dataset=ds,fold=fold,horizon=horizon,train_rule=rule,policy=policy,mode=mode,budget=budget,
            n=len(result),positives=int(result.y.sum()),reviewed=len(chosen),captured=hits,false_reviews=len(chosen)-hits,
            recall=hits/result.y.sum() if result.y.sum() else None,precision=hits/len(chosen) if len(chosen) else None))
    df=df.set_index('incident_id')
    return df,rows


def run_log(out,ds,cfg,protocol):
    raw=load_event_log(cfg)
    rows=[];counts=[];reviews=[]
    states=protocol['terminal_states'][ds]
    assert set(states)==set(cfg['analysis']['terminal_states']),ds
    # Decision and predictors are identical at both horizons, so build once.
    first_cases=observed_cases(raw,states,protocol['horizons_hours'][0],decision_hours(protocol))
    frame=snapshot(raw,first_cases,cfg,ds)
    source=dict(dataset=ds,canonical_hash=raw.dataset_hash,n_cases=raw.n_incidents,n_events=raw.n_events,
        first_observed_start=str(first_cases.first_observed_at.min()),first_observed_end=str(first_cases.first_observed_at.max()))
    write_json_atomic(out/f'{ds}_source.json',source)
    ordered=first_cases.sort_values('first_observed_at',kind='mergesort').index
    def boundary(q):return first_cases.loc[ordered[int(round(q*len(ordered)))],'first_observed_at'] if q<1 else pd.Timestamp.max
    for horizon in protocol['horizons_hours']:
        cases=observed_cases(raw,states,horizon,decision_hours(protocol))
        cases.index.name='incident_id';cases.to_csv(out/f'{ds}_h{horizon}_cases.csv.gz',compression='gzip')
        for spec in protocol['folds']:
            cut=boundary(spec['train_fraction']);cal_end=boundary(spec['calibration_end']);stop=boundary(spec['test_end'])
            fold=f"f{int(100*spec['train_fraction'])}"
            tr_arrival=cases.first_observed_at.lt(cut)
            ca_arrival=cases.first_observed_at.ge(cut)&cases.first_observed_at.lt(cal_end)
            te_arrival=cases.first_observed_at.ge(cal_end)&cases.first_observed_at.lt(stop)
            te=case_ids(cases,te_arrival&cases.eligible&cases.y.notna())
            cal_pools={r:case_ids(cases,ca_arrival&available_mask(cases,cal_end,r)) for r in RULES}
            for baseline in ['oldest_first','random_seeded']:
                base_pred=cases.loc[te,['decision_at','deadline_at','opened_at','y']].copy()
                if baseline=='oldest_first':
                    base_pred['p']=(base_pred.decision_at.dt.ceil('h')-base_pred.opened_at).dt.total_seconds()/3600
                else:base_pred['p']=[int(hashlib.sha256(f'8401:{i}'.encode()).hexdigest()[:13],16)/16**13 for i in te]
                saved,rr=review_predictions(base_pred,cases,ds,fold,horizon,'baseline',baseline)
                reviews+=rr
                saved.to_csv(out/'predictions'/f'{ds}_{fold}_h{horizon}_baseline_{baseline}.csv.gz',compression='gzip')
            for r in RULES:
                tr=case_ids(cases,tr_arrival&available_mask(cases,cut,r))
                ca=cal_pools[r]
                counts.append(dict(dataset=ds,fold=fold,horizon=horizon,rule=r,train_cut=str(cut),calibration_end=str(cal_end),test_stop=str(stop),
                    candidate_train=int((tr_arrival&cases.eligible&cases.deadline_at.lt(cut)).sum()),train_n=len(tr),train_positive=int(cases.loc[tr,'y'].sum()),
                    candidate_calibration=int((ca_arrival&cases.eligible&cases.deadline_at.lt(cal_end)).sum()),calibration_n=len(ca),calibration_positive=int(cases.loc[ca,'y'].sum()),
                    candidate_test=int((te_arrival&cases.eligible).sum()),test_n=len(te),test_positive=int(cases.loc[te,'y'].sum())))
                for policy in protocol['features']:
                    key=f'{ds}_{fold}_h{horizon}_{r}_{policy}'
                    if len(tr)<30 or cases.loc[tr,'y'].nunique()<2 or not len(te):
                        rows.append(dict(key=key,dataset=ds,fold=fold,horizon=horizon,train_rule=r,policy=policy,variant='raw',status='insufficient_support',n_train=len(tr),n=len(te)))
                        print(key,'unsupported',len(tr),len(te),flush=True);continue
                    feats=selected_frame(frame,policy)
                    enc=make_encoder(cfg).fit(feats.loc[tr])
                    xt,names=enc.transform(feats.loc[tr]);xte,_=enc.transform(feats.loc[te])
                    y=cases.loc[te,'y'].to_numpy(int)
                    params=dict(protocol['model']);params.pop('family')
                    model=HistGradientBoostingClassifier(**params)
                    with threadpool_limits(limits=1):model.fit(np.nan_to_num(xt),cases.loc[tr,'y'].to_numpy(int))
                    p=model.predict_proba(np.nan_to_num(xte))[:,1]
                    pred=cases.loc[te,['decision_at','deadline_at','opened_at','y']].copy();pred['p']=p
                    prior=float(cases.loc[tr,'y'].mean());pred['prior']=prior
                    common=dict(key=key,dataset=ds,fold=fold,horizon=horizon,train_rule=r,policy=policy,n_train=len(tr),status='ok')
                    rows.append(dict(**common,variant='raw',**score_metrics(y,p)))
                    rows.append(dict(**common,variant='training_prior',**score_metrics(y,np.full(len(te),prior))))
                    calibration={};cal_scores=[]
                    for cr,ids in cal_pools.items():
                        xc,_=enc.transform(feats.loc[ids]);pc=model.predict_proba(np.nan_to_num(xc))[:,1] if len(ids) else np.array([])
                        calibrated,meta=sigmoid(cases.loc[ids,'y'].to_numpy(int),pc,p)
                        calibration[cr]=dict(**meta,ids=ids.astype(str).tolist(),labels_sha256=frame_digest(cases.loc[ids,'y']))
                        cal_scores.extend(dict(rule=cr,incident_id=str(i),y=int(yi),p=float(pi)) for i,yi,pi in zip(ids,cases.loc[ids,'y'],pc))
                        if calibrated is not None:
                            pred[f'p_cal_{cr}']=calibrated
                            rows.append(dict(**common,variant=f'cal_{cr}',**score_metrics(y,calibrated)))
                        else:rows.append({**common,'variant':f'cal_{cr}','status':meta['status'],'n':len(te)})
                    pred,review_rows=review_predictions(pred,cases,ds,fold,horizon,r,policy);reviews+=review_rows
                    path=out/'predictions'/f'{key}.csv.gz';pred.to_csv(path,compression='gzip')
                    cal_path=out/'predictions'/f'{key}_calibration.csv.gz';pd.DataFrame(cal_scores,columns=['rule','incident_id','y','p']).to_csv(cal_path,index=False,compression='gzip')
                    provenance=dict(key=key,train_ids=tr.astype(str).tolist(),train_frame_sha256=frame_digest(feats.loc[tr]),test_frame_sha256=frame_digest(feats.loc[te]),
                        train_labels_sha256=frame_digest(cases.loc[tr,'y']),features=feats.columns.tolist(),encoded_names=names,model_params=model.get_params(),
                        train_cut=str(cut),calibration_end=str(cal_end),test_stop=str(stop),calibration=calibration,
                        prediction_sha256=digest_file(path),calibration_sha256=digest_file(cal_path))
                    provenance['fingerprint']=json_digest(provenance);write_json_atomic(out/'predictions'/f'{key}.meta.json',provenance)
                    result=score_metrics(y,p)
                    print(key,'n=',len(te),'AUC=',result['auroc'],'Brier=',round(result['brier'],4),flush=True)
            for n,data in [('metrics',rows),('cohorts',counts),('reviews',reviews)]:pd.DataFrame(data).to_csv(out/f'{ds}_{n}.csv',index=False)
    return rows,counts,reviews


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--out',default='outputs/incidentlens_horizon_v3');parser.add_argument('--datasets',nargs='+',default=['uci','bpic2013','bpic2014','helpdesk','bpic2012'])
    parser.add_argument('--protocol',default=str(PROTOCOL))
    parser.add_argument('--config',action='append',default=[],metavar='DATASET=PATH')
    args=parser.parse_args();out=Path(args.out);protocol_path=Path(args.protocol).resolve();protocol=json.loads(protocol_path.read_text())
    config_paths={**CONFIGS,'bpic2012':'configs/dataset_bpic2012.yaml'}
    for item in args.config:
        name,separator,path=item.partition('=')
        if not separator or not name or not path:parser.error('--config requires DATASET=PATH')
        config_paths[name]=path
    unknown=set(args.datasets)-set(config_paths)
    if unknown:parser.error(f'Explicit --config required for datasets: {sorted(unknown)}')
    configs={ds:yaml.safe_load((ROOT/config_paths[ds]).read_text()) for ds in args.datasets}
    sources=[Path(__file__).resolve(),protocol_path,ROOT/'scripts/evaluate_incidentlens_hourly.py',ROOT/'scripts/adapt_bpic2012.py']
    manifest=dict(protocol=protocol,configs=configs,runtime=runtime_signature(),horizon_sources={str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p):digest_file(p) for p in sources},
        helper_sources={'scripts/incidentlens_validation_v2.py':digest_file(ROOT/'scripts/incidentlens_validation_v2.py')},
        engineering_test_path='tests/test_incidentlens_engineering_v2.py',engineering_test_sha256=digest_file(ROOT/'tests/test_incidentlens_engineering_v2.py'),
        data_hashes={ds:digest_file(cfg['dataset']['path']) for ds,cfg in configs.items()},datasets=args.datasets)
    ensure_manifest(out,manifest)
    if (out/'STARTED.json').exists():raise ValueError('Immutable run; use a fresh --out')
    (out/'predictions').mkdir(exist_ok=True);write_json_atomic(out/'STARTED.json',dict(manifest_sha256=digest_file(out/'manifest.json')))
    rows=[];counts=[];reviews=[]
    for ds,cfg in configs.items():
        a,b,c=run_log(out,ds,cfg,protocol);rows+=a;counts+=b;reviews+=c
        for n,data in [('metrics',rows),('cohorts',counts),('reviews',reviews)]:pd.DataFrame(data).to_csv(out/f'{n}.csv',index=False)
    write_json_atomic(out/'COMPLETE.json',dict(metric_rows=len(rows),classifiers=int(sum(r['variant']=='raw' and r['status']=='ok' for r in rows)),review_rows=len(reviews)))


if __name__=='__main__':main()
