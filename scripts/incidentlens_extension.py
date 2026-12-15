"""Locked exploratory extensions; code and raw outputs stay in this repository.

The corrected v2 runner and its archives are never modified by this script.
Review budgets are retrospective ranking diagnostics, not live queue simulations.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import importlib.metadata
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "outputs/extension_deps")]

import numpy as np
import pandas as pd
import yaml
from catboost import CatBoostClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from threadpoolctl import threadpool_limits

from incidentlens.data.loader import RawIncidentEventLog, load_event_log
from incidentlens.evaluation.forecast_audit import completion_times, eligible_before_threshold, prefix_status
from incidentlens.evaluation.provenance import digest_file, ensure_manifest, frame_digest, json_digest, write_json_atomic
from incidentlens.features.builder import make_encoder
from incidentlens.labels.difficulty import build_incident_facts
from run_incidentlens_audit import CONFIGS, audit_feature_frame, runtime_signature


def timing_features(raw, decision):
    """History-only timing; unknown state/group observations break continuity."""
    rows = {}
    for iid, ev in raw.events.groupby("incident_id", sort=False):
        if iid not in decision.index or pd.isna(decision.loc[iid]):
            continue
        at = decision.loc[iid]
        ev = ev[ev.sys_updated_at.le(at)]
        if ev.empty:
            continue
        times = ev.sys_updated_at
        gaps = times.diff().dt.total_seconds().div(3600).dropna()
        row = dict(last_update_age_hours=(at - times.iloc[-1]).total_seconds()/3600,
                   last_gap_hours=float(gaps.iloc[-1]) if len(gaps) else np.nan,
                   mean_gap_hours=float(gaps.mean()) if len(gaps) else np.nan,
                   max_gap_hours=float(gaps.max()) if len(gaps) else np.nan)
        for col, name in [("incident_state", "state"), ("assignment_group", "group")]:
            value = np.nan
            if col in ev and pd.notna(ev[col].iloc[-1]):
                start = len(ev)-1
                while start > 0 and pd.notna(ev[col].iloc[start-1]) and ev[col].iloc[start-1] == ev[col].iloc[-1]:
                    start -= 1
                value = (at - times.iloc[start]).total_seconds()/3600
            row[f"time_in_current_{name}_hours"] = value
        rows[iid] = row
    return pd.DataFrame.from_dict(rows, orient="index").reindex(decision.index)


def event_five(raw, facts, cfg, ds):
    status = prefix_status(raw, facts, 5, cfg["analysis"]["terminal_states"])
    # Supply only the recorded prefix to timing features, including timestamp ties.
    prefix = replace(raw, events=raw.events[raw.events.event_idx.lt(5)].copy())
    frame = audit_feature_frame(raw, 5, cfg, ds)
    return frame, frame.join(timing_features(prefix, status.decision_at)), status


def scheduled_snapshot(raw, facts, cfg, ds, hours):
    first = raw.events[raw.events.event_idx.eq(0)].set_index("incident_id").sys_updated_at
    decision = first + pd.Timedelta(hours=hours)
    ev = raw.events[raw.events.sys_updated_at.le(raw.events.incident_id.map(decision))].copy()
    cut = replace(raw, events=ev)
    frame = audit_feature_frame(cut, int(ev.event_idx.max())+1, cfg, ds)
    status = pd.DataFrame(index=facts.index)
    status["opened_at"] = facts.opened_at
    status["decision_at"] = decision.reindex(facts.index)
    status["elapsed_hours"] = (status.decision_at-facts.opened_at).dt.total_seconds()/3600
    terminal = ev[ev.incident_state.isin(cfg["analysis"]["terminal_states"])].incident_id.unique()
    available = pd.Series(True, index=facts.index)
    if "sys_created_at" in raw.events:
        # Conservative: every recorded creation value must precede the decision.
        created = raw.events.groupby("incident_id").sys_created_at.max()
        available = created.isna() | created.le(status.decision_at)
    status["open_supported"] = (status.decision_at.notna() & status.elapsed_hours.ge(0)
        & facts.resolved_at.gt(status.decision_at) & ~status.index.isin(terminal) & available)
    frame["elapsed_hours"] = status.elapsed_hours.reindex(frame.index)
    return frame, frame.join(timing_features(cut, status.decision_at)), status


def policy_frame(base, richer, policy):
    static = [c for c in base if c.endswith("_0") or c.startswith("open_")]
    if policy == "elapsed":
        return base[["elapsed_hours"]]
    if policy == "static_plus_elapsed":
        return base[static+["elapsed_hours"]]
    if policy == "dynamic":
        return base
    if policy == "timing":
        return richer
    raise ValueError(policy)


def prepare(frame, train, others, cfg, family):
    """No test-derived vocabulary, imputation, or target statistics."""
    if family == "gb":
        enc = make_encoder(cfg).fit(frame.loc[train])
        return [np.nan_to_num(enc.transform(frame.loc[ids])[0]) for ids in [train]+others], None
    cats = [c for c in frame if not pd.api.types.is_numeric_dtype(frame[c])]
    def convert(ids):
        x = frame.loc[ids].copy()
        for c in cats:
            x[c] = x[c].astype("string").fillna("__UNKNOWN__").astype(str)
        for c in x.columns.difference(cats):
            x[c] = pd.to_numeric(x[c], errors="coerce").astype(float)
        return x, cats
    pairs = [convert(ids) for ids in [train]+others]
    return [pair[0] for pair in pairs], cats


def model(family, params):
    if family == "gb":
        return HistGradientBoostingClassifier(**params, learning_rate=.05,
            early_stopping=False, class_weight="balanced", random_state=42)
    return CatBoostClassifier(**params, learning_rate=.05, random_seed=42,
        auto_class_weights="Balanced", has_time=True, thread_count=1,
        allow_writing_files=False, verbose=False)


def fit_model(family, params, x, y, cats):
    m = model(family, params)
    with threadpool_limits(limits=1):
        if family == "catboost":
            m.fit(x, y, cat_features=cats)
        else:
            m.fit(x, y)
    return m


def metrics(y, p):
    if len(y) == 0:
        return dict(n=0, positives=0, prevalence=None, auroc=None, ap=None, brier=None, logloss=None)
    return dict(n=len(y), positives=int(np.sum(y)), prevalence=float(np.mean(y)),
        auroc=float(roc_auc_score(y,p)) if len(np.unique(y))==2 else None,
        ap=float(average_precision_score(y,p)) if np.sum(y)>0 else None,
        brier=float(brier_score_loss(y,p)), logloss=float(log_loss(y,p,labels=[0,1])))


def calibrate(y, validation_score, test_score):
    if len(y)<30 or len(np.unique(y))<2:
        return None, None
    def logits(p):
        p=np.clip(p,1e-6,1-1e-6)
        return np.log(p/(1-p)).reshape(-1,1)
    # Strong regularization and positive slope preserve ranking; a negative
    # slope indicates inverted validation ranking and is explicitly rejected.
    m=LogisticRegression(C=1, max_iter=2000).fit(logits(validation_score),y)
    if m.coef_[0,0]<=0:
        return None, dict(status="nonpositive_calibration_slope",n=len(y))
    return m.predict_proba(logits(test_score))[:,1], dict(n=len(y),slope=float(m.coef_[0,0]),intercept=float(m.intercept_[0]))


def weekly_review(y, scores, opened, budget, ids, lead=None):
    """Equal count per opening week; retrospectively known groups, NOT staffing."""
    df=pd.DataFrame(dict(y=np.asarray(y),score=np.asarray(scores),iid=ids.astype(str),
                         week=pd.to_datetime(opened).dt.to_period("W").astype(str).to_numpy()))
    chosen=[]
    for _, group in df.groupby("week",sort=True):
        n=int(np.ceil(budget*len(group)))
        chosen.extend(group.sort_values(["score","iid"],ascending=[False,True],kind="mergesort").head(n).index)
    hits=int(df.loc[chosen,"y"].sum())
    positives=int(df.y.sum())
    result=dict(reviewed=len(chosen),captured=hits,false_reviews=len(chosen)-hits,
        recall=hits/positives if positives else None,precision=hits/len(chosen) if chosen else None)
    if lead is not None:
        selected_positive=[i for i in chosen if df.loc[i,'y']==1]
        result['median_lead_to_resolution_hours']=float(np.median(np.asarray(lead)[selected_positive])) if selected_positive else None
    return result


def review_contrast(y,p0,p1,opened,budget,ids,samples=1000):
    groups=pd.to_datetime(opened).dt.to_period('W').astype(str).to_numpy()
    unique=np.unique(groups);a=[];b=[];pos=[]
    for group in unique:
        ix=np.flatnonzero(groups==group)
        a.append(weekly_review(y[ix],p0[ix],opened.iloc[ix],budget,ids[ix])['captured'])
        b.append(weekly_review(y[ix],p1[ix],opened.iloc[ix],budget,ids[ix])['captured'])
        pos.append(y[ix].sum())
    a=np.asarray(a);b=np.asarray(b);pos=np.asarray(pos)
    rng=np.random.default_rng(8401);values=[]
    for _ in range(samples):
        ix=rng.integers(0,len(unique),len(unique));den=pos[ix].sum()
        if den:values.append((b[ix].sum()-a[ix].sum())/den)
    return dict(groups=len(unique),recall_delta=float((b.sum()-a.sum())/pos.sum()),
        recall_low=float(np.quantile(values,.025)),recall_high=float(np.quantile(values,.975)))


def random_review(y, opened, budget):
    df=pd.DataFrame(dict(y=np.asarray(y),week=pd.to_datetime(opened).dt.to_period("W").astype(str).to_numpy()))
    reviewed=0;expected=0.
    for _, group in df.groupby("week"):
        n=int(np.ceil(budget*len(group)));reviewed+=n;expected+=n*group.y.mean()
    return dict(reviewed=reviewed,captured=float(expected),false_reviews=float(reviewed-expected),
        recall=expected/df.y.sum() if df.y.sum() else None,precision=expected/reviewed if reviewed else None)


def pair_intervals(y, p0, p1, opened, samples=1000):
    groups=pd.to_datetime(opened).dt.to_period("W").astype(str).to_numpy()
    unique=np.unique(groups);blocks={g:np.flatnonzero(groups==g) for g in unique}
    rng=np.random.default_rng(8401);auc=[];ap=[]
    for _ in range(samples):
        ix=np.concatenate([blocks[g] for g in rng.choice(unique,len(unique),replace=True)])
        if len(np.unique(y[ix]))<2:continue
        auc.append(roc_auc_score(y[ix],p1[ix])-roc_auc_score(y[ix],p0[ix]))
        ap.append(average_precision_score(y[ix],p1[ix])-average_precision_score(y[ix],p0[ix]))
    return dict(groups=len(unique),valid_resamples=len(auc),
        auc_delta=float(roc_auc_score(y,p1)-roc_auc_score(y,p0)),
        auc_low=float(np.quantile(auc,.025)),auc_high=float(np.quantile(auc,.975)),
        ap_delta=float(average_precision_score(y,p1)-average_precision_score(y,p0)),
        ap_low=float(np.quantile(ap,.025)),ap_high=float(np.quantile(ap,.975)))


def ordered_ids(ids, status):
    return status.loc[ids].sort_values("decision_at",kind="mergesort").index


def partitions(facts, completed, status):
    ordered=facts.sort_values("opened_at",kind="mergesort").index
    cuts={q:facts.loc[ordered[int(round(q*len(ordered)))],"opened_at"] for q in [.5,.6,.7,.8]}
    valid=facts.resolution_hours.gt(0)&np.isfinite(facts.resolution_hours)
    masks={
        'development':valid & facts.opened_at.lt(cuts[.5]) & completed.lt(cuts[.5]),
        'selection':valid & facts.opened_at.ge(cuts[.5]) & facts.opened_at.lt(cuts[.6]) & completed.lt(cuts[.7]),
        'train':valid & facts.opened_at.lt(cuts[.7]) & completed.lt(cuts[.7]),
        'calibration':valid & facts.opened_at.ge(cuts[.7]) & facts.opened_at.lt(cuts[.8]) & completed.lt(cuts[.8]),
        'test':valid & facts.opened_at.ge(cuts[.8])}
    return {name:ordered_ids(facts.index[mask],status) for name,mask in masks.items()},cuts


def assert_partitions(parts, facts, completed, status, cuts):
    for a,b in [('development','selection'),('train','calibration'),('train','test'),('calibration','test')]:
        assert set(parts[a]).isdisjoint(parts[b]),(a,b)
    for name,cut in [('development',.5),('selection',.7),('train',.7),('calibration',.8)]:
        assert completed.loc[parts[name]].lt(cuts[cut]).all()
        assert status.loc[parts[name],'decision_at'].lt(cuts[cut]).all()
    for name,ids in parts.items():
        assert status.loc[ids,'open_supported'].all(),name
        assert facts.loc[ids,'resolved_at'].gt(status.loc[ids,'decision_at']).all(),name


def supported(ids,y):
    return len(ids)>=20 and y.loc[ids].nunique()==2


def run_task(out, ds, task, base, richer, status, facts, completed, cfg, protocol):
    all_parts,cuts=partitions(facts,completed,status)
    full_train=all_parts['train'];full_dev=all_parts['development']
    if task=='event5':
        final_threshold=float(facts.loc[full_train,'resolution_hours'].quantile(.75))
        dev_threshold=float(facts.loc[full_dev,'resolution_hours'].quantile(.75))
        y=facts.resolution_hours.gt(final_threshold).astype(int)
        ydev=facts.resolution_hours.gt(dev_threshold).astype(int)
        final_ok=eligible_before_threshold(status,final_threshold)
        dev_ok=eligible_before_threshold(status,dev_threshold)
    else:
        final_threshold=dev_threshold=4.
        y=ydev=(facts.resolved_at-status.decision_at).dt.total_seconds().div(3600).gt(4).astype(int)
        final_ok=dev_ok=status.open_supported
    parts={n:ids.intersection(status.index[(dev_ok if n in ['development','selection'] else final_ok)])
           for n,ids in all_parts.items()}
    parts={n:ordered_ids(ids,status) for n,ids in parts.items()}
    assert_partitions(parts,facts,completed,status,cuts)
    prefix=f'{ds}_{task}'
    population=dict(dataset=ds,task=task,threshold=final_threshold,development_threshold=dev_threshold,
        cuts={str(k):str(v) for k,v in cuts.items()},partitions={n:dict(n=len(ids),positives=int((ydev if n in ['development','selection'] else y).loc[ids].sum()),ids_sha256=frame_digest(pd.Series(ids.astype(str)))) for n,ids in parts.items()})
    write_json_atomic(out/f'{prefix}_population.json',population)
    # Explicitly record all cohorts, not only cases with successful models.
    for name,ids in parts.items():
        cohort=status.loc[ids,['opened_at','decision_at','elapsed_hours']].copy()
        cohort['resolved_at']=facts.loc[ids,'resolved_at'];cohort['completed_at']=completed.loc[ids]
        cohort['y']=(ydev if name in ['development','selection'] else y).loc[ids]
        cohort.index.name='incident_id';cohort.to_csv(out/f'{prefix}_{name}_cohort.csv.gz',compression='gzip')
    if not all(supported(parts[n],ydev if n in ['development','selection'] else y) for n in ['development','selection','train','test']):
        print(prefix,'UNSUPPORTED',population['partitions'],flush=True)
        return [],[],[]
    rows=[];selected=[];preds={};fit_meta={};tuning=[]
    for family in ['gb','catboost']:
        for policy in protocol['policies']:
            frame=policy_frame(base,richer,policy)
            forbidden=['resolved','closed','sla','arrival','backlog','knowledge','notify']
            assert not any(any(s in c for s in forbidden) for c in frame),frame.columns
            dev,sel=parts['development'],parts['selection']
            mats,cats=prepare(frame,dev,[sel],cfg,family)
            candidates=[]
            for ci,params in enumerate(protocol['model_candidates'][family]):
                m=fit_model(family,params,mats[0],ydev.loc[dev].to_numpy(int),cats)
                p=m.predict_proba(mats[1])[:,1]
                score=metrics(ydev.loc[sel].to_numpy(int),p)
                entry=dict(dataset=ds,task=task,family=family,policy=policy,candidate=ci,params=params,**score)
                tuning.append(entry);candidates.append((score['auroc'],score['ap'],-ci,params))
            params=max(candidates,key=lambda c:c[:3])[3]
            key=f'{prefix}_{family}_{policy}'
            # Persist selection before any prediction on the inspected test period.
            selection=dict(key=key,params=params,development_frame=frame_digest(frame.loc[dev]),selection_frame=frame_digest(frame.loc[sel]),
                development_labels=frame_digest(ydev.loc[dev]),selection_labels=frame_digest(ydev.loc[sel]))
            selected.append(selection)
            write_json_atomic(out/f'{key}_selection.json',selection)
            tr,ca,te=parts['train'],parts['calibration'],parts['test']
            mats,cats=prepare(frame,tr,[ca,te],cfg,family)
            m=fit_model(family,params,mats[0],y.loc[tr].to_numpy(int),cats)
            p=m.predict_proba(mats[2])[:,1]
            pc=m.predict_proba(mats[1])[:,1] if len(ca) else np.array([])
            calibrated,cal_meta=calibrate(y.loc[ca].to_numpy(int),pc,p)
            scores=dict(incident_id=te.astype(str),y=y.loc[te].to_numpy(int),p=p,
                        opened_at=facts.loc[te,'opened_at'].astype(str).to_numpy(),
                        decision_at=status.loc[te,'decision_at'].astype(str).to_numpy(),
                        elapsed_hours=status.loc[te,'elapsed_hours'].to_numpy())
            if calibrated is not None:scores['p_calibrated']=calibrated
            path=out/'predictions'/f'{key}.csv.gz';pd.DataFrame(scores).to_csv(path,index=False,compression='gzip')
            cal_path=out/'predictions'/f'{key}_calibration.csv.gz'
            pd.DataFrame(dict(incident_id=ca.astype(str),y=y.loc[ca].to_numpy(int),p=pc)).to_csv(cal_path,index=False,compression='gzip')
            meta=dict(key=key,params=params,selection=selection,features=frame.columns.tolist(),cat_features=cats,
                train_frame=frame_digest(frame.loc[tr]),calibration_frame=frame_digest(frame.loc[ca]),test_frame=frame_digest(frame.loc[te]),
                train_labels=frame_digest(y.loc[tr]),calibration=cal_meta,prediction_sha256=digest_file(path),calibration_sha256=digest_file(cal_path))
            meta['fingerprint']=json_digest(meta);write_json_atomic(out/f'{key}_provenance.json',meta)
            score=metrics(y.loc[te].to_numpy(int),p)
            row=dict(key=key,dataset=ds,task=task,family=family,policy=policy,variant='raw',**score);rows.append(row)
            if calibrated is not None:rows.append(dict(key=key,dataset=ds,task=task,family=family,policy=policy,variant='calibrated',**metrics(y.loc[te].to_numpy(int),calibrated)))
            preds[key]=p;fit_meta[key]=(family,policy)
            print(key,'n=',len(te),'AUC=',round(score['auroc'],4),'AP=',round(score['ap'],4),flush=True)
    pd.DataFrame([{**r,'params':json.dumps(r['params'])} for r in tuning]).to_csv(out/f'{prefix}_tuning.csv',index=False)
    te=parts['test'];yt=y.loc[te].to_numpy(int);opened=facts.loc[te,'opened_at']
    pairs=[]
    for family in ['gb','catboost']:
        for p0,p1 in [('elapsed','dynamic'),('static_plus_elapsed','dynamic'),('static_plus_elapsed','timing'),('dynamic','timing')]:
            key0=f'{prefix}_{family}_{p0}';key1=f'{prefix}_{family}_{p1}'
            pairs.append(dict(dataset=ds,task=task,key0=key0,key1=key1,**pair_intervals(yt,preds[key0],preds[key1],opened)))
    for policy in ['static_plus_elapsed','timing']:
        key0=f'{prefix}_gb_{policy}';key1=f'{prefix}_catboost_{policy}'
        pairs.append(dict(dataset=ds,task=task,key0=key0,key1=key1,**pair_intervals(yt,preds[key0],preds[key1],opened)))
    review=[]
    # Actual prediction lead, measured to the evaluated endpoint; no saved-hours claim.
    lead=(facts.loc[te,'resolved_at']-status.loc[te,'decision_at']).dt.total_seconds()/3600
    for budget in protocol['budgets']:
        for key,p in {**preds,'oldest_first':status.loc[te,'elapsed_hours'].to_numpy()}.items():
            result=weekly_review(yt,p,opened,budget,te,lead=lead)
            review.append(dict(dataset=ds,task=task,key=key,budget=budget,**result))
        review.append(dict(dataset=ds,task=task,key='random_expected',budget=budget,**random_review(yt,opened,budget)))
    review_pairs=[]
    for budget in protocol['budgets']:
        for family in ['gb','catboost']:
            key1=f'{prefix}_{family}_timing'
            for key0 in [f'{prefix}_{family}_static_plus_elapsed','oldest_first']:
                p0=preds[key0] if key0 in preds else status.loc[te,'elapsed_hours'].to_numpy()
                review_pairs.append(dict(dataset=ds,task=task,budget=budget,key0=key0,key1=key1,
                    **review_contrast(yt,p0,preds[key1],opened,budget,te)))
    pd.DataFrame(review_pairs).to_csv(out/f'{prefix}_review_pairs.csv',index=False)
    # Negative control does not select a model or alter reported predictors.
    tr=parts['train'];frame=policy_frame(base,richer,'timing')
    mats,cats=prepare(frame,tr,[te],cfg,'gb')
    shuffled=np.random.default_rng(913).permutation(y.loc[tr].to_numpy(int))
    control=fit_model('gb',protocol['model_candidates']['gb'][0],mats[0],shuffled,cats)
    control_p=control.predict_proba(mats[1])[:,1]
    write_json_atomic(out/f'{prefix}_negative_control.json',metrics(yt,control_p))
    pd.DataFrame(rows).to_csv(out/f'{prefix}_metrics.csv',index=False)
    pd.DataFrame(pairs).to_csv(out/f'{prefix}_pairs.csv',index=False)
    pd.DataFrame(review).to_csv(out/f'{prefix}_review.csv',index=False)
    return rows,pairs,review


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--out',default='outputs/incidentlens_extension_20261116')
    parser.add_argument('--datasets',nargs='+',default=['uci','bpic2014']);parser.add_argument('--tasks',nargs='+',default=['event5','clock1','clock4','clock8'])
    args=parser.parse_args();out=Path(args.out)
    protocol=json.loads((ROOT/'configs/incidentlens_extension.json').read_text())
    signature=runtime_signature()
    source=[Path(__file__).resolve(),ROOT/'configs/incidentlens_extension.json']
    config={ds:yaml.safe_load((ROOT/CONFIGS[ds]).read_text()) for ds in args.datasets}
    manifest=dict(protocol=protocol,runtime=signature,extension_sources={str(p.relative_to(ROOT)):digest_file(p) for p in source},
        configs=config,dataset_hashes={ds:digest_file(cfg['dataset']['path']) for ds,cfg in config.items()},
        catboost=importlib.metadata.version('catboost'),datasets=args.datasets,tasks=args.tasks)
    ensure_manifest(out,manifest)
    # A completed or partial run is immutable. Use a fresh output folder rather
    # than silently accepting or overwriting predictions with unknown provenance.
    if (out/'STARTED.json').exists():raise ValueError('Run already started; preserve it and use a fresh --out')
    write_json_atomic(out/'STARTED.json',dict(manifest_sha256=digest_file(out/'manifest.json')))
    (out/'predictions').mkdir(exist_ok=True)
    all_rows=[];all_pairs=[];all_review=[]
    for ds,cfg in config.items():
        raw=load_event_log(cfg);facts=build_incident_facts(raw);completed=completion_times(raw,facts)
        for task in args.tasks:
            base,richer,status=(event_five(raw,facts,cfg,ds) if task=='event5' else scheduled_snapshot(raw,facts,cfg,ds,int(task.removeprefix('clock'))))
            rows,pairs,review=run_task(out,ds,task,base,richer,status,facts,completed,cfg,protocol)
            all_rows+=rows;all_pairs+=pairs;all_review+=review
            for name,values in [('metrics',all_rows),('paired_comparisons',all_pairs),('review_budgets',all_review)]:
                pd.DataFrame(values).to_csv(out/f'{name}.csv',index=False)
    write_json_atomic(out/'COMPLETE.json',dict(metric_rows=len(all_rows),paired_comparisons=len(all_pairs)))


if __name__=='__main__':main()
