"""Source reconstruction of horizon evidence, cutoffs, scores, and review actions."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import numpy as np
import pandas as pd
import incidentlens_horizon_v3 as h
from incidentlens_validation_v2 import core_grid
from incidentlens.data.loader import load_event_log
from incidentlens.evaluation.provenance import digest_file,frame_digest,json_digest,write_json_atomic


def reconstruct(raw,states,horizon,decision_hours=1):
    rows=[]
    for iid,group in raw.events.groupby('incident_id',sort=False):
        first=group.iloc[0];start=first.sys_updated_at;decision=start+pd.Timedelta(hours=decision_hours);deadline=decision+pd.Timedelta(hours=horizon)
        t=group.loc[group.incident_state.isin(states),'sys_updated_at']
        terminal=t.min() if len(t) else pd.NaT
        later=group.loc[group.sys_updated_at.ge(deadline),'sys_updated_at']
        witness=later.min() if len(later) else pd.NaT
        negative=pd.notna(terminal) and terminal<=deadline
        y=0 if negative else (1 if pd.notna(witness) else pd.NA)
        known=terminal if negative else witness
        age=(decision-first.opened_at).total_seconds()/3600
        rows.append(dict(incident_id=iid,first_observed_at=start,opened_at=first.opened_at,decision_at=decision,deadline_at=deadline,
            first_terminal_at=terminal,last_record_at=group.sys_updated_at.max(),witness_at=witness,y=y,label_available_at=known,
            elapsed_hours=age,eligible=pd.notna(start) and age>=0 and (pd.isna(terminal) or terminal>decision)))
    cases=pd.DataFrame(rows).set_index('incident_id');cases['y']=cases.y.astype('Int64')
    return cases


def independent_available(cases,cut,rule):
    mask=cases.eligible&cases.y.notna()&cases.deadline_at.lt(cut)&cases.label_available_at.lt(cut)
    if rule=='trace_complete':mask &= cases.first_terminal_at.notna()&cases.last_record_at.lt(cut)
    elif rule=='terminal_observed':mask &= cases.first_terminal_at.lt(cut)
    else:assert rule=='horizon_witness'
    return mask


def verify_actions(df,rows):
    assert df.incident_id.is_unique
    allowed=df.first_terminal_at.isna()|df.first_terminal_at.gt(df.review_at)
    assert np.array_equal(allowed,df.review_eligible)
    assert df.decision_at.le(df.review_at).all() and df.review_at.lt(df.target_at).all()
    for row in rows.itertuples():
        budget=int(row.budget) if row.mode=='slots' else row.budget
        flag=f'selected_{row.mode}_{budget}';credits=0.;selected=[]
        for _,group in df[allowed].groupby('review_at',sort=True):
            if row.mode=='fraction':
                credits+=row.budget*len(group);n=min(len(group),int(np.floor(credits+1e-9)));credits-=n
            else:n=min(len(group),int(row.budget))
            chosen=group.sort_values(['score','incident_id'],ascending=[False,True]).head(n).incident_id
            selected+=chosen.tolist()
        assert set(df.loc[df[flag],'incident_id'])==set(selected)
        hits=int(df.loc[df[flag],'y'].sum())
        assert hits==row.captured and len(selected)==row.reviewed and int(allowed.sum())==row.n


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',default='outputs/incidentlens_horizon_20261117')
    parser.add_argument('--report');args=parser.parse_args()
    out=Path(args.run);assert (out/'COMPLETE.json').exists()
    manifest=json.loads((out/'manifest.json').read_text());protocol=manifest['protocol']
    for name,sha in manifest.get('helper_sources',{}).items():assert digest_file(ROOT/name)==sha,name
    if 'engineering_test_path' in manifest:assert digest_file(ROOT/manifest['engineering_test_path'])==manifest['engineering_test_sha256']
    for files in [manifest['runtime']['source_hashes'],manifest['horizon_sources']]:
        for name,value in files.items():assert digest_file(ROOT/name)==value,name
    old=ROOT/'outputs/incidentlens_extension_20261116/IncidentLens_IncidentLens_replication.zip'
    assert digest_file(old)==protocol['prior_archive_sha256']
    metrics=pd.read_csv(out/'metrics.csv');cohorts=pd.read_csv(out/'cohorts.csv');reviews=pd.read_csv(out/'reviews.csv')
    complete=json.loads((out/'COMPLETE.json').read_text())
    core_grid(out,manifest,metrics,cohorts,reviews,complete)
    counts=dict(source_case_rows=0,classifiers=0,prediction_rows=0,calibration_rows=0,metric_rows=0,review_scenarios=0,unknown_labels_preserved=0,prior_archive_unchanged=True)
    assert not metrics[['key','variant']].duplicated().any()
    for ds,cfg in manifest['configs'].items():
        raw=load_event_log(cfg);assert raw.dataset_hash==manifest['data_hashes'][ds]
        for horizon in protocol['horizons_hours']:
            cases=reconstruct(raw,protocol['terminal_states'][ds],horizon,h.decision_hours(protocol))
            saved=pd.read_csv(out/f'{ds}_h{horizon}_cases.csv.gz',dtype={'incident_id':str}).set_index('incident_id')
            assert saved.index.equals(cases.index)
            for col in ['first_observed_at','opened_at','decision_at','deadline_at','first_terminal_at','last_record_at','witness_at','label_available_at']:
                assert pd.to_datetime(saved[col]).equals(cases[col].astype('datetime64[ns]')) or pd.to_datetime(saved[col]).tolist()==cases[col].tolist(),(ds,col)
            np.testing.assert_allclose(pd.to_numeric(saved.y,errors='coerce'),cases.y.to_numpy(float,na_value=np.nan),equal_nan=True)
            assert np.array_equal(saved.eligible,cases.eligible)
            counts['source_case_rows']+=len(cases);counts['unknown_labels_preserved']+=int(cases.y.isna().sum())
            frame=h.snapshot(raw,cases,cfg,ds)
            ordered=cases.sort_values('first_observed_at',kind='mergesort').index
            def boundary(q):return cases.loc[ordered[int(round(q*len(ordered)))],'first_observed_at'] if q<1 else pd.Timestamp.max
            for spec in protocol['folds']:
                fold=f"f{int(100*spec['train_fraction'])}";cut=boundary(spec['train_fraction']);cal_end=boundary(spec['calibration_end']);stop=boundary(spec['test_end'])
                tra=cases.first_observed_at.lt(cut);caa=cases.first_observed_at.ge(cut)&cases.first_observed_at.lt(cal_end)
                tea=cases.first_observed_at.ge(cal_end)&cases.first_observed_at.lt(stop)
                te=cases.loc[tea&cases.eligible&cases.y.notna()].sort_values('decision_at',kind='mergesort').index
                for rule in h.RULES:
                    tr=cases.loc[tra&independent_available(cases,cut,rule)].sort_values('decision_at',kind='mergesort').index
                    ca=cases.loc[caa&independent_available(cases,cal_end,rule)].sort_values('decision_at',kind='mergesort').index
                    assert set(tr).isdisjoint(ca) and set(tr).isdisjoint(te) and set(ca).isdisjoint(te)
                    row=cohorts[cohorts.dataset.eq(ds)&cohorts.fold.eq(fold)&cohorts.horizon.eq(horizon)&cohorts.rule.eq(rule)].iloc[0]
                    assert (row.train_n,row.calibration_n,row.test_n)==(len(tr),len(ca),len(te))
                    assert (row.train_positive,row.calibration_positive,row.test_positive)==tuple(int(cases.loc[ix,'y'].sum()) for ix in [tr,ca,te])
                    for policy in protocol['features']:
                        key=f'{ds}_{fold}_h{horizon}_{rule}_{policy}'
                        mr=metrics[metrics.key.eq(key)];rawrow=mr[mr.variant.eq('raw')].iloc[0]
                        if rawrow.status!='ok':
                            assert len(tr)<30 or cases.loc[tr,'y'].nunique()<2 or not len(te)
                            continue
                        path=out/'predictions'/f'{key}.csv.gz';pred=pd.read_csv(path,dtype={'incident_id':str},parse_dates=['decision_at','deadline_at','review_at','target_at']).set_index('incident_id')
                        assert pred.index.equals(te)
                        assert np.array_equal(pred.y,cases.loc[te,'y'].to_numpy(int))
                        assert pred.p.between(0,1).all()
                        meta=json.loads((out/'predictions'/f'{key}.meta.json').read_text());fingerprint=meta.pop('fingerprint')
                        assert json_digest(meta)==fingerprint
                        assert digest_file(path)==meta['prediction_sha256']
                        assert digest_file(out/'predictions'/f'{key}_calibration.csv.gz')==meta['calibration_sha256']
                        assert meta['train_ids']==tr.astype(str).tolist()
                        feats=h.selected_frame(frame,policy)
                        assert meta['features']==feats.columns.tolist()
                        assert frame_digest(feats.loc[tr])==meta['train_frame_sha256']
                        assert frame_digest(feats.loc[te])==meta['test_frame_sha256']
                        assert frame_digest(cases.loc[tr,'y'])==meta['train_labels_sha256']
                        for param,value in protocol['model'].items():
                            if param!='family':assert meta['model_params'][param]==value
                        assert np.allclose(pred.prior,float(cases.loc[tr,'y'].mean()))
                        cal=pd.read_csv(out/'predictions'/f'{key}_calibration.csv.gz',dtype={'incident_id':str})
                        for cr in h.RULES:
                            ids=cases.loc[caa&independent_available(cases,cal_end,cr)].sort_values('decision_at',kind='mergesort').index
                            scores=cal[cal.rule.eq(cr)].set_index('incident_id')
                            assert scores.index.equals(ids)
                            assert np.array_equal(scores.y,cases.loc[ids,'y'].to_numpy(int))
                            cm=meta['calibration'][cr];assert cm['ids']==ids.astype(str).tolist()
                            recalibrated,reconstructed_map=h.sigmoid(scores.y.to_numpy(int),scores.p.to_numpy(float),pred.p.to_numpy(float))
                            assert reconstructed_map['status']==cm['status'],(key,cr,'calibration status')
                            assert reconstructed_map['n']==cm['n']
                            for parameter in ['slope','intercept']:
                                if parameter in reconstructed_map:
                                    np.testing.assert_allclose(reconstructed_map[parameter],cm[parameter],rtol=1e-10,atol=1e-11)
                            if cm['status']=='ok':
                                cp=pred[f'p_cal_{cr}'];logit=np.log(np.clip(pred.p,1e-6,1-1e-6)/(1-np.clip(pred.p,1e-6,1-1e-6)))
                                assert cm['slope']>0
                                np.testing.assert_allclose(cp,recalibrated,rtol=1e-10,atol=1e-11)
                                assert np.allclose(cp,1/(1+np.exp(-(cm['slope']*logit+cm['intercept']))),atol=1e-12)
                            else:assert f'p_cal_{cr}' not in pred
                            counts['calibration_rows']+=len(scores)
                        for r in mr.itertuples():
                            if r.status!='ok':continue
                            p=pred.p if r.variant=='raw' else (pred.prior if r.variant=='training_prior' else pred['p_'+r.variant])
                            score=h.score_metrics(pred.y,p)
                            for k,v in score.items():
                                if v is None:assert pd.isna(getattr(r,k))
                                else:assert abs(getattr(r,k)-v)<1e-11,(key,k)
                            counts['metric_rows']+=1
                        pred['first_terminal_at']=cases.first_terminal_at.reindex(pred.index)
                        rr=reviews[reviews.dataset.eq(ds)&reviews.fold.eq(fold)&reviews.horizon.eq(horizon)&reviews.train_rule.eq(rule)&reviews.policy.eq(policy)]
                        verify_actions(pred.reset_index(),rr)
                        counts['review_scenarios']+=len(rr);counts['classifiers']+=1;counts['prediction_rows']+=len(pred)
                for baseline in ['oldest_first','random_seeded']:
                    pred=pd.read_csv(out/'predictions'/f'{ds}_{fold}_h{horizon}_baseline_{baseline}.csv.gz',dtype={'incident_id':str},parse_dates=['decision_at','review_at','target_at']).set_index('incident_id')
                    assert pred.index.equals(te);pred['first_terminal_at']=cases.first_terminal_at.reindex(pred.index)
                    rr=reviews[reviews.dataset.eq(ds)&reviews.fold.eq(fold)&reviews.horizon.eq(horizon)&reviews.train_rule.eq('baseline')&reviews.policy.eq(baseline)]
                    verify_actions(pred.reset_index(),rr);counts['review_scenarios']+=len(rr)
    complete=json.loads((out/'COMPLETE.json').read_text())
    assert counts['classifiers']==complete['classifiers']
    assert counts['review_scenarios']==complete['review_rows']
    counts['all_checks_passed']=True
    counts['supported_metric_rows']=counts['metric_rows']
    counts['metric_rows']=len(metrics)
    counts['exact_grid_coverage']=True
    counts['verifier_sha256']=digest_file(__file__)
    counts['coverage_contract_sha256']=digest_file(ROOT/'scripts/incidentlens_validation_v2.py')
    if args.report:write_json_atomic(Path(args.report),counts)
    print(json.dumps(counts,indent=2))


if __name__=='__main__':main()
