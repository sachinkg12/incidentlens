"""Hourly review of newly scored incidents; never uses future batch inventory.

Scores come from the frozen clock-one models. Each case is eligible for one
batch only, at the next hourly boundary after scoring (at most one hour later).
Four-hour labels remain anchored at scoring. Eligibility is adjudicated offline
with endpoint timestamps, so this does not prove a live status detector.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import numpy as np
import pandas as pd
from incidentlens.data.loader import load_event_log
from incidentlens.labels.difficulty import build_incident_facts
from incidentlens.evaluation.provenance import digest_file,ensure_manifest,write_json_atomic


def replay(frame,budget,mode='fraction'):
    df=frame.copy()
    assert df.incident_id.is_unique
    assert df.decision_at.le(df.review_at).all(),'Future score cannot enter a past decision'
    assert df.target_at.gt(df.review_at).all(),'Outcome deadline must still be in the future'
    df['selected']=False
    credits=0.
    for at,group in df.groupby('review_at',sort=True):
        if mode=='fraction':
            credits+=budget*len(group)
            n=min(len(group),int(np.floor(credits+1e-9)))
            credits-=n
            assert credits>=-1e-8
        elif mode=='slots':n=min(len(group),int(budget))
        else:raise ValueError(mode)
        chosen=group.sort_values(['score','incident_id'],ascending=[False,True],kind='mergesort').head(n).index
        df.loc[chosen,'selected']=True
    return df


def capture_interval(frame0,frame1,samples=1000):
    assert frame0.incident_id.tolist()==frame1.incident_id.tolist()
    assert frame0.y.tolist()==frame1.y.tolist()
    groups=frame0.review_at.dt.to_period('W').astype(str)
    data=pd.DataFrame({'group':groups,'y':frame0.y,'delta':frame1.selected.astype(int)*frame1.y-frame0.selected.astype(int)*frame0.y})
    grouped=data.groupby('group')[['y','delta']].sum().to_numpy()
    rng=np.random.default_rng(8401);values=[]
    for _ in range(samples):
        ix=rng.integers(0,len(grouped),len(grouped));den=grouped[ix,0].sum()
        if den:values.append(grouped[ix,1].sum()/den)
    return dict(groups=len(grouped),recall_delta=float(data.delta.sum()/data.y.sum()),
        recall_low=float(np.quantile(values,.025)),recall_high=float(np.quantile(values,.975)))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',default='outputs/incidentlens_extension_20261116')
    run=Path(parser.parse_args().run);out=run/'hourly_replay'
    assert json.loads((run/'verification.json').read_text())['all_checks_passed']
    parent=json.loads((run/'manifest.json').read_text())
    protocol=dict(task='clock1 frozen scores; four-hour outcome remains anchored at scoring',
        inventory='new scores from preceding hour only; next hourly boundary; no pending backlog carried forward',
        eligibility='strictly unresolved at review; no observed terminal prefix at review; complete-case endpoint adjudication',
        fractions=[.05,.10,.20],slots=[1,2,5],seed=8401,
        fraction_budget='token credit accrues as fraction times current eligible batch size; only past/current arrivals generate credits; residual credit carries forward',
        uncertainty='1000 review-week block resamples; conditional on frozen predictions and realized review actions',
        evaluation='exploratory offline replay; no intervention effects, real staffing model, cost savings, or live status validation')
    files=sorted((run/'predictions').glob('*_clock1_*.csv.gz'))
    manifest=dict(protocol=protocol,source_sha256=digest_file(__file__),parent_manifest_sha256=digest_file(run/'manifest.json'),
        prediction_sha256={str(p.relative_to(run)):digest_file(p) for p in files})
    ensure_manifest(out,manifest)
    if (out/'COMPLETE.json').exists():raise ValueError('Completed replay is immutable')
    rows=[];contrasts=[];counts={}
    for ds,cfg in parent['configs'].items():
        raw=load_event_log(cfg);facts=build_incident_facts(raw)
        models={}
        for family,policy in [('gb','static_plus_elapsed'),('gb','timing'),('catboost','static_plus_elapsed'),('catboost','dynamic'),('catboost','timing')]:
            key=f'{ds}_clock1_{family}_{policy}'
            frame=pd.read_csv(run/'predictions'/f'{key}.csv.gz',dtype={'incident_id':str})
            frame['decision_at']=pd.to_datetime(frame.decision_at)
            frame['review_at']=frame.decision_at.dt.ceil('h')
            frame['target_at']=frame.decision_at+pd.Timedelta(hours=4)
            frame['score']=frame.p
            models[key]=frame
        common=next(iter(models.values())).copy()
        allowed=facts.resolved_at.reindex(common.incident_id).to_numpy()>common.review_at.to_numpy()
        terminal=raw.events[raw.events.incident_state.isin(cfg['analysis']['terminal_states'])]
        first_terminal=terminal.groupby('incident_id').sys_updated_at.min().reindex(common.incident_id).to_numpy()
        allowed &= pd.isna(first_terminal)|(first_terminal>common.review_at.to_numpy())
        ids=common.loc[allowed,'incident_id'].tolist()
        for key in models:models[key]=models[key][models[key].incident_id.isin(ids)].reset_index(drop=True)
        common=next(iter(models.values())).copy()
        assert (common.review_at-common.decision_at).between(pd.Timedelta(0),pd.Timedelta(hours=1)).all()
        assert common.target_at.gt(common.review_at).all()
        old=common.copy();old['score']=(old.review_at-pd.to_datetime(old.opened_at)).dt.total_seconds()/3600
        models['oldest_first']=old
        random=common.copy();random['score']=[int(hashlib.sha256(f'8401:{i}'.encode()).hexdigest()[:13],16)/16**13 for i in random.incident_id]
        models['random_seeded']=random
        counts[ds]=dict(scored_cases=len(allowed),eligible_cases=len(common),excluded_resolved_or_terminal=int((~allowed).sum()),
            positives=int(common.y.sum()),review_hours=int(common.review_at.nunique()),review_weeks=int(common.review_at.dt.to_period('W').nunique()))
        for mode,budgets in [('fraction',protocol['fractions']),('slots',protocol['slots'])]:
            for budget in budgets:
                results={}
                for key,frame in models.items():
                    result=replay(frame,budget,mode);results[key]=result
                    path=out/f'{ds}_{mode}_{budget}_{key}_decisions.csv.gz'
                    result.to_csv(path,index=False,compression='gzip')
                    chosen=result[result.selected];captured=int(chosen.y.sum())
                    lead=(facts.resolved_at.reindex(chosen.incident_id).to_numpy()-chosen.decision_at.to_numpy())/np.timedelta64(1,'h')
                    rows.append(dict(dataset=ds,mode=mode,budget=budget,key=key,n=len(frame),positives=int(frame.y.sum()),
                        reviewed=len(chosen),captured=captured,false_reviews=len(chosen)-captured,
                        review_fraction=len(chosen)/len(frame),recall=captured/frame.y.sum(),
                        precision=captured/len(chosen) if len(chosen) else None,
                        median_lead_to_resolution_hours=float(np.median(lead[chosen.y.eq(1)])) if captured else None))
                assert len({int(r.selected.sum()) for r in results.values()})==1
                for key0 in ['oldest_first',f'{ds}_clock1_catboost_static_plus_elapsed']:
                    key1=f'{ds}_clock1_catboost_timing'
                    contrasts.append(dict(dataset=ds,mode=mode,budget=budget,key0=key0,key1=key1,
                        **capture_interval(results[key0],results[key1])))
    pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False)
    pd.DataFrame(contrasts).to_csv(out/'paired_comparisons.csv',index=False)
    write_json_atomic(out/'COMPLETE.json',dict(source_counts=counts,policy_rows=len(rows),paired_contrasts=len(contrasts)))
    print(json.dumps(counts,indent=2))


if __name__=='__main__':main()
