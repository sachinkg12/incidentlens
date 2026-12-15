"""Independent source/clock/label/budget checks of every hourly replay action."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from incidentlens.data.loader import load_event_log
from incidentlens.labels.difficulty import build_incident_facts
from incidentlens.evaluation.provenance import digest_file,write_json_atomic


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',default='outputs/incidentlens_extension_20261116')
    run=Path(parser.parse_args().run);out=run/'hourly_replay'
    assert (out/'COMPLETE.json').exists()
    manifest=json.loads((out/'manifest.json').read_text());parent=json.loads((run/'manifest.json').read_text())
    assert digest_file(ROOT/'scripts/evaluate_incidentlens_hourly.py')==manifest['source_sha256']
    assert digest_file(run/'manifest.json')==manifest['parent_manifest_sha256']
    for name,h in manifest['prediction_sha256'].items():assert digest_file(run/name)==h,name
    metrics=pd.read_csv(out/'metrics.csv');counts=dict(policy_rows=0,decision_rows=0,future_scores=0,post_resolution_reviews=0)
    for ds,cfg in parent['configs'].items():
        raw=load_event_log(cfg);facts=build_incident_facts(raw)
        terminal=raw.events[raw.events.incident_state.isin(cfg['analysis']['terminal_states'])].groupby('incident_id').sys_updated_at.min()
        for row in metrics[metrics.dataset.eq(ds)].itertuples():
            path=out/f'{ds}_{row.mode}_{row.budget}_{row.key}_decisions.csv.gz'
            # pandas float formatting differs for fixed integer scenario names.
            if not path.exists():path=out/f'{ds}_{row.mode}_{int(row.budget)}_{row.key}_decisions.csv.gz'
            df=pd.read_csv(path,dtype={'incident_id':str},parse_dates=['decision_at','review_at','target_at'])
            assert df.incident_id.is_unique
            assert df.decision_at.le(df.review_at).all()
            assert (df.review_at-df.decision_at).between(pd.Timedelta(0),pd.Timedelta(hours=1)).all()
            assert df.target_at.eq(df.decision_at+pd.Timedelta(hours=4)).all()
            assert df.review_at.lt(df.target_at).all()
            assert (facts.resolved_at.reindex(df.incident_id).to_numpy()>df.review_at.to_numpy()).all()
            t=terminal.reindex(df.incident_id).to_numpy()
            assert (pd.isna(t)|(t>df.review_at.to_numpy())).all()
            truth=(facts.resolved_at.reindex(df.incident_id).to_numpy()>df.target_at.to_numpy()).astype(int)
            assert np.array_equal(truth,df.y)
            source=pd.read_csv(run/'predictions'/f'{ds}_clock1_catboost_timing.csv.gz',dtype={'incident_id':str}).set_index('incident_id')
            expected_review=pd.to_datetime(source.decision_at).dt.ceil('h')
            r=facts.resolved_at.reindex(source.index)
            t=terminal.reindex(source.index)
            expected_ids=source.index[r.gt(expected_review)&(t.isna()|t.gt(expected_review))]
            assert set(df.incident_id)==set(expected_ids)
            assert pd.to_datetime(source.loc[df.incident_id,'decision_at']).tolist()==df.decision_at.tolist()
            if row.key not in ['oldest_first','random_seeded']:
                p=pd.read_csv(run/'predictions'/f'{row.key}.csv.gz',dtype={'incident_id':str}).set_index('incident_id')
                assert np.allclose(p.loc[df.incident_id,'p'],df.score,atol=1e-12)
            credits=0.;seen=0;reviewed=0
            for _,group in df.groupby('review_at',sort=True):
                if row.mode=='fraction':
                    credits+=row.budget*len(group);n=min(len(group),int(np.floor(credits+1e-9)));credits-=n
                else:n=min(len(group),int(row.budget))
                expected=group.sort_values(['score','incident_id'],ascending=[False,True]).head(n).incident_id.tolist()
                assert set(group.loc[group.selected,'incident_id'])==set(expected)
                seen+=len(group);reviewed+=n
                if row.mode=='fraction':assert reviewed<=np.floor(row.budget*seen+1e-8)
            captured=int(df.loc[df.selected,'y'].sum())
            assert len(df)==row.n and reviewed==row.reviewed and captured==row.captured
            assert abs(captured/df.y.sum()-row.recall)<1e-12
            counts['policy_rows']+=1;counts['decision_rows']+=len(df)
        group=metrics[metrics.dataset.eq(ds)].groupby(['mode','budget']).reviewed.nunique()
        assert group.eq(1).all()
    pairs=pd.read_csv(out/'paired_comparisons.csv')
    for row in pairs.itertuples():
        subset=metrics[metrics.dataset.eq(row.dataset)&metrics['mode'].eq(row.mode)&metrics.budget.eq(row.budget)].set_index('key')
        assert abs(subset.loc[row.key1,'recall']-subset.loc[row.key0,'recall']-row.recall_delta)<1e-12
    counts['paired_contrasts']=len(pairs);counts['all_checks_passed']=True
    write_json_atomic(out/'verification.json',counts)
    print(json.dumps(counts,indent=2))


if __name__=='__main__':main()
