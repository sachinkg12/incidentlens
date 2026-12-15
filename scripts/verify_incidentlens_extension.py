"""Independent cohort, metric, provenance, and decision-count reconstruction."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'scripts'))
import incidentlens_extension as features
from incidentlens.data.loader import load_event_log
from incidentlens.labels.difficulty import build_incident_facts
from incidentlens.evaluation.provenance import digest_file,frame_digest,json_digest,write_json_atomic


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',default='outputs/incidentlens_extension_20261116')
    out=Path(parser.parse_args().run)
    assert (out/'COMPLETE.json').exists(),'Run incomplete'
    manifest=json.loads((out/'manifest.json').read_text())
    for sources in [manifest['runtime']['source_hashes'],manifest['extension_sources']]:
        for name,h in sources.items():assert digest_file(ROOT/name)==h,name
    baseline=ROOT/'outputs/incidentlens_20261116_v2/IncidentLens_IncidentLens_replication.zip'
    assert digest_file(baseline)==manifest['protocol']['baseline_archive_sha256']
    metrics=pd.read_csv(out/'metrics.csv');reviews=pd.read_csv(out/'review_budgets.csv')
    pairs=pd.read_csv(out/'paired_comparisons.csv')
    assert not metrics[['key','variant']].duplicated().any()
    counts=dict(cohort_rows=0,prediction_rows=0,fit_provenance=0,metric_rows=0,policy_rows=0,
        paired_contrasts=0,post_resolution_forecasts=0,baseline_archive_unchanged=True)
    source_checks={}
    for ds,cfg in manifest['configs'].items():
        raw=load_event_log(cfg);facts=build_incident_facts(raw);ev=raw.events
        assert raw.dataset_hash==manifest['dataset_hashes'][ds]
        g=ev.groupby('incident_id');latest=g.sys_updated_at.max()
        clocks=[latest,facts.resolved_at]
        if 'closed_at' in ev:clocks.append(g.closed_at.max())
        maturity=pd.concat(clocks,axis=1).max(axis=1).where(facts.resolved_at.notna())
        ordered=facts.sort_values('opened_at',kind='mergesort').index
        cuts={q:facts.loc[ordered[int(round(q*len(ordered)))],'opened_at'] for q in [.5,.6,.7,.8]}
        valid=facts.resolution_hours.gt(0)&np.isfinite(facts.resolution_hours)
        first=ev[ev.event_idx.eq(0)].set_index('incident_id').sys_updated_at
        masks={'development':valid&facts.opened_at.lt(cuts[.5])&maturity.lt(cuts[.5]),
          'selection':valid&facts.opened_at.ge(cuts[.5])&facts.opened_at.lt(cuts[.6])&maturity.lt(cuts[.7]),
          'train':valid&facts.opened_at.lt(cuts[.7])&maturity.lt(cuts[.7]),
          'calibration':valid&facts.opened_at.ge(cuts[.7])&facts.opened_at.lt(cuts[.8])&maturity.lt(cuts[.8]),
          'test':valid&facts.opened_at.ge(cuts[.8])}
        for task in manifest['tasks']:
            prefix=f'{ds}_{task}';population=json.loads((out/f'{prefix}_population.json').read_text())
            feature_base,feature_richer,feature_status=(features.event_five(raw,facts,cfg,ds) if task=='event5'
                else features.scheduled_snapshot(raw,facts,cfg,ds,int(task.removeprefix('clock'))))
            if task=='event5':
                decision=ev[ev.event_idx.eq(4)].set_index('incident_id').sys_updated_at.reindex(facts.index)
                window=ev[ev.event_idx.lt(5)]
            else:
                decision=(first+pd.Timedelta(hours=int(task.removeprefix('clock')))).reindex(facts.index)
                window=ev[ev.sys_updated_at.le(ev.incident_id.map(decision))]
            age=(decision-facts.opened_at).dt.total_seconds()/3600
            terminal=window[window.incident_state.isin(cfg['analysis']['terminal_states'])].incident_id.unique()
            eligible=decision.notna()&age.ge(0)&facts.resolved_at.gt(decision)&~facts.index.isin(terminal)
            if task!='event5' and 'sys_created_at' in ev:
                created=g.sys_created_at.max();eligible &= created.isna()|created.le(decision)
            cohorts={}
            for name,mask in masks.items():
                train_name='development' if name in ['development','selection'] else 'train'
                threshold=float(facts.loc[masks[train_name],'resolution_hours'].quantile(.75))
                ok=eligible & (age.le(threshold) if task=='event5' else True)
                expected=facts.index[mask&ok]
                expected=pd.DataFrame({'at':decision.loc[expected]}).sort_values('at',kind='mergesort').index
                cohort=pd.read_csv(out/f'{prefix}_{name}_cohort.csv.gz',dtype={'incident_id':str}).set_index('incident_id')
                assert cohort.index.tolist()==expected.astype(str).tolist(),(prefix,name)
                assert pd.to_datetime(cohort.decision_at).tolist()==decision.loc[expected].tolist()
                assert pd.to_datetime(cohort.opened_at).tolist()==facts.loc[expected,'opened_at'].tolist()
                assert pd.to_datetime(cohort.resolved_at).tolist()==facts.loc[expected,'resolved_at'].tolist()
                assert np.allclose(cohort.elapsed_hours,age.loc[expected])
                assert facts.loc[expected,'resolved_at'].gt(decision.loc[expected]).all()
                truth=(facts.loc[expected,'resolution_hours'].gt(threshold) if task=='event5' else
                    (facts.loc[expected,'resolved_at']-decision.loc[expected]).dt.total_seconds().div(3600).gt(4)).astype(int)
                assert np.array_equal(cohort.y,truth)
                assert len(cohort)==population['partitions'][name]['n']
                assert frame_digest(pd.Series(expected.astype(str)))==population['partitions'][name]['ids_sha256']
                if name!='test':
                    cutoff=cuts[{'development':.5,'selection':.7,'train':.7,'calibration':.8}[name]]
                    assert maturity.loc[expected].lt(cutoff).all()
                    assert decision.loc[expected].lt(cutoff).all()
                counts['cohort_rows']+=len(cohort);cohorts[name]=cohort
            for a,b in [('development','selection'),('train','calibration'),('train','test'),('calibration','test')]:
                assert set(cohorts[a].index).isdisjoint(cohorts[b].index)
            if task=='event5':
                old=pd.read_csv(ROOT/f'outputs/incidentlens_20261116_v2/predictions/{ds}_main_long_q75_prethreshold_k5_dynamic_gb_s42.csv.gz',dtype={'incident_id':str}).set_index('incident_id')
                assert set(old.index)==set(cohorts['test'].index)
                assert old.y.sort_index().equals(cohorts['test'].y.sort_index())
            for key in metrics.loc[metrics.dataset.eq(ds)&metrics.task.eq(task),'key'].unique():
                saved=pd.read_csv(out/'predictions'/f'{key}.csv.gz',dtype={'incident_id':str}).set_index('incident_id')
                assert saved.index.equals(cohorts['test'].index)
                assert saved.y.equals(cohorts['test'].y)
                assert pd.to_datetime(saved.decision_at).tolist()==pd.to_datetime(cohorts['test'].decision_at).tolist()
                assert saved.index.is_unique and saved.p.between(0,1).all()
                prov=json.loads((out/f'{key}_provenance.json').read_text());fingerprint=prov.pop('fingerprint')
                assert json_digest(prov)==fingerprint
                assert digest_file(out/'predictions'/f'{key}.csv.gz')==prov['prediction_sha256']
                assert digest_file(out/'predictions'/f'{key}_calibration.csv.gz')==prov['calibration_sha256']
                assert not any(any(s in n for s in ['resolved','closed','sla','arrival','backlog','knowledge','notify']) for n in prov['features'])
                selection=json.loads((out/f'{key}_selection.json').read_text())
                assert selection==prov['selection'] and selection['params']==prov['params']
                tuning=pd.read_csv(out/f'{prefix}_tuning.csv')
                family,policy=key.removeprefix(prefix+'_').split('_',1)
                frame=features.policy_frame(feature_base,feature_richer,policy)
                assert frame.columns.tolist()==prov['features']
                for name,field in [('train','train_frame'),('calibration','calibration_frame'),('test','test_frame')]:
                    assert frame_digest(frame.loc[cohorts[name].index])==prov[field],(key,field)
                assert frame_digest(frame.loc[cohorts['development'].index])==selection['development_frame']
                assert frame_digest(frame.loc[cohorts['selection'].index])==selection['selection_frame']
                if task=='event5':
                    final_threshold=float(facts.loc[masks['train'],'resolution_hours'].quantile(.75))
                    development_threshold=float(facts.loc[masks['development'],'resolution_hours'].quantile(.75))
                    final_y=facts.resolution_hours.gt(final_threshold).astype(int)
                    dev_y=facts.resolution_hours.gt(development_threshold).astype(int)
                else:
                    final_y=dev_y=(facts.resolved_at-feature_status.decision_at).dt.total_seconds().div(3600).gt(4).astype(int)
                assert frame_digest(final_y.loc[cohorts['train'].index])==prov['train_labels']
                assert frame_digest(dev_y.loc[cohorts['development'].index])==selection['development_labels']
                assert frame_digest(dev_y.loc[cohorts['selection'].index])==selection['selection_labels']
                tune=tuning[tuning.family.eq(family)&tuning.policy.eq(policy)].sort_values(['auroc','ap','candidate'],ascending=[False,False,True])
                assert json.loads(tune.iloc[0].params)==selection['params']
                cal=pd.read_csv(out/'predictions'/f'{key}_calibration.csv.gz',dtype={'incident_id':str}).set_index('incident_id')
                assert cal.index.equals(cohorts['calibration'].index) and cal.y.equals(cohorts['calibration'].y)
                for row in metrics[metrics.key.eq(key)].itertuples():
                    p=saved.p if row.variant=='raw' else saved.p_calibrated
                    assert np.isfinite(p).all() and p.between(0,1).all()
                    assert abs(roc_auc_score(saved.y,p)-row.auroc)<1e-12
                    assert abs(average_precision_score(saved.y,p)-row.ap)<1e-12
                    assert abs(brier_score_loss(saved.y,p)-row.brier)<1e-12
                    assert abs(log_loss(saved.y,p,labels=[0,1])-row.logloss)<1e-12
                    counts['metric_rows']+=1
                if 'p_calibrated' in saved:
                    a=prov['calibration']['slope'];b=prov['calibration']['intercept']
                    p=np.clip(saved.p.to_numpy(),1e-6,1-1e-6)
                    expected=1/(1+np.exp(-(a*np.log(p/(1-p))+b)))
                    assert np.allclose(expected,saved.p_calibrated,atol=1e-12)
                counts['prediction_rows']+=len(saved);counts['fit_provenance']+=1
            test=cohorts['test'];weeks=pd.to_datetime(test.opened_at).dt.to_period('W').astype(str)
            for row in reviews[reviews.dataset.eq(ds)&reviews.task.eq(task)].itertuples():
                scored=test.copy()
                if row.key=='random_expected':
                    captures=0.;reviewed=0
                    for _,group in scored.groupby(weeks):
                        n=int(np.ceil(row.budget*len(group)));reviewed+=n;captures+=n*group.y.mean()
                else:
                    if row.key=='oldest_first':scored['score']=scored.elapsed_hours
                    else:scored['score']=pd.read_csv(out/'predictions'/f'{row.key}.csv.gz',dtype={'incident_id':str}).set_index('incident_id').p
                    chosen=[]
                    for _,group in scored.groupby(weeks):
                        n=int(np.ceil(row.budget*len(group)))
                        chosen.extend(group.reset_index().sort_values(['score','incident_id'],ascending=[False,True]).head(n).incident_id)
                    reviewed=len(chosen);captures=scored.loc[chosen,'y'].sum()
                assert reviewed==row.reviewed and abs(captures-row.captured)<1e-10
                assert abs((reviewed-captures)-row.false_reviews)<1e-10
                assert abs(captures/test.y.sum()-row.recall)<1e-10
                counts['policy_rows']+=1
            source_checks[prefix]=dict(test_n=len(test),opening_weeks=weeks.nunique(),strictly_preresolution=True)
    indexed=metrics[metrics.variant.eq('raw')].set_index('key')
    for row in pairs.itertuples():
        assert abs(indexed.loc[row.key1,'auroc']-indexed.loc[row.key0,'auroc']-row.auc_delta)<1e-12
        assert abs(indexed.loc[row.key1,'ap']-indexed.loc[row.key0,'ap']-row.ap_delta)<1e-12
        assert row.auc_low<=row.auc_high and row.ap_low<=row.ap_high
        counts['paired_contrasts']+=1
    counts['source_cohorts']=source_checks;counts['all_checks_passed']=True
    write_json_atomic(out/'verification.json',counts)
    print(json.dumps(counts,indent=2))


if __name__=='__main__':main()
