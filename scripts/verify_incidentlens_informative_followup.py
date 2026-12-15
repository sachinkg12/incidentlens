"""Independent matched-cohort, seed, selection, map and loss reconstruction."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import numpy as np
import pandas as pd
from scipy.special import expit
import verify_incidentlens_controlled_stream as prior
from incidentlens.evaluation.provenance import digest_file,write_json_atomic

RULES=['trace_complete','terminal_observed','horizon_witness','oracle_mature']


def close(a,b):
    np.testing.assert_allclose(a,b,rtol=1e-10,atol=1e-12,equal_nan=True)


def row_matches(row, expected):
    for key,value in expected.items():
        if value is None:
            assert pd.isna(row[key]),key
        elif isinstance(value,(str,bool)):
            assert row[key]==value,(key,row[key],value)
        else:
            close(float(row[key]),float(value))


def observed(cases,events):
    ids=cases.index
    first=events.groupby('incident_id').time_sec.min().reindex(ids)
    terminal=events[events.event_kind.eq('Terminal')].groupby('incident_id').time_sec.min().reindex(ids)
    after=events.time_sec.ge(events.incident_id.map(cases.deadline_sec))
    witness=events[after].groupby('incident_id').time_sec.min().reindex(ids)
    negative=terminal.le(cases.deadline_sec)
    known=negative|witness.notna()
    y=pd.Series(-1,index=ids,dtype=int)
    y.loc[known]=(~negative[known]).astype(int)
    evidence=terminal.where(negative,witness)
    eligible=first.le(cases.decision_sec)&(terminal.isna()|terminal.gt(cases.decision_sec))
    common=cases.split.eq('calibration')&eligible&known&cases.deadline_sec.lt(0)&evidence.lt(0)
    last=events.groupby('incident_id').time_sec.max().reindex(ids)
    pools=dict(trace_complete=ids[common&terminal.notna()&last.lt(0)],
               terminal_observed=ids[common&terminal.lt(0)],horizon_witness=ids[common],
               oracle_mature=ids[cases.split.eq('calibration')&cases.deadline_sec.lt(0)])
    return y,pools


def expected_candidates(cases,base_pools,p,seed):
    mask=(cases.split.eq('calibration')&cases.y_true.eq(1)&
          (cases.deadline_sec+p['followup_seconds_after_deadline']).lt(0)&cases.terminal_sec.ge(0)&
          ~cases.index.isin(base_pools['horizon_witness']))
    result=cases.loc[mask,['arrival_sec','deadline_sec','terminal_sec','x','p_raw']].copy()
    result['stratum']=np.floor_divide(result.arrival_sec,86400*p['stratum_days'])
    result['raw_logit']=.8*result.x-.3
    uniform=np.random.default_rng(seed+p['selection_seed_offset']).random(len(cases))
    positions=cases.index.get_indexer(result.index)
    result['gumbel']=-np.log(-np.log(np.clip(uniform[positions],1e-15,1-1e-15)))
    count=result.groupby('stratum').size()
    result['selected_per_stratum']=result.stratum.map((p['selection_fraction']*count).apply(np.floor).astype(int))
    return result


def expected_selection(candidates,beta):
    chosen=[]
    for _,group in candidates.groupby('stratum',sort=True):
        priority=beta*group.raw_logit.to_numpy()+group.gumbel.to_numpy()
        order=np.lexsort((group.index.to_numpy(str),-priority))
        chosen.extend(group.index[order[:int(group.selected_per_stratum.iloc[0])]].tolist())
    return sorted(chosen)


def losses(y,p,truth,population):
    return dict(n=len(y),brier=float(np.mean((p-y)**2)) if len(y) else None,
                expected_brier=float(np.mean(truth*(1-p)**2+(1-truth)*p**2))
                    if len(y) and population=='all_truth' else None)


def verify(out):
    out=Path(out).resolve()
    m=json.loads((out/'manifest.json').read_text());p=m['protocol']
    protocol_path=ROOT/m['protocol_path']
    assert json.loads(protocol_path.read_text())==p,'Protocol settings differ from locked source'
    assert digest_file(protocol_path)==m['protocol_sha256']
    expected_sources={str(protocol_path.relative_to(ROOT)) if protocol_path.is_relative_to(ROOT) else str(protocol_path),
        p['base_protocol'],'scripts/incidentlens_informative_followup.py','scripts/verify_incidentlens_informative_followup.py',
        'tests/test_incidentlens_informative_followup.py','scripts/incidentlens_controlled_stream.py','scripts/incidentlens_horizon_v3.py'}
    expected_sources.add('scripts/verify_incidentlens_controlled_stream.py')
    assert set(m['source_hashes'])==expected_sources,'Source inventory incomplete'
    for name,sha in m['source_hashes'].items():
        assert digest_file(ROOT/name)==sha,name
        assert digest_file(out/'frozen_sources'/Path(name).name)==sha,name
    assert m['runtime']==prior.runtime_signature(),'Runtime/source signature changed'
    assert json.loads((out/'STARTED.json').read_text())['manifest_sha256']==digest_file(out/'manifest.json')
    hashes=json.loads((out/'result_hashes.json').read_text())
    for name,sha in hashes.items():
        assert digest_file(out/name)==sha,name
    bp=json.loads((ROOT/p['base_protocol']).read_text())
    bp.update(n_calibration=p['n_calibration'],n_test=p['n_test'])
    assert p['terminal_drop']==bp['terminal_drop'][p['base_regime']]==0
    assert bp['test_logit_shift'][p['base_regime']]==0
    assert p['expected_event_contexts']==p['expected_statistical_controls']==len(p['seeds'])*len(p['betas'])
    frames={name:pd.read_csv(out/f'{name}.csv') for name in
            ['contexts','metrics','contrasts','cohorts','arrival_strata','statistical_controls']}
    pairs=[(s,b) for s in p['seeds'] for b in p['betas']]
    prior.exact(frames['contexts'],['seed','beta'],pairs)
    prior.exact(frames['statistical_controls'],['seed','beta'],pairs)
    variants=['raw','analytic_mature']+['cal_'+r for r in RULES]
    prior.exact(frames['metrics'],['seed','beta','population','variant'],
        [(*pair,pop,v) for pair in pairs for pop in p['populations'] for v in variants])
    prior.exact(frames['contrasts'],['seed','beta','population','reference'],
        [(*pair,pop,r) for pair in pairs for pop in p['populations'] for r in ['terminal_observed','oracle_mature']])
    prior.exact(frames['cohorts'],['seed','beta','rule'],[(*pair,r) for pair in pairs for r in RULES])
    actual_strata=[];failures=0;attempts=0
    expected_files={'manifest.json','STARTED.json'}|{f'{n}.csv' for n in frames}
    expected_files|={f'frozen_sources/{Path(name).name}' for name in expected_sources}
    for seed in p['seeds']:
        c=pd.read_csv(out/'baseline'/f'{seed}.cases.csv.gz',index_col='incident_id')
        e=pd.read_csv(out/'baseline'/f'{seed}.events.csv.gz')
        prior.independent_truth(c,p['base_regime'],p['positive_delay_days'],p['followup_mean_hours'],p['nonterminal_drop'],seed,bp)
        # Construct the exact baseline events independently from full-history draws.
        blocks=[]
        for kind,column,retained in [('First','arrival_sec',np.ones(len(c),bool)),
            ('Followup','followup_sec',c.followup_kept),('Terminal','terminal_sec',c.terminal_kept),
            ('Administrative','admin_sec',c.admin_kept)]:
            selected=c.loc[retained]
            blocks.append(pd.DataFrame(dict(incident_id=selected.index,time_sec=selected[column].to_numpy(),event_kind=kind)))
        original=pd.concat(blocks,ignore_index=True)
        original=original[original.time_sec.le(bp['observation_export_end_days']*86400)]
        original=original.sort_values(['incident_id','time_sec','event_kind'],kind='mergesort').reset_index(drop=True)
        original['event_idx']=original.groupby('incident_id',sort=False).cumcount()
        pd.testing.assert_frame_equal(e,original)
        base_y,base_pools=observed(c,e)
        candidate=expected_candidates(c,base_pools,p,seed)
        saved=pd.read_csv(out/'baseline'/f'{seed}.candidates.csv.gz',index_col='incident_id')
        pd.testing.assert_frame_equal(saved,candidate,check_dtype=False,rtol=1e-12,atol=1e-12)
        z=.8*c.x.to_numpy()-.3;analytic=expit(1.25*z+.375)
        close(analytic,c.p_true)
        test=c.split.eq('test');known=test&base_y.ge(0)
        test_ids=c.index[test]
        stat_frame=pd.read_csv(out/'statistical_controls'/f'{seed}.csv.gz',index_col='incident_id')
        mature=base_pools['oracle_mature']
        assert stat_frame.index.equals(mature)
        close(stat_frame[['p_raw','p_true','y_true']],c.loc[mature,['p_raw','p_true','y_true']])
        stat_meta=json.loads((out/'statistical_controls'/f'{seed}.maps.json').read_text())
        assert set(stat_meta)==set(map(str,p['betas']))
        uniform=pd.Series(np.random.default_rng(seed+p['score_mask_seed_offset']).random(len(c)),index=c.index)
        invariant_maps={};composition=None
        for beta in p['betas']:
            name=f'{seed}_b{beta}'
            selected=expected_selection(candidate,beta)
            added=pd.DataFrame(dict(incident_id=selected,time_sec=c.loc[selected,'deadline_sec'].to_numpy()+p['followup_seconds_after_deadline'],event_kind='FollowupAudit'))
            assert added.time_sec.lt(0).all() and added.time_sec.gt(c.loc[selected,'decision_sec'].to_numpy()).all()
            assert added.time_sec.lt(c.loc[selected,'terminal_sec'].to_numpy()).all()
            expected_events=(pd.concat([original.drop(columns='event_idx'),added],ignore_index=True)
                             if selected else original.drop(columns='event_idx').copy())
            expected_events=expected_events.sort_values(['incident_id','time_sec','event_kind'],kind='mergesort').reset_index(drop=True)
            expected_events['event_idx']=expected_events.groupby('incident_id',sort=False).cumcount()
            arm=pd.read_csv(out/'arms'/f'{name}.events.csv.gz')
            pd.testing.assert_frame_equal(arm,expected_events)
            y,pools=observed(c,arm)
            assert np.array_equal(y.loc[test],base_y.loc[test])
            assert set(pools['horizon_witness'])==set(base_pools['horizon_witness'])|set(selected)
            for rule in ['terminal_observed','trace_complete','oracle_mature']:
                assert pools[rule].equals(base_pools[rule])
            w=c.loc[pools['horizon_witness']].copy()
            w['stratum']=np.floor_divide(w.arrival_sec,86400*p['stratum_days'])
            counts=w.groupby(['stratum','y_true']).size()
            if composition is None:composition=counts
            else:pd.testing.assert_series_equal(counts,composition)
            actual_strata += [(seed,beta,int(t),int(label),int(n)) for (t,label),n in counts.items()]
            side=json.loads((out/'arms'/f'{name}.maps.json').read_text())
            assert set(side)=={'seed','beta','added_ids','candidate_ids','maps','all_test_ids','known_test_ids'}
            assert side['seed']==seed and side['beta']==beta and side['added_ids']==selected
            assert side['candidate_ids']==candidate.index.tolist()
            assert side['all_test_ids']==test_ids.tolist() and side['known_test_ids']==c.index[known].tolist()
            predictions=pd.read_csv(out/'arms'/f'{name}.predictions.csv.gz',index_col='incident_id')
            assert predictions.index.equals(test_ids)
            close(predictions[['y_true','p_true','p_raw']],c.loc[test_ids,['y_true','p_true','p_raw']])
            assert np.array_equal(predictions.observed_known,known.loc[test_ids])
            close(predictions.analytic_mature,analytic[test.to_numpy()])
            scores=dict(raw=c.p_raw.to_numpy(),analytic_mature=analytic)
            for rule,ids in pools.items():
                labels=c.loc[ids,'y_true'].to_numpy(int)
                assert np.array_equal(y.loc[ids],labels)
                fit,status,a,b=prior.refit(labels,c.loc[ids,'p_raw'].to_numpy(),c.p_raw.to_numpy())
                attempts+=1;failures+=int(fit is None)
                meta=side['maps'][rule]
                assert meta['ids']==ids.tolist() and meta['status']==status and meta['n']==len(ids)
                if a is not None:close([meta['slope'],meta['intercept']],[a,b])
                if rule!='horizon_witness':
                    if rule in invariant_maps:assert meta==invariant_maps[rule]
                    else:invariant_maps[rule]=meta
                positive=c.loc[ids].loc[c.loc[ids,'y_true'].eq(1),'x']
                row=frames['cohorts'].query('seed==@seed and beta==@beta and rule==@rule').iloc[0]
                row_matches(row,dict(n=len(ids),positives=int(labels.sum()),status=status,slope=a,intercept=b,
                                    mean_positive_logit=float((.8*positive-.3).mean()) if len(positive) else None))
                if fit is not None:
                    scores['cal_'+rule]=fit
                    close(predictions['cal_'+rule],fit[test.to_numpy()])
            assert set(predictions.columns)=={'y_true','p_true','p_raw','observed_known','analytic_mature'}|{k for k in scores if k.startswith('cal_')}
            for pop,mask in [('all_truth',test),('observed_known_truth',known)]:
                labels=c.loc[mask,'y_true'].to_numpy(int);truth=c.loc[mask,'p_true'].to_numpy()
                for variant in variants:
                    row=frames['metrics'].query('seed==@seed and beta==@beta and population==@pop and variant==@variant').iloc[0]
                    status='ok' if variant in scores else side['maps'][variant[4:]]['status']
                    row_matches(row,dict(status=status,**(losses(labels,scores[variant][mask.to_numpy()],truth,pop)
                        if variant in scores else dict(n=len(labels),brier=None,expected_brier=None))))
                for reference in ['terminal_observed','oracle_mature']:
                    row=frames['contrasts'].query('seed==@seed and beta==@beta and population==@pop and reference==@reference').iloc[0]
                    first,ref='cal_horizon_witness','cal_'+reference
                    ok=first in scores and ref in scores and len(labels)>0
                    values=dict(status='ok' if ok else 'unsupported_comparison',n=len(labels),delta_brier=None,delta_expected_brier=None)
                    if ok:
                        pa,pb=scores[first][mask.to_numpy()],scores[ref][mask.to_numpy()]
                        values['delta_brier']=float(np.mean((pa-labels)**2-(pb-labels)**2))
                        if pop=='all_truth':values['delta_expected_brier']=float(np.mean((pa-truth)**2-(pb-truth)**2))
                    row_matches(row,values)
            row=frames['contexts'].query('seed==@seed and beta==@beta').iloc[0]
            row_matches(row,dict(added_followups=len(selected),witness_n=len(pools['horizon_witness']),
                witness_positive=int(c.loc[pools['horizon_witness'],'y_true'].sum()),test_n=len(test_ids),known_test_n=int(known.sum())))
            propensity=pd.Series(expit(beta*z),index=c.index).loc[mature]
            control_ids=mature[uniform.loc[mature].to_numpy()<propensity.to_numpy()]
            close(stat_frame[f'propensity_b{beta}'],propensity)
            assert np.array_equal(stat_frame[f'observed_b{beta}'],stat_frame.index.isin(control_ids))
            fit,status,a,b=prior.refit(c.loc[control_ids,'y_true'].to_numpy(int),c.loc[control_ids,'p_raw'].to_numpy(),c.loc[test_ids,'p_raw'].to_numpy())
            attempts+=1;failures+=int(fit is None)
            sm=stat_meta[str(beta)]
            assert sm['ids']==control_ids.tolist() and sm['status']==status and sm['n']==len(control_ids)
            if a is not None:close([sm['slope'],sm['intercept']],[a,b])
            pi=c.loc[mature,'p_true'].to_numpy();r=propensity.to_numpy()
            error=float(np.max(np.abs(pi*r/(pi*r+(1-pi)*r)-pi))) if len(pi) else 0.
            assert error<1e-13
            row=frames['statistical_controls'].query('seed==@seed and beta==@beta').iloc[0]
            row_matches(row,dict(status=status,n=len(control_ids),positives=int(c.loc[control_ids,'y_true'].sum()),
                slope=a,intercept=b,max_conditional_probability_change=error,
                analytic_map_error=float(np.max(np.abs(analytic-c.p_true))),
                fitted_expected_brier=losses(c.loc[test_ids,'y_true'].to_numpy(),fit,c.loc[test_ids,'p_true'].to_numpy(),'all_truth')['expected_brier'] if fit is not None else None))
            expected_files|={f'arms/{name}.{suffix}' for suffix in ['events.csv.gz','predictions.csv.gz','maps.json']}
        expected_files|={f'baseline/{seed}.{suffix}' for suffix in ['cases.csv.gz','events.csv.gz','candidates.csv.gz']}
        expected_files|={f'statistical_controls/{seed}.{suffix}' for suffix in ['csv.gz','maps.json']}
    prior.exact(frames['arrival_strata'],['seed','beta','stratum','y','n'],actual_strata)
    assert set(hashes)==expected_files,'Hashed result inventory differs from exact expected file grid'
    actual_files={str(f.relative_to(out)) for f in out.rglob('*') if f.is_file()}
    assert actual_files-expected_files-{'result_hashes.json','COMPLETE.json','verification.json','summary.json','REPORT.txt'}==set()
    complete=json.loads((out/'COMPLETE.json').read_text())
    expected=dict(event_contexts=len(pairs),statistical_controls=len(pairs),attempted_calibration_maps=attempts,
        failed_calibration_maps=failures,classifier_fits=0,metric_rows=len(frames['metrics']),
        contrast_rows=len(frames['contrasts']),cohort_rows=len(frames['cohorts']),stratum_rows=len(frames['arrival_strata']))
    assert complete==expected,'COMPLETE counts differ from independently checked grid'
    result=dict(all_checks_passed=True,**expected,exact_composition_matching=True,
        fixed_terminal_and_oracle_pools=True,fixed_test_histories=True,independent_seed_selection_and_map_reconstruction=True,
        limitation='Synthetic mechanism control; not external validation or a new selection principle',
        manifest_sha256=digest_file(out/'manifest.json'),result_hashes_sha256=digest_file(out/'result_hashes.json'))
    write_json_atomic(out/'verification.json',result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',type=Path,required=True)
    args=parser.parse_args();print(json.dumps(verify(args.run),indent=2))


if __name__=='__main__':main()
