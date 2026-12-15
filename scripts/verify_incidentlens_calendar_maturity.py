"""Independent event-prefix, certificate, map and metric checks for timer admission."""
from pathlib import Path
import argparse
import itertools
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import numpy as np
import pandas as pd
from incidentlens.evaluation.provenance import digest_file,write_json_atomic
from run_incidentlens_audit import runtime_signature
from verify_incidentlens_controlled_stream import independent_truth,independent_observation,refit,close,exact

RULES=['trace_complete','terminal_observed','horizon_witness','oracle_mature','calendar_naive','calendar_certified']
TIMERS=RULES[-2:]


def keypath(path):
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def reconstruct(cases,events,coverage):
    # Independently group records rather than calling the study's observation helpers.
    terminals=events[events.event_kind.eq('Terminal')].groupby('incident_id').time_sec.min().reindex(cases.index)
    witnesses=events[events.time_sec.ge(events.incident_id.map(cases.deadline_sec))].groupby('incident_id').time_sec.min().reindex(cases.index)
    last=events.groupby('incident_id').time_sec.max().reindex(cases.index)
    first=events.groupby('incident_id').time_sec.min().reindex(cases.index)
    neg=terminals.le(cases.deadline_sec)
    known=neg|witnesses.notna()
    observed=pd.Series(-1,index=cases.index,dtype=int);observed.loc[known]=(~neg[known]).astype(int)
    available=terminals.where(neg,witnesses)
    eligible=first.le(cases.decision_sec)&~terminals.le(cases.decision_sec)
    common=cases.split.eq('calibration')&eligible&cases.deadline_sec.lt(0)&known&available.lt(0)
    masks=dict(trace_complete=common&terminals.notna()&last.lt(0),
        terminal_observed=common&terminals.lt(0),horizon_witness=common,
        oracle_mature=cases.split.eq('calibration')&cases.deadline_sec.lt(0))
    prefix=events[events.time_sec.lt(0)]
    pt=prefix[prefix.event_kind.eq('Terminal')].groupby('incident_id').time_sec.min().reindex(cases.index)
    pf=prefix.groupby('incident_id').time_sec.min().reindex(cases.index)
    matured=cases.split.eq('calibration')&cases.deadline_sec.lt(0)&pf.le(cases.decision_sec)&~pt.le(cases.decision_sec)
    negative=pt.le(cases.deadline_sec)
    timer_y=pd.Series(-1,index=cases.index,dtype=int);timer_y.loc[matured]=(~negative[matured]).astype(int)
    masks['calendar_naive']=matured
    certified_until=pd.Series(np.minimum(coverage.to_numpy(),0),index=cases.index)
    masks['calendar_certified']=matured&(negative|certified_until.ge(cases.deadline_sec))
    return observed,timer_y,masks


def verify(out):
    m=json.loads((out/'manifest.json').read_text());p=m['protocol'];bp=json.loads((ROOT/p['base_protocol']).read_text())
    config=ROOT/m['protocol_path'];assert json.loads(config.read_text())==p
    assert digest_file(config)==m['protocol_sha256']
    expected_sources={keypath(config),keypath(ROOT/p['base_protocol']),
        *{'scripts/'+x for x in ['incidentlens_calendar_maturity.py','verify_incidentlens_calendar_maturity.py',
         'incidentlens_controlled_stream.py','verify_incidentlens_controlled_stream.py','incidentlens_horizon_v3.py','run_incidentlens_audit.py']},
        'tests/test_incidentlens_calendar_maturity.py','src/incidentlens/evaluation/provenance.py'}
    assert set(m['source_hashes'])==expected_sources,'Incomplete source inventory'
    for name,sha in m['source_hashes'].items():
        assert digest_file(ROOT/name)==sha,name
        assert digest_file(out/'frozen_sources'/Path(name).name)==sha,name
    assert runtime_signature()==m['runtime']
    assert json.loads((out/'STARTED.json').read_text())=={'manifest_sha256':digest_file(out/'manifest.json')}
    specs=[]
    for regime,delay,wait,drop,seed in itertools.product(bp['regimes'],bp['positive_delay_days'],bp['followup_mean_hours'],bp['nonterminal_drop'],bp['seeds']):
        key=f'{regime}_d{delay}_w{wait}_m{int(drop*100)}_s{seed}'
        specs.append(dict(key=key,regime=regime,delay_days=delay,wait_hours=wait,drop=drop,seed=seed))
    original=ROOT/p['base_run'];expected_inputs={keypath(original/n) for n in ['manifest.json','STARTED.json','COMPLETE.json','result_hashes.json']}
    expected_inputs|={keypath(original/'streams'/f"{s['key']}.{suffix}") for s in specs for suffix in ['cases.csv.gz','events.csv.gz','predictions.csv.gz','maps.json']}
    assert set(m['base_inputs'])==expected_inputs
    for name,sha in m['base_inputs'].items():assert digest_file(ROOT/name)==sha,name
    original_hashes=json.loads((original/'result_hashes.json').read_text())
    for name,sha in original_hashes.items():
        assert digest_file(original/name)==sha,name
    read=lambda path:pd.read_csv(path,float_precision='round_trip')
    contexts,metrics,contrasts,cohorts=[read(out/(n+'.csv')) for n in ['contexts','metrics','contrasts','cohorts']]
    hashes=json.loads((out/'result_hashes.json').read_text())
    grid=[];spec_by_key={}
    for spec in specs:
        arms=['base'];st=p['stress']
        if (spec['regime'],spec['delay_days'],spec['wait_hours'],spec['drop'])==(st['regime'],st['positive_delay_days'],st['followup_mean_hours'],st['nonterminal_drop']):arms+=['silent_truncation']
        for arm in arms:
            k=spec['key']+'__'+arm;grid.append((k,));spec_by_key[k]=(spec,arm)
    assert len(specs)==p['expected_base_contexts'] and len(grid)-len(specs)==p['expected_truncation_contexts']
    exact(contexts,['context_key'],grid)
    exact(metrics,['context_key','population','variant'],[(k,pop,v) for k, in grid for pop in p['populations'] for v in p['variants']])
    exact(contrasts,['context_key','population','timer','reference'],[(k,pop,t,r) for k, in grid for pop in p['populations'] for t in TIMERS for r in ['horizon_witness','terminal_observed','oracle_mature']])
    exact(cohorts,['context_key','rule'],[(k,r) for k, in grid for r in RULES])
    for frame in [contexts,metrics,contrasts,cohorts]:
        for k,(spec,arm) in spec_by_key.items():
            rows=frame[frame.context_key.eq(k)]
            for field,value in dict(**spec,arm=arm).items():
                assert rows[field].eq(value).all(),('Factor metadata differs from context key',field,k)
    files={n+'.csv' for n in ['contexts','metrics','contrasts','cohorts']}
    files|={f'streams/{k}.{suffix}' for k, in grid for suffix in ['labels.csv.gz','predictions.csv.gz','maps.json']}
    files|={f'streams/{k}.events.csv.gz' for k,(_,arm) in spec_by_key.items() if arm=='silent_truncation'}
    assert set(hashes)==files
    for name,sha in hashes.items():assert digest_file(out/name)==sha,name
    allowed={'manifest.json','STARTED.json','COMPLETE.json','result_hashes.json','verification.json','summary.json','REPORT.txt'}
    expected=files|allowed|{'frozen_sources/'+Path(name).name for name in expected_sources}
    assert {str(f.relative_to(out)) for f in out.rglob('*') if f.is_file()}<=expected,'Unexpected file in immutable run'
    counts=dict(contexts=0,calibration_map_attempts=0,failed_maps=0,complete_terminal_timer_oracle_equalities=0,
                truncated_unknown_positive_exclusions=0)
    for k,(spec,arm) in spec_by_key.items():
        key=spec['key'];cases=read(original/'streams'/f'{key}.cases.csv.gz').set_index('incident_id')
        events=read(original/'streams'/f'{key}.events.csv.gz')
        independent_truth(cases,spec['regime'],spec['delay_days'],spec['wait_hours'],spec['drop'],spec['seed'],bp)
        independent_observation(cases,events,bp)
        coverage=pd.Series(bp['observation_export_end_days']*86400,index=cases.index)
        truncated=np.zeros(len(cases),bool)
        if arm=='silent_truncation':
            rng=np.random.default_rng(spec['seed']+st['seed_offset'])
            cal_ids=cases.index[cases.split.eq('calibration')]
            selected=set(rng.permutation(cal_ids)[:int(len(cal_ids)*st['truncation_fraction'])])
            truncated=cases.index.isin(selected)
            coverage.loc[truncated]=cases.loc[truncated,'decision_sec']+np.floor((cases.loc[truncated,'deadline_sec']-cases.loc[truncated,'decision_sec'])*st['coverage_horizon_fraction']).astype(np.int64)
            events=events[events.time_sec.le(events.incident_id.map(coverage))].reset_index(drop=True)
            events['event_idx']=events.groupby('incident_id',sort=False).cumcount()
            pd.testing.assert_frame_equal(read(out/'streams'/f'{k}.events.csv.gz'),events,check_dtype=False)
            original_test=read(original/'streams'/f'{key}.events.csv.gz');original_test=original_test[original_test.incident_id.str.startswith('t')].reset_index(drop=True)
            pd.testing.assert_frame_equal(events[events.incident_id.str.startswith('t')].reset_index(drop=True),original_test)
        observed,timer_y,masks=reconstruct(cases,events,coverage)
        saved=read(out/'streams'/f'{k}.labels.csv.gz').set_index('incident_id')
        assert saved.index.equals(cases.index)
        expected_columns={'split','decision_sec','deadline_sec','y_true','p_raw','coverage_end_sec','coverage_certified_until_sec','truncated','calendar_y','observed_y'}|{'admitted_'+r for r in RULES}
        assert set(saved.columns)==expected_columns
        for col in ['split','decision_sec','deadline_sec','y_true','p_raw']:
            if col=='p_raw':close(saved[col],cases[col])
            else:assert np.array_equal(saved[col],cases[col]),col
        assert np.array_equal(saved.coverage_end_sec,coverage)
        assert np.array_equal(saved.coverage_certified_until_sec,np.minimum(coverage.to_numpy(),0))
        assert np.array_equal(saved.truncated,truncated)
        assert np.array_equal(saved.calendar_y,timer_y)
        assert np.array_equal(saved.observed_y,observed)
        pred=read(out/'streams'/f'{k}.predictions.csv.gz').set_index('incident_id')
        test=cases.split.eq('test');assert pred.index.equals(cases.index[test])
        for col in ['y_true','p_true','p_raw']:close(pred[col],cases.loc[test,col])
        close(pred.p_oracle_probability,pred.p_true)
        maps=json.loads((out/'streams'/f'{k}.maps.json').read_text());assert set(maps)==set(RULES)
        pp={'raw':pred.p_raw.to_numpy(),'oracle_probability':pred.p_true.to_numpy()}
        for rule,mask in masks.items():
            assert np.array_equal(saved['admitted_'+rule],mask)
            ids=cases.index[mask]
            labels=cases.loc[ids,'y_true'].to_numpy(int) if rule=='oracle_mature' else timer_y.loc[ids].to_numpy(int) if rule in TIMERS else observed.loc[ids].to_numpy(int)
            prediction,status,slope,intercept=refit(labels,cases.loc[ids,'p_raw'].to_numpy(),pred.p_raw.to_numpy())
            fit=maps[rule];assert fit['ids']==ids.tolist() and fit['status']==status and fit['n']==len(ids)
            if slope is not None:close(fit['slope'],slope);close(fit['intercept'],intercept)
            if prediction is not None:close(pred['cal_'+rule],prediction);pp['cal_'+rule]=prediction
            else:counts['failed_maps']+=1
            counts['calibration_map_attempts']+=1
            row=cohorts[cohorts.context_key.eq(k)&cohorts.rule.eq(rule)].iloc[0]
            assert (row.n,row.positives,row.true_positives,row.label_errors,row.status)==(len(ids),int(labels.sum()),int(cases.loc[ids,'y_true'].sum()),int(np.sum(labels!=cases.loc[ids,'y_true'].to_numpy())),status)
        assert set(pred.columns)=={'y_true','p_true','p_raw','p_oracle_probability'}|{x for x in pp if x.startswith('cal_')}
        if arm=='base':
            # All original reference identities, maps and probabilities must remain unchanged.
            om=json.loads((original/'streams'/f'{key}.maps.json').read_text());op=read(original/'streams'/f'{key}.predictions.csv.gz').set_index('incident_id')
            for rule in RULES[:4]:
                assert maps[rule]['ids']==om[rule]['ids'] and maps[rule]['status']==om[rule]['status']
                if maps[rule]['status']=='ok':close(pred['cal_'+rule],op['p_cal_'+rule])
            if spec['regime']!='terminal_omission':
                for timer in TIMERS:
                    assert maps[timer]['ids']==maps['oracle_mature']['ids']
                    assert np.array_equal(timer_y.loc[masks[timer]],cases.loc[masks[timer],'y_true'])
                    if maps[timer]['status']=='ok':close(pp['cal_'+timer],pp['cal_oracle_mature'])
                    counts['complete_terminal_timer_oracle_equalities']+=1
        elif spec['regime']!='terminal_omission':
            ids=cases.index[masks['calendar_certified']]
            assert np.array_equal(timer_y.loc[ids],cases.loc[ids,'y_true'])
            excluded=masks['calendar_naive']&~masks['calendar_certified']
            assert saved.loc[excluded,'coverage_end_sec'].lt(saved.loc[excluded,'deadline_sec']).all()
            assert timer_y.loc[excluded].eq(1).all()
            counts['truncated_unknown_positive_exclusions']+=int(excluded.sum())
        for pop in p['populations']:
            mask=np.ones(len(pred),bool) if pop=='all_truth' else observed.loc[pred.index].ge(0).to_numpy()
            y,truth=pred.y_true.to_numpy()[mask],pred.p_true.to_numpy()[mask]
            oy=observed.loc[pred.index].to_numpy()[mask]
            for row in metrics[metrics.context_key.eq(k)&metrics.population.eq(pop)].itertuples():
                status='ok' if row.variant in pp else maps[row.variant[4:]]['status'];assert row.status==status
                if status!='ok':assert all(pd.isna(getattr(row,n)) for n in ['n','brier','expected_brier','apparent_observed_brier']);continue
                assert row.n==len(y);prob=pp[row.variant][mask]
                close(row.brier,np.mean((prob-y)**2) if len(y) else np.nan)
                close(row.expected_brier,np.mean(truth*(1-prob)**2+(1-truth)*prob**2) if pop=='all_truth' and len(y) else np.nan)
                close(row.apparent_observed_brier,np.mean((prob-oy)**2) if pop!='all_truth' and len(y) else np.nan)
            for row in contrasts[contrasts.context_key.eq(k)&contrasts.population.eq(pop)].itertuples():
                a,b='cal_'+row.timer,'cal_'+row.reference;supported=a in pp and b in pp and len(y)>0
                assert row.status==('ok' if supported else 'unsupported_comparison')
                if supported:
                    assert row.n==len(y);pa,pb=pp[a][mask],pp[b][mask]
                    close(row.delta_brier,np.mean((pa-y)**2-(pb-y)**2))
                    close(row.delta_expected_brier,np.mean((pa-truth)**2-(pb-truth)**2) if pop=='all_truth' else np.nan)
                else:assert pd.isna(row.n) and pd.isna(row.delta_brier) and pd.isna(row.delta_expected_brier)
        ctx=contexts[contexts.context_key.eq(k)].iloc[0]
        assert (ctx.n_cases,ctx.n_test,ctx.n_events,ctx.known_test,ctx.truncated_calibration,ctx.terminal_completeness_violated)==(len(cases),int(test.sum()),len(events),int(observed.loc[pred.index].ge(0).sum()),int(truncated.sum()),spec['regime']=='terminal_omission')
        for field,value in dict(**spec,arm=arm).items():assert ctx[field]==value,(field,k)
        counts['contexts']+=1
        if counts['contexts']%100==0:print('Verified timer contexts:',counts['contexts'],flush=True)
    complete=json.loads((out/'COMPLETE.json').read_text())
    assert complete==dict(contexts=len(grid),metric_rows=len(metrics),contrast_rows=len(contrasts),cohort_rows=len(cohorts),classifier_fits=0,calibration_map_attempts=6*len(grid))
    counts.update(all_checks_passed=True,classifier_fits=0,metric_rows=len(metrics),contrast_rows=len(contrasts),cohort_rows=len(cohorts),
        source_and_input_locks_verified=True,exact_grid_coverage=True,manifest_sha256=digest_file(out/'manifest.json'),
        result_hashes_sha256=digest_file(out/'result_hashes.json'),
        scope='Known-truth clock/coverage comparator; omission mismatch concerns latent endpoints, not proof of historical timestamp errors')
    write_json_atomic(out/'verification.json',counts);return counts


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True,type=Path)
    print(json.dumps(verify(parser.parse_args().run.resolve()),indent=2))
