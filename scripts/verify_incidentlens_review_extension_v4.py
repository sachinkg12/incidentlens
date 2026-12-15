"""Audit recovered references and bootstrap fits with named-column summary checks.

This auditor preserves the v2 frozen scientific source bindings. Its only
verification change is comparing summary columns by name after sorted JSON
serialization; earlier numeric and prediction checks are retained. Test-week weights are
looked up once per week rather than rebuilding a dictionary for every test case."""
from pathlib import Path
import argparse
import itertools
import json
import sys
import joblib

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'src')]
import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits
import incidentlens_calibration_controls as c
import incidentlens_horizon_v3 as h
from verify_incidentlens_prior_shift import scalar_optimum,adjusted
from incidentlens.evaluation.provenance import digest_file,frame_digest,json_digest,write_json_atomic
from incidentlens.data.loader import load_event_log
from run_incidentlens_audit import runtime_signature


def close(a,b,atol=2e-12):np.testing.assert_allclose(np.asarray(a,float),np.asarray(b,float),rtol=2e-10,atol=atol,equal_nan=True)


def locked(out):
    m=json.loads((out/'manifest.json').read_text());p=m['protocol']
    assert json.loads((ROOT/'configs/incidentlens_review_extension_20261118.json').read_text())==p
    assert m['runtime']==runtime_signature()
    for rel,sha in m['source_hashes'].items():
        assert digest_file(ROOT/rel)==sha,rel
        assert digest_file(out/'frozen_sources'/Path(rel).name)==sha,rel
    assert json.loads((out/'STARTED.json').read_text())['manifest_sha256']==digest_file(out/'manifest.json')
    for rel,sha in json.loads((out/'input_hashes.json').read_text()).items():assert digest_file(ROOT/rel)==sha,rel
    for rel,sha in json.loads((out/'result_hashes.json').read_text()).items():assert digest_file(out/rel)==sha,rel
    expected=[['uci',24,'f70']] if m['pilot'] else [list(x) for x in itertools.product(p['datasets'],p['horizons'],p['folds'])]
    assert m['grid']==expected
    assert json.loads((out/'COMPLETE.json').read_text())['contexts']==len(expected)
    return m


def read(path):return pd.read_csv(path,dtype={'incident_id':str},float_precision='round_trip')


def check_context_summary(out,records):
    expected=pd.json_normalize(records)
    actual=read(out/'contexts.csv')
    assert set(actual.columns)==set(expected.columns)
    columns=sorted(expected.columns)
    pd.testing.assert_frame_equal(actual[columns],expected[columns],check_dtype=False,check_exact=False,rtol=2e-12,atol=2e-12)


def check_metric_grid(metrics,grid):
    variants=['raw','terminal','followup','em_all_arrivals','timer_assuming_complete_records','em_followup_reference']
    fields=['dataset','horizon','fold','key','variant']
    expected={(ds,h,fold,f'{ds}_{fold}_h{h}',v) for ds,h,fold in grid for v in variants}
    rows=list(metrics[fields].itertuples(index=False,name=None))
    assert len(rows)==len(set(rows)) and set(rows)==expected


def verify_scores(out,with_provider):
    m=locked(out);p=m['protocol'];metrics=read(out/'metrics.csv');raw_cache={};checked=0;max_prior_gap=0.;records=[]
    check_metric_grid(metrics,m['grid'])
    for ds,horizon,fold in m['grid']:
        key=f'{ds}_{fold}_h{horizon}';pred,cal,meta,_,cases=c.load_setting(ds,'gb',fold,horizon)
        detail=json.loads((out/'contexts'/f'{key}.json').read_text());records.append(detail)
        assert (detail['dataset'],detail['horizon'],detail['fold'],detail['key'])==(ds,horizon,fold,key)
        base,_,original_key,_=c.source_paths(ds,'gb',fold,horizon)
        assert digest_file(base/'predictions'/f'{original_key}.csv.gz')==meta['prediction_sha256']
        assert digest_file(base/'predictions'/f'{original_key}_calibration.csv.gz')==meta['calibration_sha256']
        assert json_digest({k:v for k,v in meta.items() if k!='fingerprint'})==meta['fingerprint']
        for col in ['decision_at','first_terminal_at']:cases[col]=pd.to_datetime(cases[col],format='mixed')
        cutoff=pd.Timestamp(meta['calibration_end']);start=pd.Timestamp(meta['train_cut'])
        mask=cases.eligible & cases.first_observed_at.ge(start)&cases.first_observed_at.lt(cutoff)&cases.deadline_at.lt(cutoff)
        ids=cases.loc[mask].sort_values('decision_at',kind='mergesort').index
        scores=read(out/'scores'/f'{key}.csv.gz').set_index('incident_id')
        assert ids.tolist()==scores.index.tolist()
        assert detail['reference_n']==len(ids)
        known=cases.loc[ids,'y'].notna()
        assert detail['reference_export_unknown']==int((~known).sum())
        assert detail['reference_without_cutoff_evidence']==int((~(known & cases.loc[ids,'label_available_at'].lt(cutoff))).sum())
        labels=(~cases.loc[ids,'first_terminal_at'].le(cases.loc[ids,'deadline_at'])).astype(int)
        np.testing.assert_array_equal(scores.assumed_complete_label,labels)
        np.testing.assert_array_equal(labels[known],cases.loc[ids[known],'y'].to_numpy(int))
        for rule in h.RULES:
            saved=cal[cal.rule.eq(rule)];close(scores.loc[saved.incident_id,'raw'],saved.p)
        output=read(out/'predictions'/f'{key}.csv.gz').set_index('incident_id')
        assert output.index.tolist()==pred.index.tolist();np.testing.assert_array_equal(output.y,pred.y)
        close(output.raw,pred.p)
        values={'raw':pred.p.to_numpy(float)};statuses={'raw':'ok'}
        for rule,variant in [('terminal_observed','terminal'),('horizon_witness','followup')]:
            statuses[variant]=meta['calibration'][rule]['status']
            if statuses[variant]=='ok':
                cm=meta['calibration'][rule]
                values[variant]=expit(cm['slope']*c.input_z(pred.p)+cm['intercept'])
                close(values[variant],pred['p_cal_'+rule])
        sm=meta['calibration']['terminal_observed'];source=cal[cal.rule.eq('terminal_observed')]
        if sm['status']=='ok':
            sp=float(source.y.mean());q=expit(sm['slope']*c.input_z(scores.raw)+sm['intercept'])
            e=m['em_settings'];clipped=np.clip(q,e['epsilon'],1-e['epsilon']);pos=clipped/sp;neg=(1-clipped)/(1-sp)
            if np.max(np.abs(pos-neg))<=e['flat_tolerance']:expected='unidentifiable_reference';estimate=None;it=0
            else:
                estimate=sp;expected='em_nonconverged';it=0
                for it in range(1,e['max_iterations']+1):
                    updated=float(np.clip(np.mean(estimate*pos/(estimate*pos+(1-estimate)*neg)),e['epsilon'],1-e['epsilon']))
                    if abs(updated-estimate)<=e['tolerance']:
                        expected='ok_boundary' if updated<=e['epsilon']+e['tolerance'] or updated>=1-e['epsilon']-e['tolerance'] else 'ok';estimate=updated;break
                    estimate=updated
            assert detail['em']['status']==expected and detail['em']['iterations']==it
            if expected in ['ok','ok_boundary']:
                close(detail['em']['estimated_prior'],estimate)
                root=scalar_optimum(q,sp,e['epsilon']);max_prior_gap=max(max_prior_gap,abs(root-estimate));assert abs(root-estimate)<2e-6
                values['em_all_arrivals']=adjusted(values['terminal'],sp,estimate,e['epsilon'])
            statuses['em_all_arrivals']=expected
        else:statuses['em_all_arrivals']='source_map_'+sm['status']
        timer,fit=h.sigmoid(labels.to_numpy(),scores.raw.to_numpy(),pred.p.to_numpy())
        assert detail['timer_fit']['status']==fit['status'];statuses['timer_assuming_complete_records']=fit['status']
        if timer is not None:
            values['timer_assuming_complete_records']=timer
            close([detail['timer_fit']['slope'],detail['timer_fit']['intercept']],[fit['slope'],fit['intercept']])
        old=read(ROOT/'outputs/incidentlens_prior_shift_20261118_v1/predictions'/f'{key}.csv.gz').set_index('incident_id')
        old_context=read(ROOT/'outputs/incidentlens_prior_shift_20261118_v1/contexts.csv').set_index('key').loc[key]
        statuses['em_followup_reference']=old_context.em_status
        if 'terminal_corrected_em' in old:values['em_followup_reference']=old.terminal_corrected_em.to_numpy()
        assert set(output.columns)=={'y'}|set(values)
        rows=metrics[metrics.key.eq(key)].set_index('variant');assert set(rows.index)==set(statuses) and len(rows)==6
        for variant,status in statuses.items():
            assert rows.loc[variant,'status']==status
            if variant in values:
                close(output[variant],values[variant]);close(rows.loc[variant,'brier'],np.mean((values[variant]-pred.y.to_numpy())**2))
            else:assert pd.isna(rows.loc[variant,'brier'])
        if with_provider:
            if ds not in raw_cache:
                bm=json.loads((base/'manifest.json').read_text());cfg=bm['configs'][ds];raw=load_event_log(cfg)
                fc=h.observed_cases(raw,bm['protocol']['terminal_states'][ds],bm['protocol']['horizons_hours'][0],h.decision_hours(bm['protocol']))
                raw_cache[ds]=h.snapshot(raw,fc,cfg,ds)
            frame=raw_cache[ds];bundle=joblib.load(out/'models'/f'{key}.joblib');model,encoder=bundle['model'],bundle['encoder']
            assert model.get_params()==meta['model_params']
            assert frame_digest(frame.loc[meta['train_ids']])==meta['train_frame_sha256']
            assert frame_digest(frame.loc[pred.index])==meta['test_frame_sha256']
            xx,names=encoder.transform(frame.loc[ids]);assert names==meta['encoded_names']
            xt,_=encoder.transform(frame.loc[pred.index])
            with threadpool_limits(limits=1):
                if len(scores):close(model.predict_proba(np.nan_to_num(xx))[:,1],scores.raw)
                close(model.predict_proba(np.nan_to_num(xt))[:,1],pred.p)
        checked+=1;print('Verified reference',key,flush=True)
    check_context_summary(out,records)
    assert json.loads((out/'COMPLETE.json').read_text())==dict(contexts=checked,reconstruction_fits=checked,new_independent_classifier_fits=0,pilot=m['pilot'])
    r=dict(all_checks_passed=True,contexts=checked,with_provider_prediction_replay=with_provider,
        maximum_em_vs_scalar_optimum_prior_difference=max_prior_gap,source_and_result_locks_verified=True,
        manifest_sha256=digest_file(out/'manifest.json'),result_hashes_sha256=digest_file(out/'result_hashes.json'))
    r.update(auditor_sha256=digest_file(Path(__file__)),auditor_file=str(Path(__file__).relative_to(ROOT)),frozen_scientific_sources_unchanged=True)
    write_json_atomic(out/'verification.json',r);return r


def wlabels(times):return pd.to_datetime(times).dt.to_period('W').astype(str).to_numpy()


def verify_bootstrap(out):
    m=locked(out);p=m['protocol'];summary=read(out/'summary.csv').set_index('key');checks=0;failures=0
    full=list(itertools.product(p['datasets'],p['horizons'],p['folds']))
    assert summary.index.is_unique and set(summary.index)=={f'{ds}_{fold}_h{h}' for ds,h,fold in m['grid']}
    with threadpool_limits(limits=1):
        for ds,horizon,fold in m['grid']:
            key=f'{ds}_{fold}_h{horizon}';pred,cal,meta,_,cases=c.load_setting(ds,'gb',fold,horizon)
            base,_,original_key,_=c.source_paths(ds,'gb',fold,horizon)
            assert digest_file(base/'predictions'/f'{original_key}.csv.gz')==meta['prediction_sha256']
            assert digest_file(base/'predictions'/f'{original_key}_calibration.csv.gz')==meta['calibration_sha256']
            assert json_digest({k:v for k,v in meta.items() if k!='fingerprint'})==meta['fingerprint']
            assert set(cal[cal.rule.eq('terminal_observed')].incident_id).issubset(set(cal[cal.rule.eq('horizon_witness')].incident_id))
            for rule in h.RULES:
                pool=cal[cal.rule.eq(rule)]
                assert pool.incident_id.is_unique and pool.incident_id.tolist()==meta['calibration'][rule]['ids']
                np.testing.assert_array_equal(pool.y,cases.loc[pool.incident_id,'y'].to_numpy(int))
            frame=read(out/'replicates'/f'{key}.csv.gz').set_index('replicate')
            n=p['bootstrap_replicates'];assert frame.index.tolist()==list(range(n))
            header=json.loads((out/'draws'/f'{key}.json').read_text());draw=np.load(out/'draws'/f'{key}.npz')
            ids=cal.drop_duplicates('incident_id').incident_id.tolist();cw=np.unique(wlabels(cases.loc[ids,'first_observed_at']));tw=np.unique(wlabels(cases.loc[pred.index,'first_observed_at']))
            assert header==dict(calibration_weeks=cw.tolist(),test_weeks=tw.tolist())
            test_week_codes=np.searchsorted(tw,wlabels(cases.loc[pred.index,'first_observed_at']))
            rng=np.random.default_rng(p['bootstrap_seed']+full.index((ds,horizon,fold)))
            computed=[]
            for b in range(n):
                cd=np.bincount(rng.integers(0,len(cw),len(cw)),minlength=len(cw)) if len(cw) else np.array([],int)
                td=np.bincount(rng.integers(0,len(tw),len(tw)),minlength=len(tw)) if len(tw) else np.array([],int)
                np.testing.assert_array_equal(draw['calibration'][b],cd);np.testing.assert_array_equal(draw['test'][b],td)
                row=frame.loc[b];probs=[];lookup=dict(zip(cw,cd))
                for rule in ['terminal_observed','horizon_witness']:
                    pool=cal[cal.rule.eq(rule)];weights=[lookup[x] for x in wlabels(cases.loc[pool.incident_id,'first_observed_at'])]
                    take=np.repeat(np.arange(len(pool)),weights);ys=pool.y.to_numpy(int)[take];ps=pool.p.to_numpy()[take]
                    pp,fit=h.sigmoid(ys,ps,pred.p.to_numpy());assert row[rule+'_status']==fit['status']
                    assert row[rule+'_n']==len(take) and row[rule+'_positives']==int(ys.sum())
                    if fit.get('slope') is not None:close([row[rule+'_slope'],row[rule+'_intercept']],[fit['slope'],fit['intercept']])
                    probs.append(pp)
                if all(x is not None for x in probs):
                    assert row.status=='ok';d=(probs[1]-pred.y.to_numpy())**2-(probs[0]-pred.y.to_numpy())**2
                    weights=td[test_week_codes]
                    close(row.delta_fixed_test,d.mean());close(row.delta_joint,np.average(d,weights=weights));computed.append([row.delta_fixed_test,row.delta_joint])
                else:
                    assert row.status=='unsupported_pair' and pd.isna(row.delta_fixed_test) and pd.isna(row.delta_joint);failures+=1
                checks+=1
            sr=summary.loc[key];assert (sr.dataset,sr.horizon,sr.fold)==(ds,horizon,fold)
            assert sr.attempted==n and sr.successful_pairs==len(computed) and sr.failed_pairs==n-len(computed)
            for k,label in enumerate(['delta_fixed_test','delta_joint']):
                for q,name in [(.025,'low'),(.5,'median'),(.975,'high')]:
                    if computed:close(sr[label+'_'+name],np.quantile(np.array(computed)[:,k],q))
                    else:assert pd.isna(sr[label+'_'+name])
            groups={'test':pred.index,'calibration_union':ids,**{r:cal[cal.rule.eq(r)].incident_id for r in ['terminal_observed','horizon_witness']}}
            for name,group in groups.items():
                _,counts=np.unique(wlabels(cases.loc[group,'first_observed_at']),return_counts=True)
                assert sr[name+'_occupied_weeks']==len(counts)
                if len(counts):close(sr[name+'_effective_weeks'],counts.sum()**2/(counts**2).sum())
            print('Verified bootstrap',key,flush=True)
    assert json.loads((out/'COMPLETE.json').read_text())==dict(contexts=len(m['grid']),replicates=checks,classifier_fits=0,pilot=m['pilot'])
    r=dict(all_checks_passed=True,contexts=len(m['grid']),replicates=checks,failed_pairs=failures,
        every_refit_and_paired_draw_reconstructed=True,manifest_sha256=digest_file(out/'manifest.json'),result_hashes_sha256=digest_file(out/'result_hashes.json'))
    r.update(auditor_sha256=digest_file(Path(__file__)),auditor_file=str(Path(__file__).relative_to(ROOT)),frozen_scientific_sources_unchanged=True)
    write_json_atomic(out/'verification.json',r);return r


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',required=True,type=Path);parser.add_argument('--bootstrap',action='store_true');parser.add_argument('--with-provider-data',action='store_true')
    a=parser.parse_args();print(json.dumps(verify_bootstrap(a.run.resolve()) if a.bootstrap else verify_scores(a.run.resolve(),a.with_provider_data),indent=2))
