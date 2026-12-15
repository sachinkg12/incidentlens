"""Censoring-weighted calibration with known-clock controls and historical sensitivities.

No classifier is trained and no manuscript file is written. Terminal-only weights
and the standard fixed-horizon construction have different support requirements.
"""
from pathlib import Path
import argparse
import itertools
import json
import shutil
import sys
import warnings

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'src')]
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits
import incidentlens_controlled_stream as base
from incidentlens.evaluation.provenance import digest_file,write_json_atomic
from run_incidentlens_audit import runtime_signature

CONFIG=ROOT/'configs/incidentlens_ipcw_20261119_v2.json'
VARIANTS=['raw','terminal','followup','coverage_unweighted','terminal_ipcw',
          'terminal_ipcw_normalized','horizon_ipcw','oracle_complete']


def reverse_km(time,event):
    """Event-first reverse KM; return pre- and post-censor-jump probabilities."""
    u=np.asarray(time);e=np.asarray(event,bool)
    if u.ndim!=1 or e.shape!=u.shape or not len(u) or not np.isfinite(u).all() or (u<0).any():
        raise ValueError('Invalid censoring sample')
    t,groups,counts=np.unique(u,return_inverse=True,return_counts=True)
    events=np.bincount(groups,weights=e,minlength=len(t)).astype(int)
    censored=counts-events;risk=len(u)-np.r_[0,np.cumsum(counts)[:-1]]
    denominator=risk-events
    factor=np.ones(len(t));has=censored>0
    assert np.all(denominator[has]>=censored[has])
    factor[has]=1-censored[has]/denominator[has]
    after=np.cumprod(factor);before=np.r_[1.,after[:-1]]
    return pd.DataFrame(dict(time=t,at_risk=risk,events=events,censored=censored,
                             g_before=before,g_after=after))


def g_left(km,time):
    q=np.asarray(time);idx=np.searchsorted(km.time.to_numpy(),q,side='left')-1
    return np.where(idx<0,1.,km.g_after.to_numpy()[np.maximum(idx,0)])


def censor_weights(time,event,horizon):
    u=np.asarray(time);e=np.asarray(event,bool);km=reverse_km(u,e)
    negative=e & (u<=horizon);survivor=(u>=horizon)&~negative
    terminal_y=np.where(e,(u>horizon).astype(int),-1)
    coverage_y=np.where(negative,0,np.where(survivor,1,-1))
    terminal=np.zeros(len(u));horizon_w=np.zeros(len(u))
    gt=g_left(km,u);gh=float(g_left(km,np.asarray(horizon)))
    if (gt[e]<=0).any():raise ValueError('Observed terminal has zero left censor probability')
    terminal[e]=1/gt[e]
    status='ok' if gh>0 else 'censoring_horizon_no_support'
    if status=='ok':
        horizon_w[negative]=1/gt[negative]
        horizon_w[survivor]=1/gh
    return km,terminal_y,coverage_y,terminal,horizon_w,status,gh


def fit_weighted(y,raw,weights,test_raw,blocked=None):
    w=np.asarray(weights,float);y=np.asarray(y);raw=np.asarray(raw,float)
    if w.shape!=raw.shape or y.shape!=raw.shape or not np.isfinite(w).all() or (w<0).any():
        raise ValueError('Invalid calibration weights')
    keep=w>0;yy=y[keep];ww=w[keep];n=int(keep.sum())
    meta=dict(n=n,weight_sum=float(ww.sum()),effective_n=float(ww.sum()**2/np.sum(ww**2)) if n else 0.,
              max_weight=float(ww.max()) if n else 0.,max_weight_share=float(ww.max()/ww.sum()) if n else 0.,
              weighted_positive_mass=float(np.sum(ww*(yy==1))),weighted_negative_mass=float(np.sum(ww*(yy==0))),
              weighted_positive_fraction=float(np.sum(ww*yy)/ww.sum()) if n else None)
    if blocked:return None,dict(status=blocked,**meta)
    if n<30 or len(np.unique(yy))<2:return None,dict(status='insufficient_calibration_support',**meta)
    assert np.isin(yy,[0,1]).all()
    z=logit(np.clip(raw[keep],1e-6,1-1e-6))[:,None]
    with warnings.catch_warnings(record=True) as caught,threadpool_limits(limits=1):
        warnings.simplefilter('always',ConvergenceWarning)
        model=LogisticRegression(C=1,max_iter=2000).fit(z,yy.astype(int),sample_weight=ww)
    slope=float(model.coef_[0,0]);intercept=float(model.intercept_[0])
    status=('calibration_nonconverged' if any(issubclass(x.category,ConvergenceWarning) for x in caught)
            else 'nonpositive_calibration_slope' if slope<=0 else 'ok')
    meta.update(status=status,slope=slope,intercept=intercept,n_iter=int(model.n_iter_[0]))
    return (expit(slope*logit(np.clip(test_raw,1e-6,1-1e-6))+intercept) if status=='ok' else None),meta


def fit_variants(frame,test_raw,horizon,include_oracle):
    if len(frame):
        km,terminal_y,coverage_y,tw,hw,hstatus,gh=censor_weights(frame.time_observed,frame.terminal_observed,horizon)
    else:
        km=pd.DataFrame({c:pd.Series(dtype=float) for c in ['time','at_risk','events','censored','g_before','g_after']})
        terminal_y=coverage_y=np.array([],int);tw=hw=np.array([],float)
        hstatus='insufficient_censoring_sample';gh=0.
    tw_normalized=tw*int((tw>0).sum())/tw.sum() if tw.sum() else tw.copy()
    labels=dict(terminal=terminal_y,followup=frame.followup_y.to_numpy(int),coverage_unweighted=coverage_y,
                terminal_ipcw=terminal_y,terminal_ipcw_normalized=terminal_y,horizon_ipcw=coverage_y)
    weights=dict(terminal=(terminal_y>=0).astype(float),followup=(frame.followup_y>=0).to_numpy(float),
                 coverage_unweighted=(coverage_y>=0).astype(float),terminal_ipcw=tw,
                 terminal_ipcw_normalized=tw_normalized,horizon_ipcw=hw)
    if include_oracle:labels['oracle_complete']=frame.y_true.to_numpy(int);weights['oracle_complete']=np.ones(len(frame))
    predictions={};maps={};saved=frame.copy()
    for name in labels:
        cp,meta=fit_weighted(labels[name],frame.p_raw.to_numpy(),weights[name],test_raw,
                             hstatus if name=='horizon_ipcw' and hstatus!='ok' else None)
        maps[name]=dict(**meta,ids=frame.index[weights[name]>0].tolist())
        if cp is not None:predictions[name]=cp
        saved['label_'+name]=labels[name];saved['weight_'+name]=weights[name]
    diagnostics=dict(g_horizon=gh,n_eligible=len(frame),observed_terminals=int(frame.terminal_observed.sum()),
        censor_event_tie_times=int(((km.events>0)&(km.censored>0)).sum()),
        min_g_observed_terminal=float(g_left(km,frame.loc[frame.terminal_observed,'time_observed']).min()) if frame.terminal_observed.any() else None,
        terminal_weight_sum_over_eligible=float(tw.sum()/len(frame)) if len(frame) else None,
        km_terminal_tail_mass=float(np.prod(1-km.events/km.at_risk)) if len(frame) else None,
        terminal_tail_support='not_certified_by_finite_observed_weights')
    return saved,km,maps,predictions,diagnostics


def simulation_frame(cases,events,spec,scenario,p):
    cal=cases.loc[cases.split.eq('calibration')].copy()
    rng=np.random.default_rng(spec['seed']+p['seed_offset']);draw=rng.random((len(cal),2))
    horizon=int((cal.deadline_sec-cal.decision_sec).iloc[0]);admin=-cal.decision_sec.to_numpy()-1
    factor=np.ones(len(cal))
    if scenario=='risk_dependent_dropout':factor=np.exp(p['covariate_beta']*cal.x.to_numpy())
    if scenario=='outcome_dependent_dropout':factor=np.exp(p['outcome_beta']*(2*cal.y_true.to_numpy()-1))
    dropout=np.maximum(1,np.floor(-np.log1p(-draw[:,1])*p['dropout_exponential_mean_hours']*3600*factor)).astype(np.int64)
    duration=np.where(draw[:,0]<p['dropout_long_probability'],int(p['dropout_long_days']*86400),dropout)
    if scenario=='administrative_only':duration=np.full(len(cal),int(p['dropout_long_days']*86400))
    if scenario=='late_support_gap':
        lo,hi=np.asarray(p['late_support_range_horizons'])*horizon
        lo+=p['late_support_min_extra_seconds']
        duration=np.floor(lo+draw[:,1]*(hi-lo)).astype(np.int64)
    if scenario=='horizon_support_gap':
        lo,hi=np.asarray(p['horizon_support_range_horizons'])*horizon
        duration=np.maximum(1,np.floor(lo+draw[:,1]*(hi-lo))).astype(np.int64)
    cal['potential_censor_duration']=duration;cal['censor_duration']=np.minimum(duration,admin)
    cal=cal[cal.deadline_sec.lt(0)].copy();t=(cal.terminal_sec-cal.decision_sec).to_numpy()
    cal['terminal_duration_true']=t;cal['time_observed']=np.minimum(t,cal.censor_duration)
    cal['terminal_observed']=t<=cal.censor_duration
    prefix=events[events.incident_id.isin(cal.index)].copy()
    inclusive_end=cal.decision_sec+cal.censor_duration
    prefix=prefix[prefix.time_sec.le(prefix.incident_id.map(inclusive_end))]
    witness=prefix[prefix.time_sec.ge(prefix.incident_id.map(cal.deadline_sec))].groupby('incident_id').time_sec.min().reindex(cal.index)
    negative=cal.terminal_observed & (cal.time_observed<=horizon)
    cal['followup_y']=np.where(negative,0,np.where(witness.notna(),1,-1))
    assert np.array_equal(cal.loc[cal.followup_y.ge(0),'followup_y'],cal.loc[cal.followup_y.ge(0),'y_true'])
    return cal[['x','y_true','p_raw','decision_sec','deadline_sec','terminal_duration_true',
                'potential_censor_duration','censor_duration','time_observed','terminal_observed','followup_y']],horizon


def real_frame(scores,cutoff,horizon):
    c=scores.copy()
    for name in ['decision_at','deadline_at','label_available_at','first_terminal_at']:
        c[name]=pd.to_datetime(c[name],format='mixed')
    assert c.deadline_at.lt(pd.Timestamp(cutoff)).all()
    end=pd.Timestamp(cutoff).value
    # Explicit nanosecond conversion avoids Pandas datetime resolution defaults.
    decision=c.decision_at.to_numpy(dtype='datetime64[ns]').astype(np.int64)
    terminal=c.first_terminal_at.to_numpy(dtype='datetime64[ns]').astype(np.int64)
    censor=end-decision-1
    event=c.first_terminal_at.notna().to_numpy() & (terminal<end)
    time=np.where(event,terminal-decision,censor)
    known=c.y.notna() & c.label_available_at.lt(pd.Timestamp(cutoff))
    frame=pd.DataFrame(dict(p_raw=c.raw.to_numpy(),censor_duration=censor,time_observed=time,
                           terminal_observed=event,followup_y=np.where(known,c.y.fillna(-1).to_numpy(int),-1)),index=c.index)
    assert (frame.time_observed>0).all()
    return frame,int(horizon*3600*10**9)


def source_paths():
    return [CONFIG,*[ROOT/'scripts'/n for n in ['incidentlens_ipcw_v2.py','verify_incidentlens_ipcw_v3.py',
        'incidentlens_controlled_stream.py','incidentlens_horizon_v3.py','run_incidentlens_audit.py']],
        ROOT/'tests/test_incidentlens_ipcw_boundaries.py',ROOT/'src/incidentlens/evaluation/provenance.py']


def terminal_support_fraction(times, upper_support, upper_exclusive):
    """Inclusive integer censor limits and exclusive floor-generated limits differ."""
    t=np.asarray(times)
    outside=t>=upper_support if upper_exclusive else t>upper_support
    return float(np.mean(outside))


def run(out,p,pilot=False):
    out.mkdir();(out/'contexts').mkdir();(out/'frozen_sources').mkdir()
    paths=source_paths()
    for f in paths:shutil.copy2(f,out/'frozen_sources'/f.name)
    write_json_atomic(out/'manifest.json',dict(protocol=p,pilot=pilot,sources={str(f.relative_to(ROOT)):digest_file(f) for f in paths},runtime=runtime_signature()))
    write_json_atomic(out/'STARTED.json',dict(manifest_sha256=digest_file(out/'manifest.json')))
    files={};inputs={};metrics=[];contexts=[]
    def load(folder,rel):
        f=folder/rel;inputs[str(f.relative_to(ROOT))]=digest_file(f)
        return pd.read_csv(f,float_precision='round_trip',dtype={'incident_id':str})
    def save(context_key,frame,km,maps,pred,record):
        path=out/'contexts'/context_key;path.mkdir()
        for name,d,index in [('calibration.csv.gz',frame,True),('censor_km.csv',km,False),('predictions.csv.gz',pred,True)]:
            f=path/name;d.to_csv(f,index=index);files[str(f.relative_to(out))]=digest_file(f)
        f=path/'maps.json';write_json_atomic(f,maps);files[str(f.relative_to(out))]=digest_file(f)
        contexts.append(record)
        for variant in p['variants'] if record['scope']=='simulation' else p['variants'][:-1]:
            status='ok' if variant in pred else maps[variant]['status']
            row=dict(context_key=context_key,scope=record['scope'],dataset=record.get('dataset','simulation'),
                     scenario=record['scenario'],variant=variant,status=status,n_test=len(pred))
            if status=='ok':
                pp=pred[variant].to_numpy();row['brier']=float(np.mean((pp-pred.y)**2));row['mean_probability']=float(pp.mean())
                if 'p_true' in pred:row['expected_brier']=float(np.mean(pred.p_true*(1-pp)**2+(1-pred.p_true)*pp**2))
            metrics.append(row)
    original=ROOT/p['base_run'];bp=json.loads((ROOT/p['base_protocol']).read_text())
    original_hashes=json.loads((original/'result_hashes.json').read_text())
    assert json.loads((original/'manifest.json').read_text())['protocol']==bp
    for folder in [original,ROOT/p['real_run']]:
        verification=json.loads((folder/'verification.json').read_text())
        assert verification['all_checks_passed']
        assert verification['result_hashes_sha256']==digest_file(folder/'result_hashes.json')
        assert json.loads((folder/'STARTED.json').read_text())['manifest_sha256']==digest_file(folder/'manifest.json')
        if 'manifest_sha256' in verification:assert verification['manifest_sha256']==digest_file(folder/'manifest.json')
    for f in [original/n for n in ['result_hashes.json','manifest.json','STARTED.json','COMPLETE.json','verification.json']]+[ROOT/p['base_protocol']]:
        inputs[str(f.relative_to(ROOT))]=digest_file(f)
    specs=[x for x in base.settings(bp) if x['regime']==p['regime']]
    if pilot:specs=[specs[0]]
    for spec in specs:
        for suffix in ['cases.csv.gz','events.csv.gz','predictions.csv.gz']:
            rel=f'streams/{spec["key"]}.{suffix}';assert digest_file(original/rel)==original_hashes[rel]
        cases=load(original,f'streams/{spec["key"]}.cases.csv.gz').set_index('incident_id')
        events=load(original,f'streams/{spec["key"]}.events.csv.gz')
        test=cases[cases.split.eq('test')];saved=load(original,f'streams/{spec["key"]}.predictions.csv.gz').set_index('incident_id')
        np.testing.assert_array_equal(test.p_raw,saved.p_raw);np.testing.assert_array_equal(test.y_true,saved.y_true)
        for scenario in p['censor_scenarios']:
            frame,horizon=simulation_frame(cases,events,spec,scenario,p)
            frame,km,maps,pp,diag=fit_variants(frame,test.p_raw.to_numpy(),horizon,True)
            pred=pd.DataFrame(dict(y=test.y_true,p_true=test.p_true,raw=test.p_raw,**pp),index=test.index)
            structural=(scenario in ['late_support_gap','horizon_support_gap'])
            upper_support=(p['late_support_range_horizons'][1]*horizon if scenario=='late_support_gap' else p['horizon_support_range_horizons'][1]*horizon if scenario=='horizon_support_gap' else 30*86400-3600-1)
            record=dict(context_key=spec['key']+'__'+scenario,scope='simulation',scenario=scenario,**spec,**diag,
                censoring_independence=('independent' if scenario not in ['risk_dependent_dropout','outcome_dependent_dropout'] else 'violated_for_marginal_KM'),
                terminal_population_positivity=('violated_by_design' if structural else 'positive_by_bounded_generator_design'),
                horizon_population_positivity=('violated_by_design' if scenario=='horizon_support_gap' else 'positive_by_design'),
                true_terminal_fraction_beyond_censor_support=terminal_support_fraction(frame.terminal_duration_true,upper_support,structural),
                true_terminal_fraction_beyond_sample_max_censor=float(np.mean(frame.terminal_duration_true>frame.censor_duration.max())),
                g_at_max_true_terminal=float(g_left(km,np.asarray(frame.terminal_duration_true.max()))))
            if scenario in ['administrative_only','late_support_gap']:
                assert np.all(frame.weight_horizon_ipcw==1)
                np.testing.assert_allclose(pred.horizon_ipcw,pred.oracle_complete,rtol=0,atol=1e-13)
            save(record['context_key'],frame,km,maps,pred,record)
        if len(contexts)%60==0:print('IPCW simulation contexts:',len(contexts),flush=True)
    directory=ROOT/p['real_run'];locks=json.loads((directory/'result_hashes.json').read_text())
    for f in [directory/n for n in ['result_hashes.json','manifest.json','STARTED.json','COMPLETE.json','verification.json']]:
        inputs[str(f.relative_to(ROOT))]=digest_file(f)
    context_input=load(directory,'contexts.csv');assert digest_file(directory/'contexts.csv')==locks['contexts.csv']
    if pilot:context_input=context_input[context_input.key.eq('uci_f70_h24')]
    for row in context_input.itertuples():
        for rel in [f'scores/{row.key}.csv.gz',f'predictions/{row.key}.csv.gz']:
            assert digest_file(directory/rel)==locks[rel]
        scores=load(directory,f'scores/{row.key}.csv.gz').set_index('incident_id')
        original_test=load(directory,f'predictions/{row.key}.csv.gz').set_index('incident_id')
        frame,horizon=real_frame(scores,row.calibration_end,row.horizon)
        frame,km,maps,pp,diag=fit_variants(frame,original_test.raw.to_numpy(),horizon,False)
        pred=pd.DataFrame(dict(y=original_test.y,raw=original_test.raw,**pp),index=original_test.index)
        # Existing calibrators and the complete-record hypothetical timer must replay.
        for old,new in [('terminal','terminal'),('followup','followup'),('timer_assuming_complete_records','coverage_unweighted')]:
            if old in original_test:
                assert new in pred;np.testing.assert_allclose(pred[new],original_test[old],rtol=0,atol=1e-12)
        np.testing.assert_array_equal(frame.weight_horizon_ipcw,np.ones(len(frame)))
        if 'horizon_ipcw' in pred:np.testing.assert_allclose(pred.horizon_ipcw,pred.coverage_unweighted,rtol=0,atol=1e-13)
        record=dict(context_key=row.key,scope='historical_assumption_sensitivity',scenario='assumed_complete_recording',dataset=row.dataset,
                    horizon=row.horizon,fold=row.fold,cutoff=row.calibration_end,**diag,
                    censoring_independence='not_verified',terminal_population_positivity='not_verified',
                    horizon_population_positivity='complete_recording_assumption_only')
        save(row.key,frame,km,maps,pred,record)
        print('IPCW historical context:',row.key,flush=True)
    for name,rows in [('metrics',metrics),('contexts',contexts)]:
        f=out/(name+'.csv');pd.DataFrame(rows).to_csv(f,index=False);files[f.name]=digest_file(f)
    write_json_atomic(out/'input_hashes.json',inputs);write_json_atomic(out/'result_hashes.json',files)
    write_json_atomic(out/'COMPLETE.json',dict(contexts=len(contexts),simulation_contexts=len(specs)*len(p['censor_scenarios']),
        historical_contexts=len(context_input),classifier_fits=0,calibration_map_attempts=len(specs)*len(p['censor_scenarios'])*7+len(context_input)*6))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',required=True,type=Path);ap.add_argument('--pilot',action='store_true')
    args=ap.parse_args();assert not args.out.exists();run(args.out.resolve(),json.loads(CONFIG.read_text()),args.pilot)
