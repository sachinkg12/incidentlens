"""Paired calendar-week calibration refits; failures remain explicit."""
from pathlib import Path
import argparse
import itertools
import json
import sys
import warnings
import shutil

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'src')]
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits
import incidentlens_calibration_controls as c
from incidentlens.evaluation.provenance import digest_file,json_digest,write_json_atomic
from run_incidentlens_audit import runtime_signature

CONFIG=ROOT/'configs/incidentlens_review_extension_20261118.json'
RULES=['terminal_observed','horizon_witness']


def weeks(times):return pd.to_datetime(times).dt.to_period('W').astype(str).to_numpy()


def week_summary(times):
    counts=pd.Series(weeks(times)).value_counts().to_numpy()
    return dict(occupied_weeks=len(counts),effective_weeks=float(counts.sum()**2/(counts**2).sum()) if len(counts) else None,
        largest_fraction=float(counts.max()/counts.sum()) if len(counts) else None)


def expanded_fit(y,p,multiplicity):
    y=np.asarray(y,int);raw=np.asarray(multiplicity)
    if len(raw)!=len(y) or not np.isfinite(raw).all() or np.any(raw<0) or np.any(raw!=np.floor(raw)):
        raise ValueError('Invalid bootstrap multiplicity')
    w=raw.astype(int)
    ids=np.repeat(np.arange(len(y)),w)
    n=len(ids);out=dict(n=n,positives=int(y[ids].sum()),slope=None,intercept=None)
    if n<30 or len(np.unique(y[ids]))<2:return dict(out,status='insufficient_calibration_support')
    z=c.input_z(np.asarray(p,float)[ids])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always',ConvergenceWarning)
        model=LogisticRegression(C=1,max_iter=2000).fit(z[:,None],y[ids])
    slope=float(model.coef_[0,0]);intercept=float(model.intercept_[0])
    status='calibration_nonconverged' if any(issubclass(x.category,ConvergenceWarning) for x in caught) else 'nonpositive_calibration_slope' if slope<=0 else 'ok'
    return dict(out,status=status,slope=slope,intercept=intercept)


def validate_pairing(cal):
    for rule,pool in cal.groupby('rule'):
        assert rule in c.RULES and pool.incident_id.is_unique
    assert set(cal[cal.rule.eq('terminal_observed')].incident_id).issubset(set(cal[cal.rule.eq('horizon_witness')].incident_id))
    for _,group in cal.groupby('incident_id'):
        assert group.y.nunique(dropna=False)==1 and np.isfinite(group.p).all()
        np.testing.assert_allclose(group.p,group.p.iloc[0],rtol=0,atol=2e-14)


def validate_original(pred,cal,cases,meta,base,key):
    validate_pairing(cal)
    assert digest_file(base/'predictions'/f'{key}.csv.gz')==meta['prediction_sha256']
    assert digest_file(base/'predictions'/f'{key}_calibration.csv.gz')==meta['calibration_sha256']
    assert json_digest({k:v for k,v in meta.items() if k!='fingerprint'})==meta['fingerprint']
    cutoff=pd.Timestamp(meta['calibration_end'])
    for rule in c.RULES:
        pool=cal[cal.rule.eq(rule)]
        assert pool.incident_id.tolist()==meta['calibration'][rule]['ids']
        records=cases.loc[pool.incident_id]
        assert records.eligible.all() and records.deadline_at.lt(cutoff).all() and records.label_available_at.lt(cutoff).all()
        assert records.first_observed_at.ge(pd.Timestamp(meta['train_cut'])).all()
        np.testing.assert_array_equal(pool.y,records.y.to_numpy(int))


def bootstrap_context(pred,cal,cases,protocol,context_index):
    # Union observed-label calibration arrivals. Terminal is nested in follow-up.
    union=cal.drop_duplicates('incident_id').incident_id.tolist()
    validate_pairing(cal)
    labels=weeks(cases.loc[union,'first_observed_at']);unique=np.unique(labels)
    test_labels=weeks(cases.loc[pred.index,'first_observed_at']);test_unique=np.unique(test_labels)
    rng=np.random.default_rng(protocol['bootstrap_seed']+context_index)
    count=protocol['bootstrap_replicates'];rows=[]
    cal_weights=np.zeros((count,len(unique)),dtype=np.int32);test_weights=np.zeros((count,len(test_unique)),dtype=np.int32)
    y=pred.y.to_numpy(int);z=c.input_z(pred.p.to_numpy(float))
    concentration=dict(test=week_summary(cases.loc[pred.index,'first_observed_at']),
        calibration_union=week_summary(cases.loc[union,'first_observed_at']))
    for rule in RULES:
        pool=cal[cal.rule.eq(rule)]
        concentration[rule]=week_summary(cases.loc[pool.incident_id,'first_observed_at'])
    for replicate in range(count):
        if len(unique):cal_weights[replicate]=np.bincount(rng.integers(0,len(unique),len(unique)),minlength=len(unique))
        if len(test_unique):test_weights[replicate]=np.bincount(rng.integers(0,len(test_unique),len(test_unique)),minlength=len(test_unique))
        lookup=dict(zip(unique,cal_weights[replicate]));fits=[];prob=[]
        row=dict(replicate=replicate,delta_fixed_test=None,delta_joint=None,status='unsupported_pair')
        for rule in RULES:
            pool=cal[cal.rule.eq(rule)]
            w=np.array([lookup[x] for x in weeks(cases.loc[pool.incident_id,'first_observed_at'])],int)
            fit=expanded_fit(pool.y,pool.p,w);fits.append(fit)
            row.update({rule+'_'+k:v for k,v in fit.items()})
            prob.append(expit(fit['slope']*z+fit['intercept']) if fit['status']=='ok' else None)
        if all(f['status']=='ok' for f in fits):
            d=(prob[1]-y)**2-(prob[0]-y)**2
            tw=dict(zip(test_unique,test_weights[replicate]));w=np.array([tw[x] for x in test_labels])
            row.update(status='ok',delta_fixed_test=float(d.mean()),delta_joint=float(np.average(d,weights=w)))
        rows.append(row)
    return pd.DataFrame(rows),concentration,dict(calibration_weeks=unique.tolist(),test_weeks=test_unique.tolist(),calibration=cal_weights,test=test_weights)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',required=True,type=Path);parser.add_argument('--pilot',action='store_true')
    args=parser.parse_args();out=args.out.resolve();assert not out.exists()
    protocol=json.loads(CONFIG.read_text());grid=[('uci',24,'f70')] if args.pilot else list(itertools.product(protocol['datasets'],protocol['horizons'],protocol['folds']))
    out.mkdir(parents=True)
    sources=[Path(__file__),CONFIG,ROOT/'scripts/verify_incidentlens_review_extension.py',ROOT/'scripts/verify_incidentlens_prior_shift.py',ROOT/'scripts/incidentlens_horizon_v3.py',ROOT/'tests/test_incidentlens_review_extension.py',ROOT/'scripts/incidentlens_calibration_controls.py']
    (out/'frozen_sources').mkdir()
    for f in sources:shutil.copy2(f,out/'frozen_sources'/f.name)
    write_json_atomic(out/'manifest.json',dict(protocol=protocol,grid=grid,pilot=args.pilot,runtime=runtime_signature(),source_hashes={str(f.relative_to(ROOT)):digest_file(f) for f in sources}))
    write_json_atomic(out/'STARTED.json',dict(manifest_sha256=digest_file(out/'manifest.json')))
    (out/'replicates').mkdir();(out/'draws').mkdir();summaries=[];input_hashes={}
    with threadpool_limits(limits=1):
        for j,(ds,horizon,fold) in enumerate(grid):
            pred,cal,meta,_,cases=c.load_setting(ds,'gb',fold,horizon)
            base,_,original_key,_=c.source_paths(ds,'gb',fold,horizon)
            validate_original(pred,cal,cases,meta,base,original_key)
            # Context seed determined by full declared grid, even for pilot.
            full=list(itertools.product(protocol['datasets'],protocol['horizons'],protocol['folds']))
            frame,concentration,draws=bootstrap_context(pred,cal,cases,protocol,full.index((ds,horizon,fold)))
            key=f'{ds}_{fold}_h{horizon}';frame.to_csv(out/'replicates'/f'{key}.csv.gz',index=False,compression='gzip')
            np.savez_compressed(out/'draws'/f'{key}.npz',calibration=draws.pop('calibration'),test=draws.pop('test'))
            write_json_atomic(out/'draws'/f'{key}.json',draws)
            success=frame.status.eq('ok');row=dict(dataset=ds,horizon=horizon,fold=fold,key=key,attempted=len(frame),successful_pairs=int(success.sum()),failed_pairs=int((~success).sum()),quantile_scope='descriptive, conditional on both calibration fits succeeding; classifier fixed')
            for label,item in concentration.items():row.update({label+'_'+k:v for k,v in item.items()})
            for col in ['delta_fixed_test','delta_joint']:
                for q,name in [(.025,'low'),(.5,'median'),(.975,'high')]:row[col+'_'+name]=float(frame.loc[success,col].quantile(q)) if success.any() else None
            summaries.append(row)
            base,_,original_key,_=c.source_paths(ds,'gb',fold,horizon)
            for f in [base/f'{ds}_h{horizon}_cases.csv.gz',*(base/'predictions'/f'{original_key}{s}' for s in ['.csv.gz','_calibration.csv.gz','.meta.json'])]:input_hashes[str(f.relative_to(ROOT))]=digest_file(f)
            print('Bootstrap',key,'success=',success.sum(),'/',len(frame),flush=True)
    pd.DataFrame(summaries).to_csv(out/'summary.csv',index=False)
    write_json_atomic(out/'input_hashes.json',input_hashes)
    write_json_atomic(out/'result_hashes.json',{str(f.relative_to(out)):digest_file(f) for f in sorted(out.rglob('*')) if f.is_file()})
    write_json_atomic(out/'COMPLETE.json',dict(contexts=len(grid),replicates=len(grid)*protocol['bootstrap_replicates'],classifier_fits=0,pilot=args.pilot))
    print('COMPLETE',out,flush=True)


if __name__=='__main__':main()
