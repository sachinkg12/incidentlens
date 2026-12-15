"""Timer labels require cutoff guards and a real coverage certificate for positives."""
from pathlib import Path
import json
import shutil
import sys

import numpy as np
import pandas as pd
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import incidentlens_calendar_maturity as driver
import verify_incidentlens_calendar_maturity as verifier
import incidentlens_controlled_stream as base
from incidentlens.evaluation.provenance import digest_file,write_json_atomic


def build(folder,monkeypatch,n=160):
    folder.mkdir();old=folder/'old';old.mkdir();(old/'streams').mkdir()
    bp=json.loads(base.CONFIG.read_text())
    bp.update(n_calibration=n,n_test=120,seeds=[91],positive_delay_days=[14],
              followup_mean_hours=[48],nonterminal_drop=[.75],expected_contexts=4)
    base.run(old,bp)
    write_json_atomic(old/'manifest.json',{'protocol':bp})
    write_json_atomic(old/'STARTED.json',{'manifest_sha256':digest_file(old/'manifest.json')})
    basepath=folder/'base.json';write_json_atomic(basepath,bp)
    p=json.loads(driver.CONFIG.read_text())
    p.update(base_run=str(old),base_protocol=str(basepath),expected_base_contexts=4,expected_truncation_contexts=1)
    path=folder/'protocol.json';write_json_atomic(path,p);out=folder/'new'
    monkeypatch.setattr(sys,'argv',['run','--out',str(out),'--protocol',str(path)])
    driver.main();return out


@pytest.fixture(scope='module')
def complete(tmp_path_factory):
    with pytest.MonkeyPatch.context() as patch:
        return build(tmp_path_factory.mktemp('timers')/'study',patch)


def test_all_four_regimes_and_truncation_reconstruct(complete):
    result=verifier.verify(complete)
    assert result['all_checks_passed'] and result['contexts']==5
    assert result['calibration_map_attempts']==30
    assert result['complete_terminal_timer_oracle_equalities']==6
    assert result['truncated_unknown_positive_exclusions']>0
    metrics=pd.read_csv(complete/'metrics.csv')
    assert metrics.loc[metrics.population.eq('observed_known_truth'),'expected_brier'].isna().all()


def test_early_negative_needs_no_later_coverage_and_cutoff_ties_stay_out():
    cases=pd.DataFrame(dict(incident_id=['negative','quiet','tie','late','ineligible'],
        split=['calibration']*5,decision_sec=[-20]*5,deadline_sec=[-10,-10,0,-10,-10])).set_index('incident_id')
    events=pd.DataFrame([('negative',-21,'First'),('negative',-15,'Terminal'),
        ('quiet',-21,'First'),('tie',-21,'First'),('late',-21,'First'),('late',2,'Terminal'),
        ('ineligible',-21,'First'),('ineligible',-20,'Terminal')],columns=['incident_id','time_sec','event_kind'])
    coverage=pd.Series([-14,-15,10,10,10],index=cases.index)
    y,m=driver.timer_labels(cases,events,coverage)
    assert y.to_dict()==dict(negative=0,quiet=1,tie=-1,late=1,ineligible=-1)
    assert set(cases.index[m['calendar_certified']])=={'negative','late'}
    assert set(cases.index[m['calendar_naive']])=={'negative','quiet','late'}
    _,without=driver.timer_labels(cases,events[events.time_sec.lt(0)],coverage)
    for rule in m:pd.testing.assert_series_equal(m[rule],without[rule])


def test_truncation_keeps_test_stream_registry_and_exact_half(complete):
    p=json.loads((complete/'manifest.json').read_text())['protocol']
    old=Path(p['base_run']);key='stationary_delays_d14_w48_m75_s91'
    cases=pd.read_csv(old/'streams'/f'{key}.cases.csv.gz').set_index('incident_id')
    events=pd.read_csv(old/'streams'/f'{key}.events.csv.gz')
    p['_base']=json.loads(Path(p['base_protocol']).read_text())
    result,coverage,truncated=driver.truncate(cases,events,p,91)
    assert int(truncated.sum())==80
    assert set(result.incident_id)==set(cases.index)
    assert coverage.loc[truncated].lt(cases.loc[truncated,'deadline_sec']).all()
    pd.testing.assert_frame_equal(result[result.incident_id.str.startswith('t')].reset_index(drop=True),
        events[events.incident_id.str.startswith('t')].reset_index(drop=True))


def test_known_terminal_omission_is_endpoint_mismatch_not_timer_equality(complete):
    c=pd.read_csv(complete/'cohorts.csv')
    omitted=c[c.regime.eq('terminal_omission')&c.rule.eq('calendar_certified')]
    assert len(omitted)==1 and omitted.label_errors.iloc[0]>0
    unchanged=c[c.regime.ne('terminal_omission')&c.rule.eq('calendar_certified')]
    assert unchanged.label_errors.eq(0).all()


def test_unsupported_maps_stay_explicit(tmp_path,monkeypatch):
    out=build(tmp_path/'tiny',monkeypatch,n=10)
    result=verifier.verify(out)
    assert result['failed_maps']==result['calibration_map_attempts']==30
    metrics=pd.read_csv(out/'metrics.csv')
    assert metrics.loc[metrics.variant.str.startswith('cal_'),'brier'].isna().all()


@pytest.mark.parametrize('attack',['label','coverage','admission','probability','missing_metric',
    'count','subset_expectation','stress_event','incomplete_hashes','source_snapshot','start_lock',
    'metric_metadata_swap','contrast_metadata_swap','cohort_metadata_swap'])
def test_rehashed_tampering_is_rejected(complete,tmp_path,attack):
    out=tmp_path/'changed';shutil.copytree(complete,out)
    paths=sorted((out/'streams').glob('*silent_truncation.labels.csv.gz'))
    label_path=paths[0];changed=None
    if attack in ['label','coverage','admission']:
        frame=pd.read_csv(label_path)
        idx=frame.index[frame.admitted_calendar_naive].tolist()[0]
        col={'label':'calendar_y','coverage':'coverage_end_sec','admission':'admitted_calendar_certified'}[attack]
        frame.loc[idx,col]=(1-int(frame.loc[idx,col]) if attack=='label' else
                            int(frame.loc[idx,col])+1 if attack=='coverage' else not frame.loc[idx,col])
        frame.to_csv(label_path,index=False,compression='gzip');changed=label_path
    elif attack=='probability':
        changed=next((out/'streams').glob('*base.predictions.csv.gz'));d=pd.read_csv(changed)
        d.loc[0,'p_raw']+=.001;d.to_csv(changed,index=False,compression='gzip')
    elif attack in ['missing_metric','subset_expectation']:
        changed=out/'metrics.csv';d=pd.read_csv(changed)
        if attack=='missing_metric':d=d.iloc[1:]
        else:d.loc[d.population.eq('observed_known_truth'),'expected_brier']=.2
        d.to_csv(changed,index=False)
    elif attack=='count':
        changed=out/'contexts.csv';d=pd.read_csv(changed);d.loc[0,'n_test']+=1;d.to_csv(changed,index=False)
    elif attack.endswith('_metadata_swap'):
        name={'metric_metadata_swap':'metrics','contrast_metadata_swap':'contrasts','cohort_metadata_swap':'cohorts'}[attack]
        changed=out/(name+'.csv');d=pd.read_csv(changed)
        groups=list(d.groupby('context_key',sort=False).groups.values())
        first,second=groups[0],groups[1]
        a,b=d.loc[first[0],'regime'],d.loc[second[0],'regime']
        if a==b:
            second=next(g for g in groups if d.loc[g[0],'regime']!=a);b=d.loc[second[0],'regime']
        d.loc[first,'regime']=b;d.loc[second,'regime']=a;d.to_csv(changed,index=False)
    elif attack=='stress_event':
        changed=next((out/'streams').glob('*silent_truncation.events.csv.gz'));d=pd.read_csv(changed)
        d.loc[0,'time_sec']+=1;d.to_csv(changed,index=False,compression='gzip')
    elif attack=='source_snapshot':
        (out/'frozen_sources/verify_incidentlens_controlled_stream.py').write_text('changed helper')
    elif attack=='start_lock':
        write_json_atomic(out/'STARTED.json',{'manifest_sha256':'0'*64})
    hashes=json.loads((out/'result_hashes.json').read_text())
    if changed:hashes[str(changed.relative_to(out))]=digest_file(changed)
    if attack=='incomplete_hashes':hashes.pop(next(iter(hashes)))
    write_json_atomic(out/'result_hashes.json',hashes)
    with pytest.raises((AssertionError,ValueError,KeyError)):
        verifier.verify(out)
