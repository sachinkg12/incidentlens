"""Matched event controls must reconstruct independently and retain failures."""
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import incidentlens_informative_followup as driver
import verify_incidentlens_informative_followup as verifier
from incidentlens.evaluation.provenance import digest_file,write_json_atomic


def toy_protocol(n=160):
    p=json.loads(driver.CONFIG.read_text())
    p.update(n_calibration=n,n_test=120,seeds=[91],expected_event_contexts=3,expected_statistical_controls=3)
    return p


def build(folder,monkeypatch,n=160):
    folder.mkdir();config=folder/'toy_protocol.json';write_json_atomic(config,toy_protocol(n))
    out=folder/'run'
    monkeypatch.setattr(sys,'argv',['run','--out',str(out),'--protocol',str(config)])
    driver.main()
    return out


@pytest.fixture(scope='module')
def complete_run(tmp_path_factory):
    folder=tmp_path_factory.mktemp('matched-followup')/'study'
    with pytest.MonkeyPatch.context() as patch:
        return build(folder,patch)


def test_full_toy_run_reconstructs_truth_cohorts_maps_and_losses(complete_run):
    result=verifier.verify(complete_run)
    assert result['all_checks_passed'] and result['event_contexts']==3
    contexts=pd.read_csv(complete_run/'contexts.csv')
    assert contexts.witness_n.nunique()==contexts.witness_positive.nunique()==1
    assert contexts.test_n.nunique()==contexts.known_test_n.nunique()==1
    counts=pd.read_csv(complete_run/'arrival_strata.csv')
    assert counts.groupby(['stratum','y']).n.nunique().eq(1).all()
    controls=pd.read_csv(complete_run/'statistical_controls.csv')
    assert controls.max_conditional_probability_change.max()<1e-13
    assert controls.analytic_map_error.max()<1e-13
    metrics=pd.read_csv(complete_run/'metrics.csv')
    assert metrics.loc[metrics.population.eq('observed_known_truth'),'expected_brier'].isna().all()


def test_weighted_selection_uses_frozen_candidates_and_stable_id_ties():
    candidates=pd.DataFrame(dict(incident_id=['c','a','b'],stratum=[-1]*3,
        raw_logit=[-1.,0.,1.],gumbel=[0.]*3,selected_per_stratum=[1]*3)).set_index('incident_id')
    before=candidates.copy(deep=True)
    assert driver.select_ids(candidates,-2)==['c']
    assert driver.select_ids(candidates,0)==['a']
    assert driver.select_ids(candidates,2)==['b']
    pd.testing.assert_frame_equal(candidates,before)


def test_added_followup_has_strict_cutoff_and_terminal_guards():
    p=toy_protocol();bp=driver.base_protocol(p)
    cases=driver.base.generate(bp,driver.spec_for(p,91))
    events=driver.base.event_rows(cases,bp)
    observed=driver.base.reconstruct_with_study(events,cases,bp).reindex(cases.index)
    candidates=driver.selection_frame(cases,observed,p,91)
    assert (candidates.deadline_sec+1).lt(0).all() and candidates.terminal_sec.ge(0).all()
    assert cases.loc[candidates.index,'y_true'].eq(1).all()
    base=driver.cutoff_pools(cases,observed)
    assert set(candidates.index).isdisjoint(base['horizon_witness'])
    for beta in p['betas']:
        ids=driver.select_ids(candidates,beta)
        augmented=driver.add_followup(events,cases,ids,p)
        new=augmented[augmented.event_kind.eq('FollowupAudit')]
        assert new.time_sec.lt(0).all()
        assert np.all(new.time_sec.to_numpy()<new.incident_id.map(cases.terminal_sec).to_numpy())


def test_all_unsupported_maps_remain_explicit_and_verify(tmp_path,monkeypatch):
    out=build(tmp_path/'small',monkeypatch,n=10)
    result=verifier.verify(out)
    assert result['failed_calibration_maps']==result['attempted_calibration_maps']==15
    metrics=pd.read_csv(out/'metrics.csv')
    fitted=metrics[metrics.variant.str.startswith('cal_')]
    assert fitted.brier.isna().all() and fitted.status.eq('insufficient_calibration_support').all()


def rehash(out,path):
    hashes=json.loads((out/'result_hashes.json').read_text())
    key=str(path.relative_to(out));hashes[key]=digest_file(path)
    write_json_atomic(out/'result_hashes.json',hashes)


@pytest.mark.parametrize('attack',['missing_metric','missing_contrast','wrong_counts','changed_beta',
    'changed_added_ids','changed_probability','changed_followup_time','missing_events',
    'alter_statistical_mask','alter_candidates','change_selected_subset_expected_loss','incomplete_hash_inventory'])
def test_rehashed_scientific_tampering_rejected(complete_run,tmp_path,attack):
    out=tmp_path/'run';shutil.copytree(complete_run,out)
    if attack in ['missing_metric','missing_contrast']:
        name='metrics' if attack=='missing_metric' else 'contrasts'
        path=out/f'{name}.csv';frame=pd.read_csv(path);frame.iloc[1:].to_csv(path,index=False);rehash(out,path)
        complete=json.loads((out/'COMPLETE.json').read_text())
        complete['metric_rows' if name=='metrics' else 'contrast_rows']-=1
        write_json_atomic(out/'COMPLETE.json',complete)
    elif attack in ['wrong_counts','changed_beta']:
        path=out/'contexts.csv';frame=pd.read_csv(path)
        field='witness_positive' if attack=='wrong_counts' else 'beta'
        frame.loc[0,field]+=1;frame.to_csv(path,index=False);rehash(out,path)
    elif attack=='changed_added_ids':
        path=next((out/'arms').glob('*.maps.json'));data=json.loads(path.read_text())
        data['added_ids']=data['added_ids'][1:];write_json_atomic(path,data);rehash(out,path)
    elif attack=='changed_probability':
        path=next((out/'arms').glob('*.predictions.csv.gz'));frame=pd.read_csv(path)
        frame.loc[0,'p_true']=.999;frame.to_csv(path,index=False,compression='gzip');rehash(out,path)
    elif attack in ['changed_followup_time','missing_events']:
        path=next((out/'arms').glob('*.events.csv.gz'));frame=pd.read_csv(path)
        if attack=='changed_followup_time':frame.loc[frame.event_kind.eq('FollowupAudit'),'time_sec']=0
        else:frame=frame.iloc[1:]
        frame.to_csv(path,index=False,compression='gzip');rehash(out,path)
    elif attack=='alter_statistical_mask':
        path=next((out/'statistical_controls').glob('*.csv.gz'));frame=pd.read_csv(path)
        frame.loc[0,'observed_b0']=not frame.loc[0,'observed_b0']
        frame.to_csv(path,index=False,compression='gzip');rehash(out,path)
    elif attack=='alter_candidates':
        path=next((out/'baseline').glob('*.candidates.csv.gz'));frame=pd.read_csv(path)
        frame.loc[0,'selected_per_stratum']+=1;frame.to_csv(path,index=False,compression='gzip');rehash(out,path)
    elif attack=='change_selected_subset_expected_loss':
        path=out/'metrics.csv';frame=pd.read_csv(path)
        frame.loc[frame.population.eq('observed_known_truth'),'expected_brier']=.1
        frame.to_csv(path,index=False);rehash(out,path)
    else:
        path=out/'result_hashes.json';hashes=json.loads(path.read_text());hashes.pop(next(iter(hashes)))
        write_json_atomic(path,hashes)
    with pytest.raises((AssertionError,ValueError,KeyError)):
        verifier.verify(out)


def test_changed_protocol_start_lock_and_source_snapshot_rejected(complete_run,tmp_path):
    for name in ['protocol','started','source']:
        out=tmp_path/name;shutil.copytree(complete_run,out)
        if name=='protocol':
            m=json.loads((out/'manifest.json').read_text());m['protocol']['betas']=[-3,0,3]
            write_json_atomic(out/'manifest.json',m)
            write_json_atomic(out/'STARTED.json',dict(manifest_sha256=digest_file(out/'manifest.json')))
        elif name=='started':write_json_atomic(out/'STARTED.json',dict(manifest_sha256='forged'))
        else:
            source=out/'frozen_sources/incidentlens_informative_followup.py';source.write_text(source.read_text()+'\n#changed\n')
        with pytest.raises(AssertionError):verifier.verify(out)


def test_independent_verifier_helper_is_mandatory_and_hash_bound(complete_run,tmp_path):
    for attack in ['omitted','tampered']:
        out=tmp_path/attack;shutil.copytree(complete_run,out)
        if attack=='omitted':
            m=json.loads((out/'manifest.json').read_text())
            m['source_hashes'].pop('scripts/verify_incidentlens_controlled_stream.py')
            write_json_atomic(out/'manifest.json',m)
            write_json_atomic(out/'STARTED.json',dict(manifest_sha256=digest_file(out/'manifest.json')))
        else:
            (out/'frozen_sources/verify_incidentlens_controlled_stream.py').write_text('# altered helper\n')
        with pytest.raises(AssertionError):verifier.verify(out)
