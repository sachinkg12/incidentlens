"""Known-truth controls, observation-contract attacks and independent verification."""
from copy import deepcopy
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
import incidentlens_controlled_stream as driver
import verify_incidentlens_controlled_stream as verifier
from incidentlens.evaluation.provenance import digest_file, write_json_atomic


def protocol():
    p = json.loads(driver.CONFIG.read_text())
    p.update(n_calibration=120, n_test=120, regimes=['stationary_delays'],
             positive_delay_days=[14], followup_mean_hours=[48], nonterminal_drop=[.75],
             seeds=[2026111700], expected_contexts=1)
    return p


def generated(regime='stationary_delays', drop=.75):
    p = protocol()
    c = driver.generate(
        p, dict(regime=regime, delay_days=14, wait_hours=48, drop=drop, seed=2026111700))
    e = driver.event_rows(c,p)
    o = driver.reconstruct_with_study(e,c,p)
    return p,c,e,o.reindex(c.index)


def test_negative_and_positive_terminals_obey_strict_horizon_semantics():
    _,c,_,_ = generated()
    assert c.terminal_sec.gt(c.decision_sec).all()
    assert c.loc[c.y_true.eq(0),'terminal_sec'].lt(c.loc[c.y_true.eq(0),'deadline_sec']).all()
    assert c.loc[c.y_true.eq(1),'terminal_sec'].gt(c.loc[c.y_true.eq(1),'deadline_sec']).all()


def test_complete_record_labels_correct_with_right_censoring_left_unknown():
    _,c,_,o = generated()
    known = o.y.notna()
    assert np.array_equal(o.loc[known,'y'].to_numpy(int),c.loc[known,'y_true'])
    assert ((c.split=='test')&~known).any(), 'Censored test positives should remain unknown'


def test_export_never_drops_first_records_and_excludes_later_records():
    p,c,e,_ = generated()
    assert e.time_sec.le(p['observation_export_end_days']*86400).all()
    assert set(e[e.event_kind=='First'].incident_id) == set(c.index)
    assert c.terminal_sec.gt(p['observation_export_end_days']*86400).any()


def test_omitted_terminal_can_disagree_with_complete_history_target():
    _,c,_,o = generated('terminal_omission',0)
    known = o.y.notna()
    assert (o.loc[known,'y'].to_numpy(int)!=c.loc[known,'y_true'].to_numpy()).any()
    # This is an explicit incomplete-record stress, not a false claim that
    # the reconstructed recorded endpoint equals the complete-history endpoint.


def test_mature_negative_control_has_identical_admission_pools():
    p,c,e,o = generated('fully_matured')
    common = c.split.eq('calibration') & c.deadline_sec.lt(0)
    for rule in driver.h.RULES:
        actual = c.split.eq('calibration') & driver.h.available_mask(o,driver.ORIGIN,rule)
        assert np.array_equal(common,actual)


def test_crn_preserves_scores_when_future_truth_and_recording_change():
    _,a,_,_ = generated('stationary_delays',0)
    _,b,_,_ = generated('prevalence_drop',.75)
    assert np.array_equal(a.x,b.x) and np.array_equal(a.p_raw,b.p_raw)
    assert not np.array_equal(a.y_true,b.y_true)


def test_expected_brier_decomposition_and_selected_subset_nulls():
    y=np.array([0,1]);p=np.array([.4,.6]);truth=np.array([.2,.8])
    m=driver.prediction_metrics(y,p,truth)
    assert np.isclose(m['expected_brier_true'],.20)
    assert np.isclose(m['probability_mse'],.04)
    m=driver.prediction_metrics(y,p,truth,y,all_truth=False)
    assert m['expected_brier_true'] is None and m['probability_mse'] is None


def test_exact_grid_rejects_context_relabeling_and_missing_rows():
    f=pd.DataFrame({'key':['a'],'regime':['stationary_delays']})
    verifier.exact(f,['key','regime'],[('a','stationary_delays')])
    with pytest.raises(AssertionError): verifier.exact(f,['key','regime'],[('a','fully_matured')])
    with pytest.raises(AssertionError): verifier.exact(f.iloc[:0],['key','regime'],[('a','stationary_delays')])


@pytest.mark.parametrize('regime',['fully_matured','stationary_delays'])
@pytest.mark.parametrize('n_calibration',[10,120])
def test_full_toy_run_independently_verifies_and_lock_tampering_rejected(tmp_path,monkeypatch,n_calibration,regime):
    p=protocol();p['regimes']=[regime];p['n_calibration']=n_calibration; config=tmp_path/'config.json';write_json_atomic(config,p)
    monkeypatch.setattr(verifier,'CONFIG',config)
    out=tmp_path/'run';out.mkdir();(out/'streams').mkdir()
    sources=[ROOT/'scripts/incidentlens_controlled_stream.py',ROOT/'scripts/verify_incidentlens_controlled_stream.py',
             ROOT/'tests/test_incidentlens_controlled_stream.py',ROOT/'scripts/incidentlens_horizon_v3.py',
             ROOT/'src/incidentlens/evaluation/provenance.py',config]
    source_hashes={str(f.relative_to(ROOT)) if f.is_relative_to(ROOT) else str(f):digest_file(f) for f in sources}
    manifest=dict(protocol=p,sources=source_hashes,runtime=driver.h.runtime_signature())
    write_json_atomic(out/'manifest.json',manifest)
    write_json_atomic(out/'STARTED.json',dict(manifest_sha256=digest_file(out/'manifest.json')))
    driver.run(out,p)
    verifier.verify(out)
    m=deepcopy(manifest);m['_actual_manifest_sha256']=digest_file(out/'manifest.json')
    started=json.loads((out/'STARTED.json').read_text())
    verifier.check_protocol(m,started)
    forged=deepcopy(m);forged['protocol']['positive_delay_days']=[999]
    with pytest.raises(AssertionError): verifier.check_protocol(forged,started)
    with pytest.raises(AssertionError): verifier.check_protocol(m,dict(manifest_sha256='bad'))
    forged=deepcopy(m);forged['sources']={}
    with pytest.raises(AssertionError): verifier.check_protocol(forged,started)
    forged=deepcopy(m);forged['runtime']['source_hashes']={}
    with pytest.raises(AssertionError): verifier.check_protocol(forged,started)
    # Rehash a tampered prediction file: numerical verification must still fail.
    path=next((out/'streams').glob('*.predictions.csv.gz'))
    pred=pd.read_csv(path);pred['p_oracle_probability']=.99
    pred.to_csv(path,index=False,compression='gzip')
    hashes=json.loads((out/'result_hashes.json').read_text())
    hashes[str(path.relative_to(out))]=digest_file(path)
    write_json_atomic(out/'result_hashes.json',hashes)
    with pytest.raises(AssertionError): verifier.verify(out)


def test_independent_truth_rejects_forged_probability():
    p,c,_,_ = generated()
    verifier.independent_truth(c,'stationary_delays',14,48,.75,2026111700,p)
    c.loc[c.index[0],'p_true']=.99
    with pytest.raises(AssertionError): verifier.independent_truth(c,'stationary_delays',14,48,.75,2026111700,p)


def test_reordered_events_are_rejected_even_with_consistent_event_indices():
    p,c,e,o = generated()
    c['observed_y']=o.y.fillna(-1).to_numpy(int)
    for source,target in [('first_terminal_at','observed_terminal_sec'),('witness_at','observed_witness_sec'),('label_available_at','observed_available_sec')]:
        c[target]=(o[source]-driver.ORIGIN).dt.total_seconds().fillna(verifier.MISSING).to_numpy(np.int64)
    verifier.independent_observation(c,e,p)
    changed=e.iloc[::-1].reset_index(drop=True)
    changed['event_idx']=changed.groupby('incident_id',sort=False).cumcount()
    with pytest.raises(AssertionError): verifier.independent_observation(c,changed,p)
