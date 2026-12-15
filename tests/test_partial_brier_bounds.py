"""Bounds must equal exhaustive binary completions, not a label imputation."""
import itertools
import json

import numpy as np
import pandas as pd
import pytest
from incidentlens import audit as a


@pytest.mark.parametrize('seed', [11, 29, 43, 71])
def test_exact_endpoints_attained_by_all_binary_completions(seed):
    rng = np.random.default_rng(seed)
    first, reference = rng.random(7), rng.random(7)
    y = np.array([0., 1., 1., np.nan, np.nan, np.nan, np.nan])
    bounds, contributions = a.paired_brier_bounds(y, first, reference)
    losses = []
    for completion in itertools.product([0, 1], repeat=4):
        labels = np.r_[y[:3], completion]
        losses.append(np.mean((first-labels)**2 - (reference-labels)**2))
    assert bounds['lower'] == pytest.approx(min(losses), abs=1e-14)
    assert bounds['upper'] == pytest.approx(max(losses), abs=1e-14)
    assert bounds['width'] == pytest.approx(max(losses)-min(losses), abs=1e-14)
    assert bounds['generic_lower'] <= bounds['lower'] <= bounds['upper'] <= bounds['generic_upper']
    assert len(contributions) == 7 and bounds['n_unknown'] == 4


def test_close_forecasts_and_identical_maps_have_tight_unknown_bounds():
    result, _ = a.paired_brier_bounds([np.nan], [.61], [.60])
    assert result['lower'] == pytest.approx(-.0079)
    assert result['upper'] == pytest.approx(.0121)
    assert result['width'] == pytest.approx(.02)
    result, _ = a.paired_brier_bounds([np.nan, np.nan], [.1, .99], [.1, .99])
    assert result['lower'] == result['upper'] == result['width'] == 0
    assert result['direction'] == 'equal'


def test_known_only_empty_and_probability_endpoints():
    result, _ = a.paired_brier_bounds([0, 1], [.2, .8], [.4, .6])
    assert result['lower'] == result['upper'] == pytest.approx(-.12)
    assert result['n_unknown'] == 0 and result['direction'] == 'first_lower_error'
    result, contribution = a.paired_brier_bounds([], [], [])
    assert result['status'] == 'no_eligible_matured_opportunities' and contribution.empty
    result, _ = a.paired_brier_bounds([np.nan], [1], [0])
    assert (result['lower'], result['upper']) == (-1, 1)


@pytest.mark.parametrize('args', [([2],[.1],[.2]),([np.inf],[.1],[.2]),
    ([0],[np.nan],[.2]),([0],[.1],[1.1]),([0,1],[.1],[.2]),([[0]],[[.1]],[[.2]])])
def test_invalid_or_unaligned_vectors_rejected(args):
    with pytest.raises(ValueError):
        a.paired_brier_bounds(*args)


def make_unknown_test_inputs(folder):
    paths = a.example(folder)
    events, scores = pd.read_csv(paths[0]), pd.read_csv(paths[1])
    unknown = ['test-low-000', 'test-low-001', 'test-high-000', 'test-high-001']
    # Remove all test follow-up after decision; retain first receipt only.
    keep = ~events.case_id.isin(unknown) | events.event_id.str.endswith('-0')
    events = events.loc[keep].reset_index(drop=True)
    # Additional opportunities must stay outside bound denominator: early terminal,
    # no receipt by decision, and an otherwise eligible horizon after evaluation.
    for case, first_at, decision, terminal in [
        ('ineligible','2026-01-11T10:00:00Z','2026-01-11T12:00:00Z',1),
        ('no-receipt','2026-01-11T13:00:00Z','2026-01-11T12:00:00Z',0),
        ('immature','2026-01-12T10:00:00Z','2026-01-12T12:00:00Z',0)]:
        events.loc[len(events)] = dict(case_id=case,event_id=case,event_time=first_at,
                                      available_at=first_at,is_terminal=terminal)
        scores.loc[len(scores)] = dict(case_id=case,decision_at=decision,score_available_at=decision,
                                      score=.5,model_id='frozen-example')
    # Make only the last extra case immature without changing any other scores.
    p = json.loads(paths[2].read_text())
    p['test_end']='2026-01-12T13:00:00Z'; p['evaluation_at']='2026-01-12T14:00:00Z'
    # The old example export extends beyond the new evaluation cutoff; truncate it.
    events=events[pd.to_datetime(events.available_at,utc=True).lt(pd.Timestamp(p['evaluation_at']))]
    events.to_csv(paths[0],index=False);scores.to_csv(paths[1],index=False)
    paths[2].write_text(json.dumps(p))
    return paths, unknown


def test_report_retains_unknown_scores_and_excludes_ineligible_or_immature(tmp_path):
    paths, unknown = make_unknown_test_inputs(tmp_path/'inputs')
    out=tmp_path/'run'; report=a.write_audit(*paths,out)
    bounds=report['partial_brier_bounds']
    assert len(bounds)==4 and all(r['status']=='ok' for r in bounds)
    assert all(r['n_unknown']==len(unknown) and r['n_total']==240 for r in bounds)
    assert report['test']['known_evaluated']==236
    saved=pd.read_csv(out/'bound_predictions.csv')
    assert set(saved.loc[saved.y.isna(),'case_id'])==set(unknown)
    assert not set(['ineligible','no-receipt','immature']) & set(saved.case_id)
    contributions=pd.read_csv(out/'bound_contributions.csv')
    for row in bounds:
        sub=contributions[contributions.comparison.eq(row['comparison'])]
        assert len(sub)==240
        assert sub.lower_contribution.sum()/240==pytest.approx(row['lower'])
        assert sub.upper_contribution.sum()/240==pytest.approx(row['upper'])
    assert a.verify(out)['all_checks_passed']


def test_no_known_test_labels_can_still_have_supported_bounds(tmp_path):
    paths=a.example(tmp_path/'inputs');events=pd.read_csv(paths[0])
    events=events[~events.case_id.str.startswith('test-') | events.event_id.str.endswith('-0')]
    events.to_csv(paths[0],index=False)
    out=tmp_path/'run';report=a.write_audit(*paths,out)
    assert report['test']['known_evaluated']==0
    assert all(r['status']=='ok' and r['n_unknown']==240 for r in report['partial_brier_bounds'])
    assert a.verify(out)['all_checks_passed']


def test_unsupported_maps_are_not_replaced_by_raw_bounds(tmp_path):
    paths=a.example(tmp_path/'inputs');scores=pd.read_csv(paths[1])
    scores=scores[scores.case_id.str.startswith('test-') | scores.case_id.eq('cal-low-000')]
    scores.to_csv(paths[1],index=False)
    report=a.write_audit(*paths,tmp_path/'run')
    sigmoid=[r for r in report['partial_brier_bounds'] if r['first'].startswith('sigmoid')]
    assert all(r['status']=='unsupported_maps' and r['lower'] is None for r in sigmoid)
    # A pool constant remains valid for one class; it is a separate recipe.
    constant_raw=next(r for r in report['partial_brier_bounds']
                      if r['first']=='constant_horizon_witness' and r['reference']=='raw')
    assert constant_raw['status']=='ok'


@pytest.mark.parametrize('file',['partial_brier_bounds.csv','bound_predictions.csv','bound_contributions.csv'])
def test_rehashed_tampering_of_bound_outputs_is_rejected(tmp_path,file):
    paths,_=make_unknown_test_inputs(tmp_path/'inputs');out=tmp_path/'run';a.write_audit(*paths,out)
    data=pd.read_csv(out/file);data.iloc[1:].to_csv(out/file,index=False)
    manifest=json.loads((out/'manifest.json').read_text());manifest['files'][file]=a.digest(out/file)
    (out/'manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError,match='reconstruction'):
        a.verify(out)
