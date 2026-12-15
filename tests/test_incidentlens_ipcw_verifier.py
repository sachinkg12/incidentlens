"""Hand-calculated checks on the independent IPCW auditor, not driver mirrors."""
from pathlib import Path
import sys
import json
import shutil
import io
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import verify_incidentlens_ipcw_v2 as audit


def test_event_first_censor_tie_has_distinct_left_limit():
    km = audit.reverse_km([1, 1, 2, 3], [True, False, True, False])
    np.testing.assert_allclose(km.g_before, [1, 2/3, 2/3])
    np.testing.assert_allclose(km.g_after, [2/3, 2/3, 0])
    np.testing.assert_allclose(audit.g_left(km, [1, 2, 3, 4]), [1, 2/3, 2/3, 0])


def test_horizon_ties_require_terminal_first_and_inclusive_coverage():
    frame = pd.DataFrame(dict(time_observed=[1, 1, 2, 3], terminal_observed=[True, False, True, False],
                              followup_y=[0, -1, 0, 1]))
    _, labels, weights, status, diag = audit.reconstruct_weights(frame, 2, False)
    assert status == 'ok'
    np.testing.assert_array_equal(labels['horizon_ipcw'], [0, -1, 0, 1])
    np.testing.assert_allclose(weights['horizon_ipcw'], [1, 0, 1.5, 1.5])
    assert diag['censor_event_tie_times'] == 1


def test_horizon_support_is_not_implied_by_finite_terminal_weight():
    frame = pd.DataFrame(dict(time_observed=[1, 2, 3], terminal_observed=[True, False, False], followup_y=[0, -1, -1]))
    _, _, weights, status, diag = audit.reconstruct_weights(frame, 4, False)
    assert status == 'censoring_horizon_no_support' and diag['g_horizon'] == 0
    assert np.isfinite(weights['terminal_ipcw']).all()
    assert np.all(weights['horizon_ipcw'] == 0)


def test_empty_reference_has_explicit_status_and_no_fabricated_map():
    frame = pd.DataFrame(dict(time_observed=pd.Series(dtype=float), terminal_observed=pd.Series(dtype=bool),
                              followup_y=pd.Series(dtype=int)))
    km, labels, weights, status, diag = audit.reconstruct_weights(frame, 24, False)
    assert km.empty and status == 'insufficient_censoring_sample' and diag['g_horizon'] == 0
    p, m = audit.refit(labels['horizon_ipcw'], [], weights['horizon_ipcw'], [.1, .8], status)
    assert p is None and m['status'] == status and m['n'] == 0


def test_actual_empty_historical_reference_survives_csv_roundtrip():
    folder = audit.ROOT/'outputs/incidentlens_review_extension_20261118_v2'
    if not folder.exists():
        pytest.skip('Historical fixture unavailable')
    source = audit.read(folder/'contexts.csv')
    for row in source[source.saved_calibration_rows == 0].itertuples():
        scores = audit.read(folder/f'scores/{row.key}.csv.gz', True)
        frame, h = audit.historical_frame(scores, row.calibration_end, row.horizon)
        km, labels, weights, status, _ = audit.reconstruct_weights(frame, h, False)
        for variant in labels:
            frame['label_'+variant] = labels[variant]
            frame['weight_'+variant] = weights[variant]
        actual = pd.read_csv(io.StringIO(frame.to_csv())).set_index('incident_id')
        audit.frame_equal(actual, frame, row.key)
        assert status == 'insufficient_censoring_sample' and km.empty


def test_zero_weight_labels_do_not_create_class_support():
    p, meta = audit.refit([0]*30+[1], np.linspace(.1, .9, 31), [1]*30+[0], [.2, .8])
    assert p is None and meta['status'] == 'insufficient_calibration_support'
    assert meta['weighted_positive_mass'] == 0 and meta['weighted_negative_mass'] == 30


def test_nonpositive_slope_is_retained_without_predictions():
    raw = np.linspace(.01, .99, 60)
    prediction, meta = audit.refit((raw < .5).astype(int), raw, np.ones(60), [.2, .8])
    assert prediction is None and meta['status'] == 'nonpositive_calibration_slope'
    assert meta['slope'] < 0


PILOT = audit.ROOT/'outputs/incidentlens_ipcw_pilot_20261119_v1'


@pytest.mark.skipif(not PILOT.exists(), reason='Frozen IPCW pilot not present')
@pytest.mark.parametrize('attack', ['weights', 'labels', 'map_slope', 'failed_map', 'km',
    'prediction', 'metric', 'metric_metadata', 'context_metadata', 'support_diagnostic', 'input_inventory'])
def test_rehashed_output_tampering_rejected(tmp_path, attack):
    out = tmp_path/'run'
    shutil.copytree(PILOT, out)
    assert audit.verify(out)['all_checks_passed']  # Ensure attack failures have the intended cause.
    contexts = pd.read_csv(out/'contexts.csv')
    sim = contexts[contexts.scope == 'simulation']
    k = sim.iloc[0].context_key
    folder = out/'contexts'/k
    target = None
    if attack in ['weights', 'labels']:
        target = folder/'calibration.csv.gz'
        d = audit.read(target)
        row = d.index[d.weight_terminal_ipcw > 0][0]
        if attack == 'weights':
            d.loc[row, 'weight_terminal_ipcw'] += .1
        else:
            d.loc[row, 'label_terminal_ipcw'] = 1-d.loc[row, 'label_terminal_ipcw']
        d.to_csv(target, index=False)
    elif attack in ['map_slope', 'failed_map']:
        if attack == 'failed_map':
            k = sim[sim.scenario == 'horizon_support_gap'].iloc[0].context_key
            folder = out/'contexts'/k
        target = folder/'maps.json'
        data = json.loads(target.read_text())
        if attack == 'map_slope':
            data['terminal']['slope'] += .1
        else:
            data['horizon_ipcw']['status'] = 'ok'
        target.write_text(json.dumps(data))
    elif attack == 'km':
        target = folder/'censor_km.csv'
        d = audit.read(target)
        d.loc[0, 'g_before'] = .999
        d.to_csv(target, index=False)
    elif attack == 'prediction':
        target = folder/'predictions.csv.gz'
        d = audit.read(target)
        d.loc[0, 'raw'] += .001
        d.to_csv(target, index=False)
    elif attack in ['metric', 'metric_metadata']:
        target = out/'metrics.csv'
        d = audit.read(target)
        row = d.index[(d.context_key == k) & (d.variant == 'raw')][0]
        if attack == 'metric':
            d.loc[row, 'brier'] += .001
        else:
            # Keep context identities and all scientific numbers intact.
            a, b = sim.iloc[0].context_key, sim.iloc[1].context_key
            sa, sb = sim.iloc[0].scenario, sim.iloc[1].scenario
            d.loc[d.context_key == a, 'scenario'] = sb
            d.loc[d.context_key == b, 'scenario'] = sa
        d.to_csv(target, index=False)
    elif attack in ['context_metadata', 'support_diagnostic']:
        target = out/'contexts.csv'
        d = audit.read(target)
        if attack == 'context_metadata':
            d.loc[d.context_key == k, 'seed'] += 1
        else:
            d.loc[d.context_key == k, 'g_at_max_true_terminal'] = .999
        d.to_csv(target, index=False)
    else:
        target = out/'input_hashes.json'
        data = json.loads(target.read_text())
        data.pop(next(x for x in data if x.endswith('/verification.json')))
        target.write_text(json.dumps(data))
    hashes = json.loads((out/'result_hashes.json').read_text())
    rel = str(target.relative_to(out))
    if rel in hashes:
        hashes[rel] = audit.digest(target)
        (out/'result_hashes.json').write_text(json.dumps(hashes))
    with pytest.raises((AssertionError, KeyError, ValueError)):
        audit.verify(out)
