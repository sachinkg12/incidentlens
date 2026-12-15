"""Temporal isolation, deterministic choice, explicit failures and checkpoint tests."""
import copy
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import incidentlens_selection as s


def clock_cases():
    cutoff = pd.Timestamp('2020-02-01')
    df = pd.DataFrame(index=['early', 'deadline_equal', 'label_equal', 'terminal_equal', 'late', 'unknown', 'ineligible'])
    df['eligible'] = True
    df['y'] = 1.
    df['deadline_at'] = cutoff - pd.Timedelta(hours=4)
    df['label_available_at'] = cutoff - pd.Timedelta(hours=2)
    df['first_terminal_at'] = cutoff - pd.Timedelta(hours=1)
    df.at['deadline_equal', 'deadline_at'] = cutoff
    df.at['label_equal', 'label_available_at'] = cutoff
    df.at['terminal_equal', 'first_terminal_at'] = cutoff
    df.at['late', 'label_available_at'] = cutoff + pd.Timedelta(hours=1)
    df.at['unknown', 'y'] = np.nan
    df.at['ineligible', 'eligible'] = False
    return cutoff, df


def test_availability_is_strict_and_terminal_is_additional_guard():
    cutoff, cases = clock_cases()
    assert list(s.available(cases, cases.index, cutoff, 'horizon_witness')) == ['early', 'terminal_equal']
    assert list(s.available(cases, cases.index, cutoff, 'terminal_observed')) == ['early']
    with pytest.raises(ValueError):
        s.available(cases, cases.index, cutoff, 'other')


def test_partition_includes_unknown_arrivals_and_preserves_ties():
    a = pd.DataFrame({'first_observed_at': pd.to_datetime(['2020-01-01', '2020-01-02', '2020-01-03',
        '2020-01-03', '2020-01-04', '2020-01-05', '2020-01-06', '2020-01-07', '2020-01-08']), 'eligible': True})
    stage, first, second = s.arrival_partition(a, '2020-01-01', '2020-01-09')
    assert stage.loc[2] == stage.loc[3] == 'B'
    assert first == pd.Timestamp('2020-01-03')
    assert second == pd.Timestamp('2020-01-06')
    assert set(stage[stage.eq('A')].index).isdisjoint(stage[stage.eq('B')].index)
    changed = a.copy()
    changed['y'] = [np.nan] * len(a)
    assert s.arrival_partition(changed, '2020-01-01', '2020-01-09')[0].equals(stage)


def test_partition_refuses_unseparable_timestamps():
    a = pd.DataFrame({'first_observed_at': pd.to_datetime(['2020-01-01'] * 9), 'eligible': True})
    with pytest.raises(ValueError):
        s.arrival_partition(a, '2020-01-01', '2020-01-09')


@pytest.mark.parametrize('method', ['raw', 'terminal_observed', 'horizon_witness'])
def test_choice_follows_validation_brier(method):
    y = np.tile([0, 1], 30)
    candidates = {name: np.full(len(y), .5) for name in s.CANDIDATES}
    candidates[method] = np.where(y, .8, .2)
    assert s.choose(y, candidates)['choice'] == method


def test_exact_ties_use_complete_prespecified_order():
    y = np.tile([0, 1], 30)
    p = np.full(len(y), .5)
    assert s.choose(y, {name: p for name in reversed(s.CANDIDATES)})['choice'] == 'raw'
    c = {'raw': np.ones(len(y)), 'terminal_observed': p, 'horizon_witness': p}
    assert s.choose(y, c)['choice'] == 'terminal_observed'


def test_fallbacks_are_separate_from_actual_validation_choice():
    y = np.tile([0, 1], 30)
    p = np.full(len(y), .5)
    assert s.choose(y, {})['status'] == 'base_model_unavailable'
    assert s.choose(y, {'raw': p})['status'] == 'raw_fallback_no_valid_map'
    assert s.choose(y[:10], {'raw': p[:10], 'terminal_observed': y[:10]})['status'] == 'raw_fallback_insufficient_validation'
    assert s.choose(y, {'raw': p, 'terminal_observed': np.ones(len(y))})['status'] == 'raw_selected_by_validation'


def test_invalid_validation_forecasts_are_rejected():
    for p in [np.array([np.nan, .5]), np.array([1.1, .5]), np.array([.5])]:
        with pytest.raises(ValueError):
            s.choose(np.array([0, 1]), {'raw': p})


def test_failed_calibrator_is_unavailable_not_raw_alias():
    model = s.fit_map(np.zeros(40, int), np.linspace(-2, 2, 40), 'refit_c1')
    assert model['status'] == 'insufficient_calibration_support'
    assert s.probabilities(model, np.zeros(3)) is None
    y = np.repeat([1, 0], 30)
    bad = s.fit_map(y, np.r_[np.zeros(30), np.ones(30)], 'refit_c1')
    assert bad['status'] == 'nonpositive_calibration_slope'
    assert s.probabilities(bad, np.zeros(3)) is None


def test_missing_outcome_bounds_and_low_week_support():
    assert s.difference_bounds(100, 10, -.01) == pytest.approx([-11/110, 9/110])
    assert s.difference_bounds(100, 0, -.01) == [-.01, -.01]
    first = pd.Series(pd.date_range('2020-01-01', periods=5, freq='h'))
    info = s.conditional_interval(first, np.zeros(5), {'min_occupied_weeks': 8}, 1)
    assert info['interval_status'] == 'too_few_calendar_weeks'
    assert info['low'] is None


def test_paired_week_interval_keeps_case_weighted_difference():
    first = pd.Series(pd.date_range('2020-01-01', periods=10, freq='7D'))
    info = s.conditional_interval(first, np.full(10, -.04),
        {'min_occupied_weeks': 8, 'bootstrap_replicates': 100, 'interval': .95}, 1)
    assert info['low'] == pytest.approx(-.04)
    assert info['high'] == pytest.approx(-.04)


def build_fixture(root, flip_C=False):
    baseline = root / 'baseline'
    run = baseline / 'outputs/incidentlens_calendar_windows_20261117_v3/predictions'
    base = baseline / 'outputs/incidentlens_horizon_20261117'
    run.mkdir(parents=True)
    base.mkdir(parents=True)
    n = 300
    index = pd.Index([f'case{i:04d}' for i in range(n)], name='incident_id')
    arrival = pd.Series(pd.date_range('2020-01-01', periods=n, freq='h'), index=index)
    y = np.tile([0, 0, 1, 1], n//4)
    if flip_C:
        y[200:] = 1-y[200:]
    decision = arrival + pd.Timedelta(hours=1)
    deadline = decision + pd.Timedelta(hours=4)
    terminal = decision + pd.to_timedelta(np.where(y, 24, 2), unit='h')
    label = terminal.where(y == 0, deadline + pd.Timedelta(hours=1))
    cases = pd.DataFrame({'first_observed_at': arrival, 'decision_at': decision, 'deadline_at': deadline,
        'first_terminal_at': terminal, 'last_record_at': terminal+pd.Timedelta(hours=1),
        'label_available_at': label, 'eligible': True, 'y': y}, index=index)
    # Scores deliberately stay unchanged when C outcomes change.
    raw = np.tile([.1, .3, .6, .8], n//4)
    pred = pd.DataFrame({'y': y, 'raw': raw}, index=index)
    predfile = run / 'uci_f70_h4.csv.gz'
    pred.to_csv(predfile, compression='gzip')
    cases.to_csv(base / 'uci_h4_cases.csv.gz', compression='gzip')
    s.write_json(run / 'uci_f70_h4.meta.json', {'status': 'ok', 'train_cut': '2019-12-01',
        'test_start': '2020-01-01', 'test_stop': '2262-04-11', 'train_ids': ['older_case'],
        'test_ids': index.tolist(), 'prediction_sha256': s.digest(predfile)})
    config = json.loads((Path(__file__).resolve().parents[1] / 'configs/selection_protocol.json').read_text())
    config.update(datasets=['uci'], horizons=[4])
    config_path = root / 'config.json'
    s.write_json(config_path, config)
    return baseline, config_path


def test_C_outcome_perturbation_does_not_change_fit_or_choice(tmp_path, monkeypatch):
    results = []
    for version, flip in [('one', False), ('two', True)]:
        root = tmp_path / version
        base, cfg = build_fixture(root, flip)
        monkeypatch.setattr(s, 'SPACE', root)
        monkeypatch.setattr(s, 'BASELINE', base)
        out = root / 'run'
        s.plan_phase(cfg, out)
        s.prepare_phase(out)
        results.append(s.read_json(out / 'prepared/selection_lock.json')['contexts'])
        assert not (out / 'evaluation').exists()
        forecasts = pd.read_csv(out / 'prepared/uci_f70_h4_C_forecasts.csv.gz')
        assert 'y' not in forecasts
        s.evaluate_phase(out)
        assert s.read_json(out / 'COMPLETE.json')['summary']['base_classifier_fits'] == 0
    assert results[0] == results[1]


def test_input_mutation_and_repeated_phase_are_rejected(tmp_path, monkeypatch):
    base, cfg = build_fixture(tmp_path)
    monkeypatch.setattr(s, 'SPACE', tmp_path)
    monkeypatch.setattr(s, 'BASELINE', base)
    out = tmp_path / 'run'
    s.plan_phase(cfg, out)
    with pytest.raises(FileExistsError):
        s.plan_phase(cfg, out)
    s.prepare_phase(out)
    with pytest.raises(FileExistsError):
        s.prepare_phase(out)
    path = out / 'prepared/maps.csv'
    path.write_text(path.read_text() + '\n')
    with pytest.raises(ValueError, match='Prepared file changed'):
        s.evaluate_phase(out)
    raw = base / 'outputs/incidentlens_calendar_windows_20261117_v3/predictions/uci_f70_h4.csv.gz'
    raw.write_bytes(raw.read_bytes() + b'changed')
    with pytest.raises(ValueError, match='Frozen input changed'):
        s.load_plan(out)


@pytest.mark.parametrize('attack', ['train_id_overlap', 'training_date'])
def test_training_metadata_defects_abort_instead_of_becoming_unsupported(tmp_path, monkeypatch, attack):
    base, cfg = build_fixture(tmp_path)
    monkeypatch.setattr(s, 'SPACE', tmp_path)
    monkeypatch.setattr(s, 'BASELINE', base)
    path = base / 'outputs/incidentlens_calendar_windows_20261117_v3/predictions/uci_f70_h4.meta.json'
    meta = s.read_json(path)
    if attack == 'train_id_overlap':
        meta['train_ids'] = ['case0001']
    else:
        meta['train_cut'] = '2020-01-03'
    s.write_json(path, meta)
    with pytest.raises(ValueError, match='Training'):
        s.plan_phase(cfg, tmp_path / 'run')


def test_output_guard_blocks_baseline_and_other_projects(tmp_path, monkeypatch):
    monkeypatch.setattr(s, 'SPACE', tmp_path / 'experiment')
    monkeypatch.setattr(s, 'BASELINE', tmp_path / 'experiment/baseline')
    for path in [tmp_path / 'original', s.BASELINE, s.BASELINE / 'outputs']:
        with pytest.raises(ValueError):
            s.safe_output(path)


def test_all_unsupported_partitions_are_retained_without_empty_CSV_crash(tmp_path, monkeypatch):
    base, cfg = build_fixture(tmp_path)
    monkeypatch.setattr(s, 'SPACE', tmp_path)
    monkeypatch.setattr(s, 'BASELINE', base)
    path = base / 'outputs/incidentlens_horizon_20261117/uci_h4_cases.csv.gz'
    cases = pd.read_csv(path)
    cases['first_observed_at'] = '2020-01-01'
    cases.to_csv(path, index=False, compression='gzip')
    out = tmp_path / 'run'
    s.plan_phase(cfg, out)
    s.prepare_phase(out)
    s.evaluate_phase(out)
    summary = s.read_json(out / 'COMPLETE.json')['summary']
    assert summary['context_opportunities'] == 1
    assert summary['usable_C_contexts'] == 0
    assert pd.read_csv(out / 'evaluation/conclusions.csv').status.tolist() == ['unsupported_partition']
    assert pd.read_csv(out / 'evaluation/metrics.csv').empty
