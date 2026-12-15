"""Integration regression gates for versioned immutable-run tooling."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'src')]
import incidentlens_horizon_v3 as h
import incidentlens_robustness_v2 as r
import verify_incidentlens_robustness_v2 as verifier
from incidentlens_validation_v2 import core_grid, robustness_grid
from incidentlens.data.loader import load_event_log
from incidentlens.evaluation.provenance import digest_file, write_json_atomic


@pytest.fixture(scope='module')
def base(tmp_path_factory):
    folder = tmp_path_factory.mktemp('two_hour_horizon')
    return build_base(folder)


def build_base(folder, single_class_test=False):
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(120):
        start = pd.Timestamp('2020-01-01') + pd.Timedelta(days=i)
        for j, (hour, state, actor) in enumerate([(0, 'New', 'A'), (1.5, 'Active', 'B'),
                (2.5, 'Active', 'FUTURE'), (3 if i % 2 or (single_class_test and i >= 96) else 8, 'Resolved', 'C'), (12, 'Closed', 'C')]):
            rows.append(dict(number=f'I{i:03}', incident_state=state, assignment_group=actor,
                category='risk' if i % 2 == 0 else 'short', sys_updated_at=start + pd.Timedelta(hours=hour),
                opened_at=start, sys_mod_count=j))
    source = folder / 'source.csv'; pd.DataFrame(rows).to_csv(source, index=False)
    cfg = dict(dataset=dict(name='toy', path=str(source), missing_sentinels=[''],
        column_mapping={**{'incident_id':'number'}, **{c:c for c in ['incident_state', 'assignment_group',
            'category', 'sys_updated_at', 'opened_at', 'sys_mod_count']}}),
        analysis=dict(terminal_states=['Resolved', 'Closed']),
        features=dict(high_cardinality_columns=['assignment_group'], rare_level_min_count=1))
    protocol = dict(terminal_states={'toy':['Resolved', 'Closed']}, horizons_hours=[4],
        decision_hours_after_first_observed_record=2, features=['dynamic'],
        folds=[dict(train_fraction=.5, calibration_end=.8, test_end=1.)],
        model=dict(family='HistGradientBoostingClassifier', max_iter=10, max_depth=2,
            learning_rate=.1, early_stopping=False, random_state=42),
        # This synthetic fixture has no dependency on a historical archive.
        prior_archive_sha256=digest_file(source))
    out = folder / 'base'; (out / 'predictions').mkdir(parents=True)
    manifest = dict(configs={'toy':cfg}, protocol=protocol, data_hashes={'toy':digest_file(source)},
        runtime={'source_hashes':{}}, horizon_sources={})
    write_json_atomic(out / 'manifest.json', manifest)
    metrics, cohorts, reviews = h.run_log(out, 'toy', cfg, protocol)
    for name, data in [('metrics', metrics), ('cohorts', cohorts), ('reviews', reviews)]:
        pd.DataFrame(data).to_csv(out / f'{name}.csv', index=False)
    write_json_atomic(out / 'COMPLETE.json', dict(classifiers=3, metric_rows=len(metrics), review_rows=len(reviews)))
    return out, manifest


def test_actual_run_log_honors_two_hour_clock_and_prefix(base):
    out, manifest = base; cfg = manifest['configs']['toy']
    cases = pd.read_csv(out / 'toy_h4_cases.csv.gz')
    assert (pd.to_datetime(cases.decision_at) - pd.to_datetime(cases.first_observed_at)).eq(pd.Timedelta(hours=2)).all()
    raw = load_event_log(cfg)
    reconstructed = h.observed_cases(raw, ['Resolved', 'Closed'], 4, h.decision_hours(manifest['protocol']))
    frame = h.snapshot(raw, reconstructed, cfg, 'toy')
    assert frame.n_events_observed.eq(2).all()
    assert frame.latest_assignment_group.eq('B').all()
    for path in (out / 'predictions').glob('*.meta.json'):
        meta = json.loads(path.read_text())
        assert meta['train_ids'] and meta['calibration']['horizon_witness']['ids']


def test_core_exact_grid_rejects_deleted_metric_even_with_adjusted_counts(base):
    out, manifest = base
    metrics, cohorts, reviews = [pd.read_csv(out / f'{name}.csv') for name in ['metrics','cohorts','reviews']]
    complete = json.loads((out / 'COMPLETE.json').read_text())
    assert core_grid(out, manifest, metrics, cohorts, reviews, complete) == 3
    damaged = metrics.iloc[1:].copy(); complete['metric_rows'] -= 1
    with pytest.raises(ValueError, match='core metric grid'):
        core_grid(out, manifest, damaged, cohorts, reviews, complete)
    with pytest.raises(ValueError, match='core cohort grid'):
        core_grid(out, manifest, metrics, cohorts.iloc[1:], reviews, complete)
    with pytest.raises(ValueError, match='core review grid'):
        core_grid(out, manifest, metrics, cohorts, reviews.iloc[1:], complete)
    extra = metrics.iloc[:1].copy(); extra['key'] = 'unexpected_classifier'
    with pytest.raises(ValueError, match='core metric grid'):
        core_grid(out, manifest, pd.concat([metrics, extra]), cohorts, reviews, complete)


def protocol_for(base_path, families):
    params = {'rf':dict(n_estimators=5, min_samples_leaf=1, random_state=42, n_jobs=1),
              'linear_svm':dict(C=1, max_iter=20000, random_state=42, dual='auto')}
    return dict(base_run=str(base_path), datasets=['toy'], horizons=[4], folds=['f50'],
        models={family:params[family] for family in families}, n_classifiers=len(families),
        calibration=dict(C=1, max_iter=2000, min_cases=30), base_file_hashes={})


def make_robust_run(tmp_path, base, protocol, monkeypatch, failed_families=()):
    base_path, bm = base; out = tmp_path / 'run'; (out / 'predictions').mkdir(parents=True)
    original = r.fit_family
    def fit(family, x, y, params):
        if family in failed_families:
            return None, dict(status='nonconverged', model_params=params, n_iter=1,
                              center=0., scale=1., scaler=None)
        return original(family, x, y, params)
    monkeypatch.setattr(r, 'fit_family', fit)
    path = tmp_path / 'protocol.json'; write_json_atomic(path, protocol)
    manifest = dict(protocol=protocol, protocol_path=str(path), protocol_sha256=digest_file(path),
        runtime={'source_hashes':{}}, driver_path='scripts/incidentlens_robustness_v2.py',
        driver_sha256=digest_file(ROOT / 'scripts/incidentlens_robustness_v2.py'),
        test_sha256=digest_file(ROOT / 'tests/test_incidentlens_robustness.py'))
    write_json_atomic(out / 'manifest.json', manifest)
    r.run(out, protocol, bm)
    return out


@pytest.mark.parametrize('families,failed', [(['rf'], ['rf']),
    (['rf','linear_svm'], ['rf']), (['rf','linear_svm'], ['linear_svm']),
    (['rf','linear_svm'], ['rf','linear_svm'])])
def test_failed_first_trailing_single_and_all_fits_persist_and_verify(base, tmp_path, monkeypatch, families, failed):
    protocol = protocol_for(base[0], families)
    out = make_robust_run(tmp_path, base, protocol, monkeypatch, failed)
    metrics = pd.read_csv(out / 'metrics.csv'); contrasts = pd.read_csv(out / 'contrasts.csv')
    assert list(metrics.columns) == r.METRIC_COLUMNS
    assert list(contrasts.columns) == r.CONTRAST_COLUMNS
    complete = json.loads((out / 'COMPLETE.json').read_text())
    counts = robustness_grid(out, protocol, metrics, contrasts, complete)
    assert counts == dict(attempted_classifiers=len(families), failed_classifiers=len(failed))
    assert complete['classifiers'] == len(families) - len(failed)
    assert set(metrics.loc[metrics.variant.eq('fit_failed'), 'family']) == set(failed)
    report = tmp_path / 'verified.json'
    monkeypatch.setattr(sys, 'argv', ['verify', '--run', str(out), '--report', str(report)])
    verifier.main()
    assert json.loads(report.read_text())['all_checks_passed']


def test_robust_exact_grid_rejects_deleted_metric_contrast_and_duplicates(base, tmp_path, monkeypatch):
    protocol = protocol_for(base[0], ['rf'])
    out = make_robust_run(tmp_path, base, protocol, monkeypatch)
    metrics, contrasts = [pd.read_csv(out / f'{name}.csv') for name in ['metrics','contrasts']]
    complete = json.loads((out / 'COMPLETE.json').read_text())
    assert len(contrasts) == 2
    for damaged, damaged_contrasts in [(metrics.iloc[1:], contrasts), (metrics, contrasts.iloc[1:]),
            (pd.concat([metrics, metrics.iloc[:1]]), contrasts),
            (metrics, pd.concat([contrasts, contrasts.iloc[:1]]))]:
        with pytest.raises(ValueError, match='grid'):
            robustness_grid(out, protocol, damaged, damaged_contrasts, complete)
    extra_metric = metrics.iloc[:1].copy(); extra_metric['variant'] = 'unexpected_variant'
    extra_contrast = contrasts.iloc[:1].copy(); extra_contrast['family'] = 'unexpected_family'
    for mm, cc in [(pd.concat([metrics, extra_metric]), contrasts), (metrics, pd.concat([contrasts, extra_contrast]))]:
        with pytest.raises(ValueError, match='grid'):
            robustness_grid(out, protocol, mm, cc, complete)


def test_metric_context_must_match_its_canonical_key(base, tmp_path, monkeypatch):
    out, manifest = base
    metrics, cohorts, reviews = [pd.read_csv(out / f'{name}.csv') for name in ['metrics','cohorts','reviews']]
    complete = json.loads((out / 'COMPLETE.json').read_text())
    for field, value in [('dataset','DOES_NOT_EXIST'),('fold','f99'),('horizon',999),
                         ('train_rule','INVALID'),('policy','INVALID')]:
        damaged = metrics.copy(); damaged.loc[0, field] = value
        with pytest.raises(ValueError, match='core metric grid'):
            core_grid(out, manifest, damaged, cohorts, reviews, complete)
    protocol = protocol_for(out, ['rf'])
    rr = make_robust_run(tmp_path, base, protocol, monkeypatch)
    mm, cc = [pd.read_csv(rr / f'{name}.csv') for name in ['metrics','contrasts']]
    counts = json.loads((rr / 'COMPLETE.json').read_text())
    for field, value in [('dataset','DOES_NOT_EXIST'),('fold','f99'),('horizon',999),('family','INVALID')]:
        damaged = mm.copy(); damaged.loc[0, field] = value
        with pytest.raises(ValueError, match='robustness metric grid'):
            robustness_grid(rr, protocol, damaged, cc, counts)


def test_real_solver_nonconvergence_is_persisted_and_verified(base, tmp_path, monkeypatch):
    protocol = protocol_for(base[0], ['linear_svm'])
    protocol['models']['linear_svm']['max_iter'] = 1
    out = make_robust_run(tmp_path, base, protocol, monkeypatch)
    complete = json.loads((out / 'COMPLETE.json').read_text())
    assert complete['failed_classifiers'] == complete['attempted_classifiers'] == 1
    assert complete['classifiers'] == 0
    assert pd.read_csv(out / 'metrics.csv').status.tolist() == ['nonconverged']
    assert pd.read_csv(out / 'contrasts.csv').empty
    monkeypatch.setattr(sys, 'argv', ['verify', '--run', str(out)])
    verifier.main()


def test_valid_all_negative_test_block_verifies(tmp_path, monkeypatch):
    base = build_base(tmp_path / 'single_class', single_class_test=True)
    protocol = protocol_for(base[0], ['rf', 'linear_svm'])
    out = make_robust_run(tmp_path, base, protocol, monkeypatch)
    metrics = pd.read_csv(out / 'metrics.csv')
    assert metrics.auroc.isna().all() and metrics.ap.isna().all()
    assert metrics.positives.eq(0).all()
    monkeypatch.setattr(sys, 'argv', ['verify', '--run', str(out)])
    verifier.main()


def test_horizon_calibration_rejects_real_convergence_warning(monkeypatch):
    original = h.LogisticRegression
    monkeypatch.setattr(h, 'LogisticRegression', lambda **kwargs: original(C=kwargs['C'], max_iter=1))
    p = np.linspace(.01, .99, 100); y = (p > .5).astype(int)
    result, metadata = h.sigmoid(y, p, p)
    assert result is None and metadata['status'] == 'calibration_nonconverged'


def test_real_calibration_nonconvergence_is_retained_and_verifies(base, tmp_path, monkeypatch):
    protocol = protocol_for(base[0], ['rf'])
    protocol['calibration']['max_iter'] = 1
    out = make_robust_run(tmp_path, base, protocol, monkeypatch)
    metrics = pd.read_csv(out / 'metrics.csv')
    assert metrics.loc[metrics.variant.str.startswith('cal_'), 'status'].eq('calibration_nonconverged').all()
    assert pd.read_csv(out / 'contrasts.csv').empty
    monkeypatch.setattr(sys, 'argv', ['verify', '--run', str(out)])
    verifier.main()
