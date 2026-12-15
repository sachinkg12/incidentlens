"""Reconstruct cohorts, score transforms, calibration and paired differences."""
from pathlib import Path
import argparse
import json
import sys
import warnings

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

import incidentlens_horizon_v3 as h
from incidentlens_validation_v2 import robustness_grid
from verify_incidentlens_horizon_v3 import reconstruct, independent_available
from incidentlens.data.loader import load_event_log
from incidentlens.features.builder import make_encoder
from incidentlens.evaluation.provenance import digest_file, frame_digest, json_digest, write_json_atomic


def close(a, b):
    np.testing.assert_allclose(np.asarray(a, dtype=float), np.asarray(b, dtype=float), rtol=1e-10, atol=1e-11)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', default='outputs/incidentlens_robustness_20261117')
    parser.add_argument('--report')
    parser.add_argument('--refit', action='store_true')
    args = parser.parse_args()
    out = Path(args.run)
    complete = json.loads((out / 'COMPLETE.json').read_text())
    manifest = json.loads((out / 'manifest.json').read_text())
    protocol = manifest['protocol']; base = ROOT / protocol['base_run']
    assert digest_file(ROOT / manifest.get('driver_path', 'scripts/incidentlens_robustness.py')) == manifest['driver_sha256']
    if 'horizon_driver_path' in manifest:
        assert digest_file(ROOT / manifest['horizon_driver_path']) == manifest['horizon_driver_sha256']
    for name, sha in manifest.get('helper_sources', {}).items():
        assert digest_file(ROOT / name) == sha, name
    if 'engineering_test_path' in manifest:
        assert digest_file(ROOT / manifest['engineering_test_path']) == manifest['engineering_test_sha256']
    if 'paired_analysis_sha256' in manifest:
        assert digest_file(ROOT / 'scripts/analyze_incidentlens_horizon.py') == manifest['paired_analysis_sha256']
    assert digest_file(ROOT / manifest.get('protocol_path', 'configs/incidentlens_robustness_20261117.json')) == manifest['protocol_sha256']
    if 'wrapper_path' in manifest:
        assert digest_file(ROOT / manifest['wrapper_path']) == manifest['wrapper_sha256']
    assert digest_file(ROOT / 'tests/test_incidentlens_robustness.py') == manifest['test_sha256']
    for name, sha in manifest['runtime']['source_hashes'].items():
        assert digest_file(ROOT / name) == sha, name
    for name, sha in protocol['base_file_hashes'].items():
        assert digest_file(base / name) == sha, name
    bm = json.loads((base / 'manifest.json').read_text())
    metrics = pd.read_csv(out / 'metrics.csv')
    contrasts = pd.read_csv(out / 'contrasts.csv')
    grid_counts = robustness_grid(out, protocol, metrics, contrasts, complete)
    counts = dict(classifiers=0, prediction_rows=0, calibration_rows=0, metric_rows=0,
                  supported_metric_rows=0,
                  unsupported_maps=0, refitted_classifiers=0, contrast_intervals=0,
                  baseline_files_unchanged=len(protocol['base_file_hashes']))
    assert not metrics[['key', 'variant']].duplicated().any()
    for ds in protocol['datasets']:
        cfg = bm['configs'][ds]; raw = load_event_log(cfg)
        assert raw.dataset_hash == bm['data_hashes'][ds]
        frame = None
        for horizon in protocol['horizons']:
            cases = reconstruct(raw, bm['protocol']['terminal_states'][ds], horizon, h.decision_hours(bm['protocol']))
            if frame is None:
                frame = h.snapshot(raw, cases, cfg, ds)
            ordered = cases.sort_values('first_observed_at', kind='mergesort').index
            def boundary(q):
                return cases.loc[ordered[int(round(q * len(ordered)))], 'first_observed_at'] if q < 1 else pd.Timestamp.max
            for spec in bm['protocol']['folds']:
                fold = f"f{int(100 * spec['train_fraction'])}"
                if fold not in protocol['folds']:
                    continue
                cut, cal_end, stop = [boundary(spec[q]) for q in ['train_fraction', 'calibration_end', 'test_end']]
                arrivals = cases.first_observed_at
                train = cases.loc[arrivals.lt(cut) & independent_available(cases, cut, 'horizon_witness')].sort_values('decision_at', kind='mergesort').index
                test = cases.loc[arrivals.ge(cal_end) & arrivals.lt(stop) & cases.eligible & cases.y.notna()].sort_values('decision_at', kind='mergesort').index
                pools = {rule: cases.loc[arrivals.ge(cut) & arrivals.lt(cal_end) & independent_available(cases, cal_end, rule)].sort_values('decision_at', kind='mergesort').index for rule in h.RULES}
                assert set(train).isdisjoint(test)
                for ids in pools.values():
                    assert set(train).isdisjoint(ids) and set(test).isdisjoint(ids)
                enc = make_encoder(cfg).fit(frame.loc[train])
                x, names = enc.transform(frame.loc[train]); x = np.nan_to_num(x)
                for family in protocol['models']:
                    key = f'{ds}_{fold}_h{horizon}_{family}'
                    failed_path = out / 'predictions' / f'{key}.failed.json'
                    if failed_path.exists():
                        failure = json.loads(failed_path.read_text())
                        fingerprint = failure.pop('fingerprint')
                        assert json_digest(failure) == fingerprint
                        assert failure['key'] == key and failure['fit']['status'] == 'nonconverged'
                        assert failure['train_ids'] == train.tolist()
                        assert failure['train_frame_sha256'] == frame_digest(frame.loc[train])
                        assert failure['test_frame_sha256'] == frame_digest(frame.loc[test])
                        assert failure['train_labels_sha256'] == frame_digest(cases.loc[train, 'y'])
                        assert failure['encoded_names'] == names
                        for param, value in protocol['models'][family].items():
                            assert failure['fit']['model_params'][param] == value
                        counts['metric_rows'] += 1
                        continue
                    meta = json.loads((out / 'predictions' / f'{key}.meta.json').read_text())
                    fingerprint = meta.pop('fingerprint'); assert json_digest(meta) == fingerprint
                    pred_path = out / 'predictions' / f'{key}.csv.gz'
                    cal_path = out / 'predictions' / f'{key}_calibration.csv.gz'
                    assert digest_file(pred_path) == meta['prediction_sha256']
                    assert digest_file(cal_path) == meta['calibration_sha256']
                    pred = pd.read_csv(pred_path, dtype={'incident_id': str}).set_index('incident_id')
                    cal = pd.read_csv(cal_path, dtype={'incident_id': str})
                    assert pred.index.equals(test) and meta['train_ids'] == train.tolist()
                    assert np.array_equal(pred.y, cases.loc[test, 'y'].to_numpy(int))
                    assert meta['train_frame_sha256'] == frame_digest(frame.loc[train])
                    assert meta['test_frame_sha256'] == frame_digest(frame.loc[test])
                    assert meta['train_labels_sha256'] == frame_digest(cases.loc[train, 'y'])
                    assert meta['encoded_names'] == names and meta['fit']['status'] == 'ok'
                    fit = meta['fit']
                    for param, value in protocol['models'][family].items():
                        assert fit['model_params'][param] == value
                    scaler = None
                    if family == 'linear_svm':
                        scaler = StandardScaler().fit(x)
                        close(scaler.mean_, fit['scaler']['mean']); close(scaler.scale_, fit['scaler']['scale'])
                        assert fit['scaler']['n_samples_seen'] == len(train)
                        assert 'p_raw' not in pred and fit['scale'] > 0
                        close(pred.z, (pred.score - fit['center']) / fit['scale'])
                    else:
                        close(pred.p_raw, pred.score)
                        q = np.clip(pred.score, 1e-6, 1 - 1e-6)
                        close(pred.z, np.log(q / (1 - q)))
                    close(pred.prior, float(cases.loc[train, 'y'].mean()))
                    if args.refit and fold == 'f70' and (ds, horizon) in [('uci', 4), ('bpic2012', 24), ('external_helpdesk', 24)]:
                        xt, _ = enc.transform(frame.loc[test]); xt = np.nan_to_num(xt)
                        model = LinearSVC(**fit['model_params']) if scaler else RandomForestClassifier(**fit['model_params'])
                        with threadpool_limits(limits=1):
                            model.fit(scaler.transform(x) if scaler else x, cases.loc[train, 'y'].to_numpy(int))
                            score = model.decision_function(scaler.transform(xt)) if scaler else model.predict_proba(xt)[:, 1]
                        close(score, pred.score)
                        if scaler:
                            train_score = model.decision_function(scaler.transform(x))
                            close(train_score.mean(), fit['center']); close(train_score.std() or 1., fit['scale'])
                        counts['refitted_classifiers'] += 1
                    for rule, ids in pools.items():
                        saved = cal[cal.rule.eq(rule)].set_index('incident_id')
                        cm = meta['calibration'][rule]
                        assert cm['n'] == len(ids)
                        assert saved.index.equals(ids) and cm['ids'] == ids.tolist()
                        assert cm['frame_sha256'] == frame_digest(frame.loc[ids])
                        assert cm['labels_sha256'] == frame_digest(cases.loc[ids, 'y'])
                        assert np.array_equal(saved.y, cases.loc[ids, 'y'].to_numpy(int))
                        if scaler:
                            close(saved.z, (saved.score - fit['center']) / fit['scale'])
                        else:
                            q = np.clip(saved.score, 1e-6, 1 - 1e-6); close(saved.z, np.log(q / (1 - q)))
                        if len(ids) < protocol['calibration']['min_cases'] or saved.y.nunique() < 2:
                            assert cm['status'] == 'insufficient_calibration_support'
                        else:
                            with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=1):
                                warnings.simplefilter('always', ConvergenceWarning)
                                model = LogisticRegression(C=protocol['calibration']['C'], max_iter=protocol['calibration']['max_iter']).fit(saved[['z']], saved.y)
                            close(model.coef_[0, 0], cm['slope']); close(model.intercept_[0], cm['intercept'])
                            warned = any(issubclass(w.category, ConvergenceWarning) for w in caught)
                            expected_status = 'calibration_nonconverged' if warned else ('nonpositive_calibration_slope' if model.coef_[0,0] <= 0 else 'ok')
                            assert cm['status'] == expected_status
                            if cm['status'] == 'ok':
                                assert cm['slope'] > 0
                                close(model.predict_proba(pred[['z']])[:, 1], pred[f'p_cal_{rule}'])
                            else:
                                assert cm['slope'] <= 0 or cm['status'] == 'calibration_nonconverged'
                        if cm['status'] != 'ok':
                            assert f'p_cal_{rule}' not in pred
                            counts['unsupported_maps'] += 1
                        counts['calibration_rows'] += len(saved)
                    for row in metrics[metrics.key.eq(key)].itertuples():
                        if row.status != 'ok':
                            assert row.variant.startswith('cal_') and meta['calibration'][row.variant[4:]]['status'] == row.status
                            counts['metric_rows'] += 1
                            continue
                        assert row.n == len(test) and row.positives == int(pred.y.sum())
                        p = pred.score if row.variant in ['raw', 'raw_margin'] else (pred.prior if row.variant == 'training_prior' else pred['p_' + row.variant])
                        close(row.auroc, roc_auc_score(pred.y, p) if pred.y.nunique()==2 else np.nan)
                        close(row.ap, average_precision_score(pred.y, p) if pred.y.sum() else np.nan)
                        if row.variant == 'raw_margin':
                            assert pd.isna(row.brier) and pd.isna(row.logloss) and pd.isna(row.mean_probability)
                        else:
                            assert p.between(0, 1).all()
                            close(row.brier, np.mean((pred.y - p) ** 2)); close(row.mean_probability, p.mean())
                            clipped = np.clip(p, np.finfo(float).eps, 1 - np.finfo(float).eps)
                            close(row.logloss, -np.mean(pred.y * np.log(clipped) + (1 - pred.y) * np.log(1 - clipped)))
                        counts['metric_rows'] += 1
                        counts['supported_metric_rows'] += 1
                    cc = contrasts[(contrasts.dataset == ds) & (contrasts.horizon == horizon) & (contrasts.fold == fold) & (contrasts.family == family)]
                    for row in cc.itertuples():
                        p0, p1 = pred['p_cal_' + row.rule0], pred['p_cal_' + row.rule1]
                        delta = (p1 - pred.y) ** 2 - (p0 - pred.y) ** 2
                        close(row.delta_brier, delta.mean())
                        weeks = cases.loc[test, 'first_observed_at'].dt.to_period('W').astype(str)
                        totals = pd.DataFrame({'week': weeks, 'delta': delta, 'n': 1}).groupby('week')[['delta', 'n']].sum().to_numpy()
                        assert row.groups == len(totals)
                        rng = np.random.default_rng(8401); values = []
                        for _ in range(1000):
                            ix = rng.integers(0, len(totals), len(totals)); values.append(totals[ix, 0].sum() / totals[ix, 1].sum())
                        close([row.low, row.high], np.quantile(values, [.025, .975]))
                        counts['contrast_intervals'] += 1
                    counts['classifiers'] += 1; counts['prediction_rows'] += len(pred)
        print(ds, 'verified', flush=True)
    assert counts['classifiers'] == complete['classifiers']
    assert counts['metric_rows'] == len(metrics)
    counts.update(grid_counts)
    assert counts['contrast_intervals'] == len(contrasts)
    counts.update(all_checks_passed=True, verifier_sha256=digest_file(__file__))
    counts['exact_grid_coverage'] = True
    counts['coverage_contract_sha256'] = digest_file(ROOT / 'scripts/incidentlens_validation_v2.py')
    if args.report:
        write_json_atomic(Path(args.report), counts)
    print(json.dumps(counts, indent=2))


if __name__ == '__main__':
    main()
