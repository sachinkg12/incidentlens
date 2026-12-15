"""Fixed-model-family sensitivity on the frozen horizon study's exact cohorts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import warnings

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'src')]
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

import incidentlens_horizon_v3 as h
from analyze_incidentlens_horizon import paired_brier
from incidentlens.data.loader import load_event_log
from incidentlens.evaluation.provenance import (
    array_digest, digest_file, ensure_manifest, frame_digest, json_digest,
    write_json_atomic,
)
from incidentlens.features.builder import make_encoder

PROTOCOL = ROOT / 'configs/incidentlens_robustness_20261117.json'
METRIC_COLUMNS = ['key','dataset','fold','horizon','family','n_train','status','variant','n','positives','prevalence','auroc','ap','brier','logloss','mean_probability']
CONTRAST_COLUMNS = ['dataset','fold','horizon','family','rule0','rule1','groups','delta_brier','low','high']


def calibration_input(score, family, center=0., scale=1.):
    score = np.asarray(score, dtype=float)
    if family == 'rf':
        p = np.clip(score, 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))
    if family == 'linear_svm':
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError('Training margin scale must be finite and positive')
        return (score - center) / scale
    raise ValueError(family)


def calibrate(y, z, test_z, params):
    y = np.asarray(y, dtype=int)
    if len(y) < params['min_cases'] or len(np.unique(y)) < 2:
        return None, {'status': 'insufficient_calibration_support', 'n': len(y)}
    model = LogisticRegression(C=params['C'], max_iter=params['max_iter'])
    with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=1):
        warnings.simplefilter('always', ConvergenceWarning)
        model.fit(np.asarray(z).reshape(-1, 1), y)
    meta = dict(n=len(y), slope=float(model.coef_[0, 0]),
                intercept=float(model.intercept_[0]), n_iter=int(model.n_iter_[0]))
    if any(issubclass(w.category, ConvergenceWarning) for w in caught):
        return None, dict(status='calibration_nonconverged', **meta)
    if meta['slope'] <= 0:
        return None, dict(status='nonpositive_calibration_slope', **meta)
    return model.predict_proba(np.asarray(test_z).reshape(-1, 1))[:, 1], dict(status='ok', **meta)


def fit_family(family, x, y, params):
    """Fit transformations and score standardization only on training inputs."""
    x = np.nan_to_num(x)
    scaler = StandardScaler().fit(x) if family == 'linear_svm' else None
    model = LinearSVC(**params) if family == 'linear_svm' else RandomForestClassifier(**params)
    with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=1):
        warnings.simplefilter('always', ConvergenceWarning)
        model.fit(scaler.transform(x) if scaler else x, y)
    status = 'nonconverged' if any(issubclass(w.category, ConvergenceWarning) for w in caught) else 'ok'
    def score(values):
        values = np.nan_to_num(values)
        if scaler:
            return model.decision_function(scaler.transform(values))
        return model.predict_proba(values)[:, 1]
    train_score = score(x)
    center = float(train_score.mean()) if scaler else 0.
    scale = float(train_score.std()) if scaler else 1.
    if scale == 0:
        scale = 1.
    meta = dict(status=status, model_params=model.get_params(), center=center, scale=scale,
                train_score_sha256=array_digest(train_score),
                n_iter=int(model.n_iter_) if scaler else None,
                scaler={'mean': scaler.mean_.tolist(), 'scale': scaler.scale_.tolist(),
                        'n_samples_seen': int(scaler.n_samples_seen_)} if scaler else None)
    return score, meta


def ranking_metrics(y, score):
    y = np.asarray(y, dtype=int)
    return dict(n=len(y), positives=int(y.sum()), prevalence=float(y.mean()),
                auroc=float(roc_auc_score(y, score)) if len(np.unique(y)) == 2 else None,
                ap=float(average_precision_score(y, score)) if y.sum() else None,
                brier=None, logloss=None, mean_probability=None)


def run(out, protocol, base_manifest):
    base = ROOT / protocol['base_run']
    rows, contrasts = [], []
    attempted = failed = 0
    def persist():
        pd.DataFrame(rows).reindex(columns=METRIC_COLUMNS).to_csv(out / 'metrics.csv', index=False)
        pd.DataFrame(contrasts).reindex(columns=CONTRAST_COLUMNS).to_csv(out / 'contrasts.csv', index=False)
    persist()
    for ds in protocol['datasets']:
        cfg = base_manifest['configs'][ds]
        raw = load_event_log(cfg)
        assert raw.dataset_hash == base_manifest['data_hashes'][ds]
        frame = None
        for horizon in protocol['horizons']:
            cases = h.observed_cases(raw, base_manifest['protocol']['terminal_states'][ds], horizon, h.decision_hours(base_manifest['protocol']))
            if frame is None:
                frame = h.snapshot(raw, cases, cfg, ds)
            for fold in protocol['folds']:
                base_key = f'{ds}_{fold}_h{horizon}_horizon_witness_dynamic'
                bm = json.loads((base / 'predictions' / f'{base_key}.meta.json').read_text())
                bp = pd.read_csv(base / 'predictions' / f'{base_key}.csv.gz', dtype={'incident_id': str}).set_index('incident_id')
                tr, te = bm['train_ids'], bp.index
                assert frame_digest(frame.loc[tr]) == bm['train_frame_sha256']
                assert frame_digest(frame.loc[te]) == bm['test_frame_sha256']
                assert np.array_equal(cases.loc[te, 'y'].to_numpy(int), bp.y)
                enc = make_encoder(cfg).fit(frame.loc[tr])
                x, names = enc.transform(frame.loc[tr])
                xt, _ = enc.transform(frame.loc[te])
                assert names == bm['encoded_names']
                y = cases.loc[te, 'y'].to_numpy(int)
                ytr = cases.loc[tr, 'y'].to_numpy(int)
                for family, params in protocol['models'].items():
                    key = f'{ds}_{fold}_h{horizon}_{family}'
                    attempted += 1
                    score, fit = fit_family(family, x, ytr, params)
                    common = dict(key=key, dataset=ds, fold=fold, horizon=horizon, family=family,
                                  n_train=len(tr), status='ok')
                    if fit['status'] != 'ok':
                        rows.append(dict(**{**common, 'status': fit['status']}, variant='fit_failed'))
                        failed += 1
                        failure = dict(key=key, base_key=base_key, train_ids=list(tr),
                            train_frame_sha256=frame_digest(frame.loc[tr]), test_frame_sha256=frame_digest(frame.loc[te]),
                            train_labels_sha256=frame_digest(cases.loc[tr, 'y']), encoded_names=names, fit=fit)
                        failure['fingerprint'] = json_digest(failure)
                        write_json_atomic(out / 'predictions' / f'{key}.failed.json', failure)
                        persist()
                        print(key, fit['status'], flush=True)
                        continue
                    native = score(xt)
                    ztest = calibration_input(native, family, fit['center'], fit['scale'])
                    pred = bp[['decision_at', 'deadline_at', 'opened_at', 'y']].copy()
                    pred['score'] = native
                    pred['z'] = ztest
                    prior = float(ytr.mean())
                    pred['prior'] = prior
                    if family == 'rf':
                        pred['p_raw'] = native
                        rows.append(dict(**common, variant='raw', **h.score_metrics(y, native)))
                    else:
                        rows.append(dict(**common, variant='raw_margin', **ranking_metrics(y, native)))
                    rows.append(dict(**common, variant='training_prior', **h.score_metrics(y, np.full(len(y), prior))))
                    calibration, cal_rows = {}, []
                    for rule in h.RULES:
                        ids = bm['calibration'][rule]['ids']
                        xc, _ = enc.transform(frame.loc[ids])
                        cs = score(xc) if len(ids) else np.array([])
                        zc = calibration_input(cs, family, fit['center'], fit['scale'])
                        cy = cases.loc[ids, 'y'].to_numpy(int)
                        cp, cm = calibrate(cy, zc, ztest, protocol['calibration'])
                        calibration[rule] = dict(**cm, ids=ids, labels_sha256=frame_digest(cases.loc[ids, 'y']),
                                                 frame_sha256=frame_digest(frame.loc[ids]))
                        cal_rows.extend(dict(rule=rule, incident_id=i, y=int(yi), score=float(si), z=float(zi))
                                        for i, yi, si, zi in zip(ids, cy, cs, zc))
                        if cp is None:
                            rows.append(dict(**{**common, 'status': cm['status']}, variant=f'cal_{rule}', n=len(y)))
                        else:
                            pred[f'p_cal_{rule}'] = cp
                            rows.append(dict(**common, variant=f'cal_{rule}', **h.score_metrics(y, cp)))
                    ppath = out / 'predictions' / f'{key}.csv.gz'
                    cpath = out / 'predictions' / f'{key}_calibration.csv.gz'
                    pred.to_csv(ppath, compression='gzip')
                    pd.DataFrame(cal_rows, columns=['rule', 'incident_id', 'y', 'score', 'z']).to_csv(cpath, index=False, compression='gzip')
                    meta = dict(key=key, base_key=base_key, base_metadata_sha256=digest_file(base / 'predictions' / f'{base_key}.meta.json'),
                                train_ids=tr, train_frame_sha256=frame_digest(frame.loc[tr]),
                                test_frame_sha256=frame_digest(frame.loc[te]), train_labels_sha256=frame_digest(cases.loc[tr, 'y']),
                                encoded_names=names, fit=fit, calibration=calibration,
                                prediction_sha256=digest_file(ppath), calibration_sha256=digest_file(cpath))
                    meta['fingerprint'] = json_digest(meta)
                    write_json_atomic(out / 'predictions' / f'{key}.meta.json', meta)
                    for r0, r1 in [('terminal_observed', 'horizon_witness'), ('trace_complete', 'horizon_witness')]:
                        a, b = f'p_cal_{r0}', f'p_cal_{r1}'
                        if a in pred and b in pred:
                            contrasts.append(dict(dataset=ds, fold=fold, horizon=horizon, family=family,
                                                  rule0=r0, rule1=r1,
                                                  **paired_brier(y, pred[a].to_numpy(), pred[b].to_numpy(), cases.loc[te, 'first_observed_at'])))
                    persist()
                    auc = ranking_metrics(y, native)['auroc']
                    print(key, 'PASS', 'AUC', None if auc is None else round(auc, 4), flush=True)
    persist()
    write_json_atomic(out / 'COMPLETE.json', dict(attempted_classifiers=attempted, failed_classifiers=failed, classifiers=sum(r['variant'] in ['raw', 'raw_margin'] for r in rows),
                                                 metric_rows=len(rows), contrasts=len(contrasts)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', default='outputs/incidentlens_robustness_v2')
    parser.add_argument('--protocol', default=str(PROTOCOL))
    args = parser.parse_args()
    protocol_path = Path(args.protocol).resolve()
    protocol = json.loads(protocol_path.read_text())
    base = ROOT / protocol['base_run']
    for name, sha in protocol['base_file_hashes'].items():
        assert digest_file(base / name) == sha, name
    base_manifest = json.loads((base / 'manifest.json').read_text())
    for group in ['horizon_sources']:
        for name, sha in base_manifest[group].items():
            assert digest_file(ROOT / name) == sha, name
    for name, sha in base_manifest['runtime']['source_hashes'].items():
        assert digest_file(ROOT / name) == sha, name
    manifest = dict(protocol=protocol, protocol_sha256=digest_file(protocol_path), protocol_path=str(protocol_path), runtime=h.runtime_signature(),
                    driver_path=str(Path(__file__).resolve().relative_to(ROOT)), driver_sha256=digest_file(__file__),
                    horizon_driver_path='scripts/incidentlens_horizon_v3.py', horizon_driver_sha256=digest_file(ROOT / 'scripts/incidentlens_horizon_v3.py'),
                    helper_sources={'scripts/incidentlens_validation_v2.py':digest_file(ROOT / 'scripts/incidentlens_validation_v2.py')},
                    engineering_test_path='tests/test_incidentlens_engineering_v2.py', engineering_test_sha256=digest_file(ROOT / 'tests/test_incidentlens_engineering_v2.py'),
                    paired_analysis_sha256=digest_file(ROOT / 'scripts/analyze_incidentlens_horizon.py'),
                    test_sha256=digest_file(ROOT / 'tests/test_incidentlens_robustness.py'))
    out = Path(args.out)
    ensure_manifest(out, manifest)
    if (out / 'STARTED.json').exists():
        raise ValueError('Immutable started run; choose a new output directory')
    (out / 'predictions').mkdir()
    write_json_atomic(out / 'STARTED.json', {'manifest_sha256': digest_file(out / 'manifest.json')})
    run(out, protocol, base_manifest)


if __name__ == '__main__':
    main()
