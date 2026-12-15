"""Cutoff-available-reference prior correction on frozen boosting forecasts."""
from __future__ import annotations

import argparse
import itertools
import json
import platform
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import scipy
from scipy.special import expit, logit
from scipy.stats import ks_2samp
import sklearn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import incidentlens_calibration_controls as original

CONFIG = ROOT / 'configs/incidentlens_prior_shift_20261118.json'
GOOD = {'ok', 'ok_boundary'}
CORRECTED = ['terminal_corrected_em', 'terminal_corrected_known_reference_prior',
             'terminal_corrected_oracle_test_prior']


def runtime():
    return dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                scipy=scipy.__version__, sklearn=sklearn.__version__)


def correction(q, source_prior, target_prior, epsilon=1e-6):
    q = np.asarray(q, dtype=float)
    if q.ndim != 1 or not np.isfinite(q).all() or np.any((q < 0) | (q > 1)):
        raise ValueError('Forecasts must be finite one-dimensional probabilities')
    if not 0 < source_prior < 1 or not 0 <= target_prior <= 1:
        raise ValueError('Source prior must be interior; target prior must be a probability')
    target = float(np.clip(target_prior, epsilon, 1-epsilon))
    return expit(logit(np.clip(q, epsilon, 1-epsilon)) + logit(target) - logit(source_prior))


def estimate_prior(q, source_prior, settings):
    """Only reference probabilities enter EM; no reference or test labels accepted."""
    q = np.asarray(q, dtype=float)
    epsilon = settings['epsilon']
    result = dict(status=None, n_reference=len(q), source_prior=float(source_prior),
                  estimated_prior=None, iterations=0, objective=None, objective_change=None,
                  fixed_point_residual=None, boundary=False)
    if not len(q):
        return dict(result, status='empty_reference')
    correction(q, source_prior, source_prior, epsilon)  # Input validation.
    q = np.clip(q, epsilon, 1-epsilon)
    pos, neg = q/source_prior, (1-q)/(1-source_prior)
    if np.max(np.abs(pos-neg)) <= settings['flat_tolerance']:
        return dict(result, status='unidentifiable_reference')
    prior = source_prior
    objective = lambda pi: float(np.log(pi*pos + (1-pi)*neg).mean())
    initial = objective(prior)
    last = initial
    for iteration in range(1, settings['max_iterations']+1):
        posterior = prior*pos/(prior*pos + (1-prior)*neg)
        update = float(np.clip(posterior.mean(), epsilon, 1-epsilon))
        current = objective(update)
        if current < last - 1e-12:
            return dict(result, status='objective_decreased', iterations=iteration)
        if abs(update-prior) <= settings['tolerance']:
            residual = abs(float(np.clip((update*pos/(update*pos+(1-update)*neg)).mean(),
                                        epsilon, 1-epsilon))-update)
            boundary = update <= epsilon+settings['tolerance'] or update >= 1-epsilon-settings['tolerance']
            return dict(result, status='ok_boundary' if boundary else 'ok',
                        estimated_prior=update, iterations=iteration, objective=current,
                        objective_change=current-initial, fixed_point_residual=residual, boundary=boundary)
        prior, last = update, current
    return dict(result, status='em_nonconverged', iterations=settings['max_iterations'],
                objective=last, objective_change=last-initial)


def validate_setting(pred, cal, meta, cases):
    if not pred.index.is_unique:
        raise ValueError('Duplicate test case identities')
    cutoff = pd.Timestamp(meta['calibration_end'])
    for rule in ['terminal_observed', 'horizon_witness']:
        pool = cal[cal.rule.eq(rule)]
        if not pool.incident_id.is_unique:
            raise ValueError('Duplicate calibration identities within rule')
        assert list(pool.incident_id) == meta['calibration'][rule]['ids']
        records = cases.loc[pool.incident_id]
        assert records.eligible.all()
        assert records.first_observed_at.ge(pd.Timestamp(meta['train_cut'])).all()
        assert records.deadline_at.lt(cutoff).all() and records.label_available_at.lt(cutoff).all()
        assert np.array_equal(pool.y.to_numpy(int), records.y.to_numpy(int))
        if len(pool):
            assert np.isfinite(pool.p).all() and pool.p.between(0, 1).all()
    assert set(cal[cal.rule.eq('terminal_observed')].incident_id).issubset(
        set(cal[cal.rule.eq('horizon_witness')].incident_id))
    assert np.array_equal(pred.y.to_numpy(int), cases.loc[pred.index].y.to_numpy(int))


def process(pred, cal, meta, cases, settings):
    validate_setting(pred, cal, meta, cases)
    source = cal[cal.rule.eq('terminal_observed')].copy()
    reference = cal[cal.rule.eq('horizon_witness')].copy()
    sm, wm = meta['calibration']['terminal_observed'], meta['calibration']['horizon_witness']
    source_prior = float(source.y.mean()) if len(source) else None
    record = dict(source_status=sm['status'], witness_status=wm['status'], n_source=len(source),
                  source_positives=int(source.y.sum()), n_reference=len(reference),
                  source_prior=source_prior, known_reference_prior=float(reference.y.mean()) if len(reference) else None,
                  oracle_test_prior=float(pred.y.mean()), source_slope=sm.get('slope'),
                  source_intercept=sm.get('intercept'), witness_slope=wm.get('slope'),
                  witness_intercept=wm.get('intercept'))
    probabilities = {'raw': pred.p.to_numpy(float)}
    statuses = dict(raw='ok', terminal=sm['status'], witness=wm['status'])
    test = pd.DataFrame(dict(incident_id=pred.index, y=pred.y.to_numpy(int), raw=probabilities['raw']))
    for rule, variant in [('terminal_observed', 'terminal'), ('horizon_witness', 'witness')]:
        if meta['calibration'][rule]['status'] == 'ok':
            probabilities[variant] = pred[f'p_cal_{rule}'].to_numpy(float)
            m = meta['calibration'][rule]
            rebuilt = expit(m['slope']*original.input_z(pred.p.to_numpy(float)) + m['intercept'])
            np.testing.assert_allclose(probabilities[variant], rebuilt, rtol=2e-13, atol=2e-14)
            test[variant] = probabilities[variant]
    reference = reference[['incident_id', 'y', 'p']].rename(columns={'p': 'raw', 'y': 'diagnostic_y'})
    reference['in_terminal'] = reference.incident_id.isin(source.incident_id)
    if sm['status'] == 'ok':
        reference['terminal_probability'] = expit(sm['slope']*original.input_z(reference.raw.to_numpy(float)) + sm['intercept'])
        source_q = expit(sm['slope']*original.input_z(source.p.to_numpy(float)) + sm['intercept'])
        record['source_map_mean_calibration_residual'] = float(source_q.mean()-source_prior)
        estimated = estimate_prior(reference.terminal_probability.to_numpy(float), source_prior, settings)
        for name, target, status in [
            ('terminal_corrected_em', estimated['estimated_prior'], estimated['status']),
            ('terminal_corrected_known_reference_prior', record['known_reference_prior'], 'ok'),
            ('terminal_corrected_oracle_test_prior', record['oracle_test_prior'], 'ok')]:
            statuses[name] = status
            if status in GOOD:
                probabilities[name] = correction(probabilities['terminal'], source_prior, target, settings['epsilon'])
                test[name] = probabilities[name]
    else:
        estimated = dict(status='source_map_'+sm['status'], n_reference=len(reference), source_prior=source_prior,
                         estimated_prior=None, iterations=0, objective=None, objective_change=None,
                         fixed_point_residual=None, boundary=False)
        statuses.update({name: estimated['status'] for name in CORRECTED})
    record.update({f'em_{k}': v for k, v in estimated.items()})
    diagnostics = []
    for label in [0, 1]:
        a = source.loc[source.y.eq(label), 'p'].to_numpy(float)
        b = reference.loc[reference.diagnostic_y.eq(label), 'raw'].to_numpy(float)
        diagnostics.append(dict(label=label, n_terminal=len(a), n_reference=len(b),
                                status='ok' if len(a) and len(b) else 'empty_class',
                                ks_distance=float(ks_2samp(a, b).statistic) if len(a) and len(b) else None))
    return record, statuses, probabilities, test, reference, diagnostics


def input_files(dataset, fold, horizon):
    base, run, key, _ = original.source_paths(dataset, 'gb', fold, horizon)
    return [run/'predictions'/f'{key}{suffix}' for suffix in ['.csv.gz', '_calibration.csv.gz', '.meta.json']] + [base/f'{dataset}_h{horizon}_cases.csv.gz']


def run(out, protocol):
    rows, contrasts, contexts, checks, hashes = [], [], [], [], {}
    (out/'predictions').mkdir()
    (out/'references').mkdir()
    for ds, horizon, fold in itertools.product(protocol['datasets'], protocol['horizons'], protocol['folds']):
        key = f'{ds}_{fold}_h{horizon}'
        common = dict(dataset=ds, horizon=horizon, fold=fold, key=key)
        pred, cal, meta, _, cases = original.load_setting(ds, 'gb', fold, horizon)
        record, statuses, probabilities, test, reference, diagnostics = process(pred, cal, meta, cases, protocol['em'])
        contexts.append(dict(**common, **record))
        test.to_csv(out/'predictions'/f'{key}.csv.gz', index=False)
        reference.to_csv(out/'references'/f'{key}.csv.gz', index=False)
        for variant in protocol['variants']:
            row = dict(**common, variant=variant, status=statuses[variant], n_test=len(pred))
            if variant in probabilities:
                row.update(original.metrics(pred.y.to_numpy(int), probabilities[variant]))
            rows.append(row)
        for variant in ['raw', *CORRECTED]:
            for reference_name in ['terminal', 'witness']:
                row = dict(**common, variant=variant, reference=reference_name, n_test=len(pred),
                           status='ok' if variant in probabilities and reference_name in probabilities else 'unsupported',
                           variant_status=statuses[variant], reference_status=statuses[reference_name], delta_brier=None)
                if row['status'] == 'ok':
                    y = pred.y.to_numpy(int)
                    row['delta_brier'] = float(np.mean((probabilities[variant]-y)**2-(probabilities[reference_name]-y)**2))
                contrasts.append(row)
        checks.extend(dict(**common, **item) for item in diagnostics)
        for file in input_files(ds, fold, horizon):
            hashes[str(file.relative_to(ROOT))] = original.digest(file)
    for name, values in [('metrics', rows), ('contrasts', contrasts), ('contexts', contexts), ('conditional_score_checks', checks)]:
        pd.DataFrame(values).to_csv(out/f'{name}.csv', index=False)
    assert len(contexts) == protocol['expected_contexts']
    assert len(rows) == protocol['expected_metric_rows'] and len(contrasts) == protocol['expected_contrast_rows']
    return hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--protocol', default=CONFIG, type=Path)
    args = parser.parse_args()
    protocol_path, out = args.protocol.resolve(), args.out.resolve()
    assert not out.exists(), 'Never overwrite a started result directory'
    protocol = json.loads(protocol_path.read_text())
    out.mkdir(parents=True)
    sources = [Path(__file__), ROOT/'scripts/verify_incidentlens_prior_shift.py',
               ROOT/'scripts/incidentlens_calibration_controls.py', ROOT/'tests/test_incidentlens_prior_shift.py', protocol_path]
    relative = lambda p: str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)
    manifest = dict(protocol=protocol, protocol_path=relative(protocol_path),
                    protocol_sha256=original.digest(protocol_path), runtime=runtime(),
                    source_hashes={relative(p): original.digest(p) for p in sources})
    (out/'frozen_sources').mkdir()
    for p in sources:
        (out/'frozen_sources'/p.name).write_bytes(p.read_bytes())
    original.write_json(out/'manifest.json', manifest)
    original.write_json(out/'STARTED.json', dict(manifest_sha256=original.digest(out/'manifest.json')))
    inputs = run(out, protocol)
    original.write_json(out/'input_hashes.json', inputs)
    original.write_json(out/'result_hashes.json', {str(p.relative_to(out)): original.digest(p) for p in sorted(out.rglob('*')) if p.is_file()})
    original.write_json(out/'COMPLETE.json', dict(contexts=protocol['expected_contexts'],
                        metric_rows=protocol['expected_metric_rows'], contrast_rows=protocol['expected_contrast_rows'],
                        classifier_fits=0, result_hashes_sha256=original.digest(out/'result_hashes.json')))
    print('Prior-correction study complete:', protocol['expected_contexts'], 'fixed-score contexts')


if __name__ == '__main__':
    main()
