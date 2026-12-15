"""Exact artifact coverage contracts, usable against immutable legacy runs."""
from pathlib import Path
import json
import pandas as pd

RULES = ['trace_complete', 'terminal_observed', 'horizon_witness']


def exact_rows(frame, columns, expected, context):
    if not set(columns) <= set(frame.columns):
        raise ValueError(f'{context}: missing schema columns')
    actual = list(frame[columns].itertuples(index=False, name=None))
    if len(actual) != len(set(actual)):
        raise ValueError(f'{context}: duplicate rows')
    missing, extra = set(expected) - set(actual), set(actual) - set(expected)
    if missing or extra:
        raise ValueError(f'{context}: missing={sorted(missing, key=str)[:4]} extra={sorted(extra, key=str)[:4]}')


def core_grid(run, manifest, metrics, cohorts, reviews, complete):
    run = Path(run); protocol = manifest['protocol']
    expected_metrics, expected_cohorts, expected_reviews = [], [], []
    successes = 0
    for ds in manifest['configs']:
        for horizon in protocol['horizons_hours']:
            for spec in protocol['folds']:
                fold = f"f{int(100 * spec['train_fraction'])}"
                scenarios = [('fraction', .1)] if fold != 'f70' else [('fraction', x) for x in [.05, .1, .2]] + [('slots', x) for x in [1, 2, 5]]
                contexts = [('baseline', policy) for policy in ['oldest_first', 'random_seeded']]
                for rule in RULES:
                    expected_cohorts.append((ds, fold, horizon, rule))
                    for policy in protocol['features']:
                        key = f'{ds}_{fold}_h{horizon}_{rule}_{policy}'
                        meta_path = run / 'predictions' / f'{key}.meta.json'
                        if meta_path.exists():
                            meta = json.loads(meta_path.read_text()); successes += 1
                            context = (key, ds, fold, horizon, rule, policy)
                            expected_metrics.extend([(*context, 'raw', 'ok'), (*context, 'training_prior', 'ok')])
                            expected_metrics.extend((*context, 'cal_' + cr, meta['calibration'][cr]['status']) for cr in RULES)
                            contexts.append((rule, policy))
                        else:
                            expected_metrics.append((key, ds, fold, horizon, rule, policy, 'raw', 'insufficient_support'))
                for rule, policy in contexts:
                    expected_reviews.extend((ds, fold, horizon, rule, policy, mode, float(budget)) for mode, budget in scenarios)
    exact_rows(metrics, ['key', 'dataset', 'fold', 'horizon', 'train_rule', 'policy', 'variant', 'status'], expected_metrics, 'core metric grid')
    exact_rows(cohorts, ['dataset', 'fold', 'horizon', 'rule'], expected_cohorts, 'core cohort grid')
    exact_rows(reviews, ['dataset', 'fold', 'horizon', 'train_rule', 'policy', 'mode', 'budget'], expected_reviews, 'core review grid')
    if (complete['classifiers'], complete['metric_rows'], complete['review_rows']) != (successes, len(metrics), len(reviews)):
        raise ValueError('Core COMPLETE counts disagree with the exact artifact grid')
    return successes


def robustness_grid(run, protocol, metrics, contrasts, complete):
    run = Path(run); expected_metrics, expected_contrasts = [], []
    successes = failures = 0
    for ds in protocol['datasets']:
        for horizon in protocol['horizons']:
            for fold in protocol['folds']:
                for family in protocol['models']:
                    key = f'{ds}_{fold}_h{horizon}_{family}'
                    meta_path = run / 'predictions' / f'{key}.meta.json'
                    failed_path = run / 'predictions' / f'{key}.failed.json'
                    if meta_path.exists() == failed_path.exists():
                        raise ValueError(f'{key}: require exactly one success or failure sidecar')
                    if failed_path.exists():
                        failure = json.loads(failed_path.read_text())
                        fit = failure.get('fit', failure)
                        if fit['status'] != 'nonconverged':
                            raise ValueError(f'{key}: unsupported failure status')
                        expected_metrics.append((key, ds, fold, horizon, family, 'fit_failed', fit['status'])); failures += 1
                        if any((run / 'predictions' / f'{key}{suffix}').exists() for suffix in ['.csv.gz', '_calibration.csv.gz']):
                            raise ValueError(f'{key}: failed fit has success predictions')
                        continue
                    meta = json.loads(meta_path.read_text()); successes += 1
                    raw = 'raw_margin' if family == 'linear_svm' else 'raw'
                    context = (key, ds, fold, horizon, family)
                    expected_metrics.extend([(*context, raw, 'ok'), (*context, 'training_prior', 'ok')])
                    expected_metrics.extend((*context, 'cal_' + rule, meta['calibration'][rule]['status']) for rule in RULES)
                    for r0 in ['terminal_observed', 'trace_complete']:
                        if all(meta['calibration'][r]['status'] == 'ok' for r in [r0, 'horizon_witness']):
                            expected_contrasts.append((ds, fold, horizon, family, r0, 'horizon_witness'))
    exact_rows(metrics, ['key', 'dataset', 'fold', 'horizon', 'family', 'variant', 'status'], expected_metrics, 'robustness metric grid')
    exact_rows(contrasts, ['dataset', 'fold', 'horizon', 'family', 'rule0', 'rule1'], expected_contrasts, 'robustness contrast grid')
    attempted = successes + failures
    if attempted != protocol['n_classifiers']:
        raise ValueError('Protocol classifier count disagrees with requested grid')
    if (complete['classifiers'], complete['metric_rows'], complete['contrasts']) != (successes, len(metrics), len(contrasts)):
        raise ValueError('Robustness COMPLETE counts disagree with the exact artifact grid')
    if failures or 'attempted_classifiers' in complete or 'failed_classifiers' in complete:
        if (complete.get('attempted_classifiers'), complete.get('failed_classifiers')) != (attempted, failures):
            raise ValueError('Robustness COMPLETE attempt/failure counts disagree')
    return dict(attempted_classifiers=attempted, failed_classifiers=failures)
