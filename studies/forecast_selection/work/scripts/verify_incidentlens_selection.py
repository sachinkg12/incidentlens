"""Independently reconstruct timing pools, fits, choices and saved metrics.

Does not import the selector or its fit helper. Prepared-phase checks never score
later outcomes; complete-phase checks run only after choices have been frozen.
"""
from pathlib import Path
import argparse
import hashlib
import json
import warnings

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from threadpoolctl import threadpool_limits

WORK = Path(__file__).resolve().parents[1]
SPACE = WORK.parent
BASELINE = SPACE / 'baseline'
ORDER = ['raw', 'terminal_observed', 'horizon_witness']


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def close(a, b):
    np.testing.assert_allclose(np.asarray(a, dtype=float), np.asarray(b, dtype=float),
                               rtol=1e-11, atol=1e-12)


def mask(c, cutoff, terminal=False):
    result = c.eligible & c.y.notna() & (c.deadline_at < cutoff) & (c.label_available_at < cutoff)
    if terminal:
        result &= c.first_terminal_at < cutoff
    return result


def z(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1-1e-6)
    return np.log(p / (1-p))


def verify(out, phase):
    plan = load(out / 'locked_protocol.json')
    assert sha(out / 'locked_protocol.json') == (out / 'locked_protocol.sha256').read_text().strip()
    assert sha(out / 'assignments.csv') == plan['assignments_sha256']
    for rel, digest in plan['inputs'].items():
        assert sha(BASELINE / rel) == digest
    for rel, digest in plan['implementation_sha256s'].items():
        assert sha(WORK / rel) == digest
    checkpoint = load(SPACE / 'records/baseline_hashes.json')
    assert sha(WORK / 'scripts/incidentlens_calibration_controls.py') == checkpoint['scripts/incidentlens_calibration_controls.py']
    prepared = out / 'prepared'
    locked = load(prepared / 'selection_lock.json')
    assert sha(prepared / 'selection_lock.json') == (prepared / 'selection_lock.sha256').read_text().strip()
    assert locked['protocol_sha256'] == sha(out / 'locked_protocol.json')
    for rel, digest in locked['files'].items():
        assert sha(prepared / rel) == digest
    assignments = pd.read_csv(out / 'assignments.csv', dtype={'incident_id': str})
    pools = pd.read_csv(prepared / 'calibration_cases.csv', dtype={'incident_id': str})
    if pools.empty:
        # The runner preserves a minimal header when no calibration row exists.
        # Supply empty row fields without accepting missing fields in nonempty data.
        pools = pools.reindex(columns=list(dict.fromkeys(
            [*pools.columns, 'incident_id', 'y', 'raw'])))
    validation = pd.read_csv(prepared / 'validation_metrics.csv')
    choices = {c['key']: c for c in locked['contexts']}
    checks = {'phase': phase, 'context_opportunities': len(plan['contexts']), 'verified_contexts': 0,
              'map_opportunities': 0, 'valid_maps': 0, 'failed_maps': 0,
              'C_labels_scored': phase == 'complete', 'selection_lock_sha256': sha(prepared / 'selection_lock.json')}
    if phase == 'complete':
        complete = load(out / 'COMPLETE.json')
        assert complete['protocol_sha256'] == sha(out / 'locked_protocol.json')
        assert complete['selection_lock_sha256'] == sha(prepared / 'selection_lock.json')
        for rel, digest in complete['evaluation_files'].items():
            assert sha(out / 'evaluation' / rel) == digest
        metrics = pd.read_csv(out / 'evaluation/metrics.csv')
        contrasts = pd.read_csv(out / 'evaluation/contrasts.csv')
        conclusions = pd.read_csv(out / 'evaluation/conclusions.csv')
        stage_cohorts = pd.read_csv(out / 'evaluation/stage_cohorts.csv')
    for context in plan['contexts']:
        key, dataset, horizon = context['key'], context['dataset'], context['horizon']
        item = choices[key]
        if context['status'] != 'ok' or context['base_status'] != 'ok':
            assert item['choice'] is None
            continue
        base = BASELINE / ('outputs/incidentlens_external_helpdesk_20261117' if dataset == 'external_helpdesk'
                           else 'outputs/incidentlens_horizon_20261117')
        cases = pd.read_csv(base / f'{dataset}_h{horizon}_cases.csv.gz', dtype={'incident_id': str}).set_index('incident_id')
        for col in ('first_observed_at', 'decision_at', 'deadline_at', 'label_available_at', 'first_terminal_at', 'last_record_at'):
            cases[col] = pd.to_datetime(cases[col], format='mixed')
        eligible = cases[cases.eligible & (cases.first_observed_at >= pd.Timestamp(context['start']))
                         & (cases.first_observed_at < pd.Timestamp(context['original_stop']))].sort_values('first_observed_at', kind='stable')
        b1 = eligible.first_observed_at.iloc[len(eligible)//3]
        b2 = eligible.first_observed_at.iloc[2*len(eligible)//3]
        assert str(b1) == context['fit_cutoff'] and str(b2) == context['selection_cutoff']
        a = assignments[assignments.key.eq(key)].set_index('incident_id')
        assert set(a.index) == set(eligible.index)
        expected_stage = np.where(eligible.first_observed_at < b1, 'A', np.where(eligible.first_observed_at < b2, 'B', 'C'))
        assert np.array_equal(a.loc[eligible.index, 'stage'], expected_stage)
        source = BASELINE / plan['config']['calendar_run'] / 'predictions'
        metadata = load(source / f'{key}.meta.json')
        assert set(a.index).isdisjoint(metadata['train_ids'])
        assert pd.Timestamp(metadata['train_cut']) < pd.Timestamp(context['start']) < b1 < b2
        raw = pd.read_csv(source / f'{key}.csv.gz', usecols=['incident_id', 'raw'], dtype={'incident_id': str}).set_index('incident_id').raw
        models = item['models']
        fits = {}
        for rule in ORDER[1:]:
            ca = cases.loc[a.index[a.stage.eq('A')]]
            fit = ca.loc[mask(ca, b1, terminal=rule == 'terminal_observed')]
            saved = pools[pools.key.eq(key) & pools.rule.eq(rule)].set_index('incident_id')
            assert fit.index.tolist() == saved.index.tolist()
            close(fit.y, saved.y)
            close(raw.loc[fit.index], saved.raw)
            model = models[rule]
            assert len(fit) == model['n_cal'] and int(fit.y.sum()) == model['positive_cal']
            checks['map_opportunities'] += 1
            if len(fit) < 30 or fit.y.nunique() < 2:
                assert model['status'] == 'insufficient_calibration_support'
                checks['failed_maps'] += 1
                continue
            with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=1):
                warnings.simplefilter('always', ConvergenceWarning)
                refit = LogisticRegression(C=1, max_iter=2000).fit(z(raw.loc[fit.index])[:, None], fit.y.to_numpy(int))
            expected_status = ('calibration_nonconverged' if any(issubclass(w.category, ConvergenceWarning) for w in caught)
                               else 'nonpositive_calibration_slope' if refit.coef_[0, 0] <= 0 else 'ok')
            assert model['status'] == expected_status
            close([model['slope'], model['intercept']], [refit.coef_[0, 0], refit.intercept_[0]])
            if expected_status == 'ok':
                fits[rule] = refit
                checks['valid_maps'] += 1
            else:
                checks['failed_maps'] += 1
        vb = cases.loc[a.index[a.stage.eq('B')]]
        vb = vb.loc[mask(vb, b2)]
        saved = pd.read_csv(prepared / f'{key}_B_available.csv.gz', dtype={'incident_id': str}).set_index('incident_id')
        assert saved.index.tolist() == vb.index.tolist()
        close(saved.y, vb.y)
        probabilities = {'raw': raw.loc[vb.index].to_numpy(float)}
        for rule, fitted in fits.items():
            probabilities[rule] = fitted.predict_proba(z(probabilities['raw'])[:, None])[:, 1] if len(vb) else np.empty(0)
        losses = {}
        for method, p in probabilities.items():
            close(saved[method], p)
            if len(vb):
                losses[method] = float(np.mean((p-vb.y.to_numpy())**2))
                recorded = validation[validation.key.eq(key) & validation.method.eq(method)]
                assert len(recorded) == 1
                close(losses[method], recorded.brier.iloc[0])
        if len(probabilities) == 1:
            choice, reason = 'raw', 'raw_fallback_no_valid_map'
        elif len(vb) < plan['config']['min_validation_cases']:
            choice, reason = 'raw', 'raw_fallback_insufficient_validation'
        else:
            choice = min((m for m in ORDER if m in losses), key=lambda m: losses[m])
            reason = 'raw_selected_by_validation' if choice == 'raw' else 'calibration_selected_by_validation'
        assert item['choice'] == choice and item['status'] == reason and item['validation_n'] == len(vb)
        cids = a.index[a.stage.eq('C') & a.index.isin(raw.index)]
        forecasts = pd.read_csv(prepared / f'{key}_C_forecasts.csv.gz', dtype={'incident_id': str}).set_index('incident_id')
        assert forecasts.index.tolist() == cids.tolist() and 'y' not in forecasts
        close(forecasts.raw, raw.loc[cids])
        for rule, fitted in fits.items():
            predicted = (fitted.predict_proba(z(raw.loc[cids])[:, None])[:, 1]
                         if len(cids) else np.empty(0, dtype=float))
            close(forecasts[rule], predicted)
        close(forecasts.selected, forecasts[choice])
        if phase == 'complete':
            labelled = pd.read_csv(out / 'evaluation' / f'{key}_C_labelled.csv.gz', dtype={'incident_id': str}).set_index('incident_id')
            assert labelled.index.tolist() == cids.tolist()
            y = cases.loc[cids, 'y'].to_numpy(int)
            close(labelled.y, y)
            for method in forecasts:
                row = metrics[metrics.key.eq(key) & metrics.method.eq(method)].iloc[0]
                assert row.n == len(y)
                close(labelled[method], forecasts[method])
                if len(y):
                    close(row.brier, np.mean((forecasts[method].to_numpy()-y)**2))
                    close(row.logloss, log_loss(y, forecasts[method], labels=[0, 1]))
                    if len(np.unique(y)) == 2:
                        close(row.auroc, roc_auc_score(y, forecasts[method]))
                    else:
                        assert pd.isna(row.auroc)
                else:
                    assert all(pd.isna(row[name]) for name in
                               ('brier', 'logloss', 'auroc', 'positive_fraction', 'mean_probability'))
            for _, row in contrasts[contrasts.key.eq(key)].iterrows():
                delta = (forecasts[row.method].to_numpy()-y)**2 - (forecasts[row.reference].to_numpy()-y)**2
                unknown = int(cases.loc[a.index[a.stage.eq('C')], 'y'].isna().sum())
                if not len(y):
                    assert pd.isna(row.delta_brier)
                    if row.method == 'selected' and choice == row.reference:
                        close([row.unknown_bound_low, row.unknown_bound_high], [0., 0.])
                    else:
                        assert pd.isna(row.unknown_bound_low) and pd.isna(row.unknown_bound_high)
                    assert row.weeks == 0 and row.interval_status == 'no_known_evaluation_outcomes'
                    assert pd.isna(row.low) and pd.isna(row.high)
                    continue
                close(row.delta_brier, delta.mean())
                bound = [0., 0.] if row.method == 'selected' and choice == row.reference else [(delta.sum()-unknown)/(len(y)+unknown), (delta.sum()+unknown)/(len(y)+unknown)]
                close([row.unknown_bound_low, row.unknown_bound_high], bound)
                week = cases.loc[cids, 'first_observed_at'].dt.to_period('W-SUN').astype(str)
                grouped = pd.DataFrame({'week': week.to_numpy(), 'delta': delta}).groupby('week').delta.agg(['sum', 'count'])
                assert row.weeks == len(grouped)
                if len(grouped) < plan['config']['uncertainty']['min_occupied_weeks']:
                    assert row.interval_status == 'too_few_calendar_weeks' and pd.isna(row.low) and pd.isna(row.high)
                else:
                    number = plan['contexts'].index(context)
                    rng = np.random.default_rng(plan['config']['uncertainty']['seed'] + number)
                    sampled = rng.integers(0, len(grouped), size=(plan['config']['uncertainty']['bootstrap_replicates'], len(grouped)))
                    means = grouped['sum'].to_numpy()[sampled].sum(axis=1) / grouped['count'].to_numpy()[sampled].sum(axis=1)
                    tail = (1-plan['config']['uncertainty']['interval'])/2
                    close([row.low, row.high], np.quantile(means, [tail, 1-tail]))
            for stage in ('A', 'B', 'C'):
                sub = cases.loc[a.index[a.stage.eq(stage)]]
                row = stage_cohorts[stage_cohorts.key.eq(key) & stage_cohorts.stage.eq(stage)].iloc[0]
                assert row.eligible_n == len(sub) and row.final_unknown_n == int(sub.y.isna().sum())
                assert row.final_known_n == row.saved_score_n == int(sub.index.isin(raw.index).sum())
                assert row.unknown_deadline_after_source_end_n + row.unknown_deadline_at_or_before_source_end_n == row.final_unknown_n
        checks['verified_contexts'] += 1
    if phase == 'complete':
        usable = conclusions[conclusions.status.eq('ok')]
        summary = complete['summary']
        assert len(usable) == summary['usable_C_contexts']
        for name, category in [('selector_wins_vs_raw', 'win'), ('selector_ties_vs_raw', 'tie'), ('selector_losses_vs_raw', 'loss')]:
            assert summary[name] == (int(usable.comparison_vs_raw.eq(category).sum()) if len(usable) else 0)
    checks['status'] = 'PASS'
    return checks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--phase', choices=['prepared', 'complete'], required=True)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    report = args.report.resolve()
    if SPACE.resolve() not in report.parents or BASELINE.resolve() in report.parents:
        raise ValueError('Verifier report must remain in the experiment workspace')
    if report.exists():
        raise FileExistsError('Refusing to overwrite verification report')
    result = verify(args.out, args.phase)
    result['verifier_sha256'] = sha(Path(__file__))
    report.write_text(json.dumps(result, indent=2, sort_keys=True)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
