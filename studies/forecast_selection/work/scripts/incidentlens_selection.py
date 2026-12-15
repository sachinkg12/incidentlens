"""Retrospective selection of fixed calibration maps using earlier available labels.

The plan/prepare/evaluate phases are separate. Preparation never scores C labels;
evaluation verifies the stored selection before joining C outcomes.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, log_loss

WORK = Path(__file__).resolve().parents[1]
SPACE = WORK.parent
BASELINE = SPACE / 'baseline'
sys.path[:0] = [str(WORK / 'scripts'), str(WORK / 'src'), str(WORK.parents[2] / 'src'), str(WORK.parents[2] / 'scripts')]
from incidentlens_calibration_controls import fit_map, input_z, probabilities

CANDIDATES = ('raw', 'terminal_observed', 'horizon_witness')
TIME_COLUMNS = ('first_observed_at', 'decision_at', 'deadline_at',
                'first_terminal_at', 'last_record_at', 'label_available_at')


def runtime_signature():
    return {'python': sys.version, 'executable': Path(sys.executable).name,
            'packages': {name: importlib.metadata.version(name) for name in
                         ('numpy', 'pandas', 'scipy', 'scikit-learn', 'threadpoolctl')}}


def records_frame(rows, columns):
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=columns)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, sort_keys=True, indent=2,
                                    allow_nan=False) + '\n')


def read_json(path):
    return json.loads(Path(path).read_text())


def safe_output(path):
    path = Path(path).resolve()
    if path == BASELINE.resolve() or BASELINE.resolve() in path.parents:
        raise ValueError('Baseline is read-only')
    if SPACE.resolve() not in path.parents:
        raise ValueError('All outputs must be within the separate workspace')
    return path


def read_cases(path):
    cases = pd.read_csv(path, dtype={'incident_id': str}).set_index('incident_id')
    if not cases.index.is_unique:
        raise ValueError('Duplicate case IDs')
    for col in TIME_COLUMNS:
        cases[col] = pd.to_datetime(cases[col], format='mixed')
    if cases.eligible.dtype != bool:
        raise ValueError('Expected explicit Boolean eligibility')
    if not cases.y.dropna().isin([0, 1]).all():
        raise ValueError('Nonbinary outcome')
    return cases


def arrival_partition(arrivals, start, stop):
    """No outcome/evidence columns accepted or needed to define thirds."""
    start, stop = pd.Timestamp(start), pd.Timestamp(stop)
    ids = arrivals.loc[arrivals.eligible & arrivals.first_observed_at.ge(start)
                       & arrivals.first_observed_at.lt(stop)].sort_values(
                           'first_observed_at', kind='stable')
    if len(ids) < 3:
        raise ValueError('Fewer than three eligible arrivals')
    b1 = ids.first_observed_at.iloc[len(ids) // 3]
    b2 = ids.first_observed_at.iloc[(2 * len(ids)) // 3]
    if not start < b1 < b2:
        raise ValueError('Tied arrival times prevent three nonempty periods')
    assigned = pd.Series('C', index=ids.index, name='stage')
    assigned.loc[ids.first_observed_at.lt(b2)] = 'B'
    assigned.loc[ids.first_observed_at.lt(b1)] = 'A'
    if set(assigned) != {'A', 'B', 'C'}:
        raise ValueError('Empty period')
    return assigned, b1, b2


def available(cases, ids, cutoff, rule):
    cutoff = pd.Timestamp(cutoff)
    c = cases.loc[ids]
    mask = (c.eligible & c.y.notna() & c.deadline_at.lt(cutoff)
            & c.label_available_at.lt(cutoff))
    if rule == 'terminal_observed':
        mask &= c.first_terminal_at.lt(cutoff)
    elif rule != 'horizon_witness':
        raise ValueError(rule)
    return c.index[mask]


def choose(validation, candidate_p, min_cases=30):
    """Only pre-cutoff validation labels enter this function; C is not an input."""
    if 'raw' not in candidate_p:
        return {'choice': None, 'status': 'base_model_unavailable', 'metrics': {}}
    if not set(candidate_p).issubset(CANDIDATES):
        raise ValueError('Unexpected candidate')
    n = len(validation)
    for p in candidate_p.values():
        if len(p) != n or not np.isfinite(p).all() or not ((p >= 0) & (p <= 1)).all():
            raise ValueError('Invalid or misaligned validation probability')
    scores = {name: float(np.mean((candidate_p[name] - validation) ** 2))
              for name in CANDIDATES if name in candidate_p} if n else {}
    if len(candidate_p) == 1:
        choice, status = 'raw', 'raw_fallback_no_valid_map'
    elif n < min_cases:
        choice, status = 'raw', 'raw_fallback_insufficient_validation'
    else:
        choice = min((name for name in CANDIDATES if name in scores),
                     key=lambda name: scores[name])
        status = 'raw_selected_by_validation' if choice == 'raw' else 'calibration_selected_by_validation'
    return {'choice': choice, 'status': status, 'metrics': scores}


def week_description(first):
    counts = first.dt.to_period('W-SUN').value_counts()
    return {'occupied_weeks': len(counts),
            'largest_week_fraction': float(counts.max() / counts.sum()) if len(counts) else None,
            'effective_weeks': float(counts.sum() ** 2 / np.square(counts).sum()) if len(counts) else None}


def known_metrics(y, p):
    if not len(y):
        return {'n': 0, 'brier': None, 'logloss': None, 'auroc': None,
                'positive_fraction': None, 'mean_probability': None}
    return {'n': len(y), 'brier': float(np.mean((p - y) ** 2)),
            'logloss': float(log_loss(y, p, labels=[0, 1])),
            'auroc': float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None,
            'positive_fraction': float(np.mean(y)), 'mean_probability': float(np.mean(p))}


def difference_bounds(n, unknown, delta):
    if n + unknown == 0 or delta is None:
        return [None, None]
    return [(n * delta - unknown) / (n + unknown),
            (n * delta + unknown) / (n + unknown)]


def conditional_interval(first, differences, config, seed):
    if not len(differences):
        return {'interval_status': 'no_known_evaluation_outcomes', 'low': None, 'high': None, 'weeks': 0}
    data = pd.DataFrame({'week': first.dt.to_period('W-SUN').astype(str).to_numpy(),
                         'difference': differences})
    groups = data.groupby('week').difference.agg(['sum', 'count'])
    n = len(groups)
    if n < config['min_occupied_weeks']:
        return {'interval_status': 'too_few_calendar_weeks', 'low': None, 'high': None, 'weeks': n}
    rng = np.random.default_rng(seed)
    sampled = rng.integers(0, n, size=(config['bootstrap_replicates'], n))
    means = groups['sum'].to_numpy()[sampled].sum(axis=1) / groups['count'].to_numpy()[sampled].sum(axis=1)
    alpha = (1 - config['interval']) / 2
    low, high = np.quantile(means, [alpha, 1 - alpha])
    return {'interval_status': 'conditional_week_resampling', 'low': float(low),
            'high': float(high), 'weeks': n}


def source_files(config, dataset, horizon):
    key = f'{dataset}_{config["fold"]}_h{horizon}'
    run = BASELINE / config['calendar_run']
    base = BASELINE / ('outputs/incidentlens_external_helpdesk_20261117' if dataset == 'external_helpdesk'
                       else 'outputs/incidentlens_horizon_20261117')
    return key, {'cases': base / f'{dataset}_h{horizon}_cases.csv.gz',
                 'predictions': run / 'predictions' / f'{key}.csv.gz',
                 'metadata': run / 'predictions' / f'{key}.meta.json'}


def verify_inputs(plan):
    for rel, expected in plan['inputs'].items():
        p = BASELINE / rel
        if digest(p) != expected:
            raise ValueError(f'Frozen input changed: {rel}')


def plan_phase(config_path, out):
    out = safe_output(out)
    out.mkdir(parents=True, exist_ok=False)
    config = read_json(config_path)
    if tuple(config['candidates_in_tie_order']) != CANDIDATES:
        raise ValueError('Candidate order differs from implementation')
    if config['calibrator'] != {'recipe': 'refit_c1', 'C': 1, 'max_iter': 2000, 'min_cases': 30,
                                'clip': 1e-6, 'require_both_classes': True,
                                'require_positive_slope': True, 'reject_convergence_warning': True}:
        raise ValueError('Calibrator settings do not match the preserved fit implementation')
    locked = {'config': config, 'config_sha256': digest(config_path), 'inputs': {}, 'contexts': []}
    locked['implementation_sha256s'] = {str(p.relative_to(WORK)): digest(p) for p in
        [WORK / 'scripts/incidentlens_selection.py', WORK / 'scripts/incidentlens_calibration_controls.py',
         WORK / 'tests/test_incidentlens_selection.py']}
    locked['runtime'] = runtime_signature()
    assignments = []
    for dataset in config['datasets']:
        for horizon in config['horizons']:
            key, files = source_files(config, dataset, horizon)
            for p in files.values():
                locked['inputs'][str(p.relative_to(BASELINE))] = digest(p)
            cases = read_cases(files['cases'])
            meta = read_json(files['metadata'])
            context = {'key': key, 'dataset': dataset, 'horizon': horizon,
                       'base_status': meta['status'], 'train_cut': meta['train_cut'],
                       'start': meta['test_start'], 'original_stop': meta['test_stop'],
                       'source_last_record': str(cases.last_record_at.max())}
            try:
                stages, b1, b2 = arrival_partition(cases[['eligible', 'first_observed_at']],
                                                    meta['test_start'], meta['test_stop'])
            except ValueError as exc:
                context.update(status='unsupported_partition', partition_failure=str(exc))
                locked['contexts'].append(context)
                continue
            context.update(status='ok', fit_cutoff=str(b1), selection_cutoff=str(b2),
                           last_eligible_arrival=str(cases.loc[stages.index, 'first_observed_at'].max()),
                           n_A=int(stages.eq('A').sum()), n_B=int(stages.eq('B').sum()), n_C=int(stages.eq('C').sum()))
            if not pd.Timestamp(meta['train_cut']) < pd.Timestamp(meta['test_start']) < b1 < b2:
                raise ValueError('Training/phase chronology failed')
            if not set(stages.index).isdisjoint(meta['train_ids']):
                raise ValueError('Training IDs overlap experiment')
            assignments.extend({'key': key, 'incident_id': i, 'stage': stage,
                                'first_observed_at': str(cases.at[i, 'first_observed_at'])}
                               for i, stage in stages.items())
            locked['contexts'].append(context)
    pd.DataFrame(assignments, columns=['key', 'incident_id', 'stage', 'first_observed_at']).to_csv(out / 'assignments.csv', index=False)
    locked['assignments_sha256'] = digest(out / 'assignments.csv')
    write_json(out / 'locked_protocol.json', locked)
    (out / 'locked_protocol.sha256').write_text(digest(out / 'locked_protocol.json') + '\n')
    print('Locked', len(locked['contexts']), 'contexts without evaluating outcomes', flush=True)


def load_plan(out):
    if digest(out / 'locked_protocol.json') != (out / 'locked_protocol.sha256').read_text().strip():
        raise ValueError('Protocol lock changed')
    plan = read_json(out / 'locked_protocol.json')
    for rel, expected in plan['implementation_sha256s'].items():
        if digest(WORK / rel) != expected:
            raise ValueError(f'Implementation changed after protocol lock: {rel}')
    if runtime_signature() != plan['runtime']:
        raise ValueError('Runtime changed after protocol lock')
    verify_inputs(plan)
    if digest(out / 'assignments.csv') != plan['assignments_sha256']:
        raise ValueError('Assignments changed')
    return plan


def prepare_phase(out):
    out = safe_output(out)
    plan = load_plan(out)
    prepared = out / 'prepared'
    prepared.mkdir(exist_ok=False)
    assignments = pd.read_csv(out / 'assignments.csv', dtype={'incident_id': str})
    decisions, map_rows, validation_rows, pool_rows, period_rows = [], [], [], [], []
    selection = {'protocol_sha256': digest(out / 'locked_protocol.json'), 'contexts': [], 'files': {}}
    for context in plan['contexts']:
        key, files = source_files(plan['config'], context['dataset'], context['horizon'])
        common = {name: context[name] for name in ('key', 'dataset', 'horizon')}
        if context['status'] != 'ok' or context['base_status'] != 'ok':
            item = dict(common, choice=None, status=context['status'] if context['status'] != 'ok' else 'base_model_unavailable')
            selection['contexts'].append(item)
            decisions.append(item)
            continue
        cases = read_cases(files['cases'])
        pred = pd.read_csv(files['predictions'], dtype={'incident_id': str}).set_index('incident_id')
        meta = read_json(files['metadata'])
        if digest(files['predictions']) != meta['prediction_sha256']:
            raise ValueError('Saved raw prediction hash differs from original metadata')
        if not pred.index.is_unique or pred.index.tolist() != meta['test_ids']:
            raise ValueError('Saved raw ID mismatch')
        a = assignments[assignments.key.eq(key)].set_index('incident_id')
        ids = {stage: a.index[a.stage.eq(stage)] for stage in ('A', 'B', 'C')}
        known_ids = cases.loc[a.index].index[cases.loc[a.index, 'y'].notna()]
        if set(known_ids) != set(pred.index):
            raise ValueError('Saved raw forecasts do not match original known-outcome cohort')
        raw = pred.raw
        if not np.isfinite(raw).all() or not raw.between(0, 1).all():
            raise ValueError('Invalid frozen raw probability')
        # Only A/B labels are examined in this phase; C is carried as forecasts only.
        for stage, cutoff in [('A', context['fit_cutoff']), ('B', context['selection_cutoff'])]:
            early = available(cases, ids[stage], cutoff, 'horizon_witness')
            period_rows.append(dict(common, stage=stage, eligible_n=len(ids[stage]),
                                    available_label_n=len(early),
                                    unknown_or_late_n=len(ids[stage])-len(early), cutoff=cutoff,
                                    first_arrival=str(cases.loc[ids[stage], 'first_observed_at'].min()),
                                    last_arrival=str(cases.loc[ids[stage], 'first_observed_at'].max()),
                                    **week_description(cases.loc[ids[stage], 'first_observed_at'])))
        models = {}
        for rule in CANDIDATES[1:]:
            fit_ids = available(cases, ids['A'], context['fit_cutoff'], rule)
            if not set(fit_ids).issubset(raw.index):
                raise ValueError('Available A labels lack saved raw forecasts')
            yfit = cases.loc[fit_ids, 'y'].to_numpy(int)
            if not np.array_equal(yfit, pred.loc[fit_ids, 'y'].to_numpy(int)):
                raise ValueError('A labels differ from frozen predictions')
            model = fit_map(yfit, input_z(raw.loc[fit_ids]), plan['config']['calibrator']['recipe'])
            models[rule] = model
            map_rows.append(dict(common, rule=rule, **model))
            pool_rows.extend(dict(common, rule=rule, incident_id=i, y=int(cases.at[i, 'y']),
                                  raw=float(raw.loc[i]), deadline_at=str(cases.at[i, 'deadline_at']),
                                  label_available_at=str(cases.at[i, 'label_available_at']),
                                  first_terminal_at=str(cases.at[i, 'first_terminal_at'])) for i in fit_ids)
        valid_ids = available(cases, ids['B'], context['selection_cutoff'], 'horizon_witness')
        y = cases.loc[valid_ids, 'y'].to_numpy(int)
        if not np.array_equal(y, pred.loc[valid_ids, 'y'].to_numpy(int)):
            raise ValueError('B labels differ from frozen predictions')
        candidate_p = {'raw': raw.loc[valid_ids].to_numpy(float)}
        for rule, model in models.items():
            p = probabilities(model, input_z(candidate_p['raw']))
            if p is not None:
                candidate_p[rule] = p
        decision = choose(y, candidate_p, plan['config']['min_validation_cases'])
        cids = ids['C'][ids['C'].isin(raw.index)]
        cp = pd.DataFrame({'raw': raw.loc[cids]}, index=cids)
        for rule, model in models.items():
            p = probabilities(model, input_z(cp.raw))
            if p is not None:
                cp[rule] = p
        cp['selected'] = cp[decision['choice']]
        cp.to_csv(prepared / f'{key}_C_forecasts.csv.gz', compression='gzip')
        vp = pd.DataFrame({'y': y, **candidate_p}, index=valid_ids)
        vp.index.name = 'incident_id'
        vp.to_csv(prepared / f'{key}_B_available.csv.gz', compression='gzip')
        item = dict(common, choice=decision['choice'], status=decision['status'],
                    validation_n=len(y), validation_positive_n=int(y.sum()),
                    B_eligible_n=len(ids['B']), models=models,
                    fit_cutoff=context['fit_cutoff'], selection_cutoff=context['selection_cutoff'])
        selection['contexts'].append(item)
        decisions.append({k: v for k, v in item.items() if k != 'models'})
        validation_rows.extend(dict(common, method=name, brier=loss, n=len(y))
                               for name, loss in decision['metrics'].items())
        print(key, 'locked choice', item['choice'], item['status'], 'validation labels', len(y), flush=True)
    for name, rows in [('decisions', decisions), ('maps', map_rows), ('validation_metrics', validation_rows),
                       ('calibration_cases', pool_rows), ('periods', period_rows)]:
        records_frame(rows, ['key', 'dataset', 'horizon', 'rule', 'status']).to_csv(prepared / f'{name}.csv', index=False)
    selection['files'] = {str(p.relative_to(prepared)): digest(p) for p in sorted(prepared.iterdir()) if p.is_file()}
    write_json(prepared / 'selection_lock.json', selection)
    (prepared / 'selection_lock.sha256').write_text(digest(prepared / 'selection_lock.json') + '\n')
    print('Choices saved; later evaluation outcomes have not been scored', flush=True)


def load_selection(out):
    prepared = out / 'prepared'
    expected = (prepared / 'selection_lock.sha256').read_text().strip()
    if digest(prepared / 'selection_lock.json') != expected:
        raise ValueError('Selection lock changed')
    selection = read_json(prepared / 'selection_lock.json')
    if digest(out / 'locked_protocol.json') != selection['protocol_sha256']:
        raise ValueError('Selection does not match protocol')
    for rel, expected in selection['files'].items():
        if digest(prepared / rel) != expected:
            raise ValueError(f'Prepared file changed: {rel}')
    return selection


def evaluate_phase(out):
    out = safe_output(out)
    plan = load_plan(out)
    selection = load_selection(out)
    results = out / 'evaluation'
    results.mkdir(exist_ok=False)
    assignments = pd.read_csv(out / 'assignments.csv', dtype={'incident_id': str})
    contexts = {c['key']: c for c in plan['contexts']}
    rows, contrasts, cohorts, conclusions, stage_cohorts = [], [], [], [], []
    for number, decision in enumerate(selection['contexts']):
        key = decision['key']
        context = contexts[key]
        common = {name: context[name] for name in ('key', 'dataset', 'horizon')}
        if decision['choice'] is None:
            conclusions.append(dict(common, status=decision['status']))
            continue
        _, files = source_files(plan['config'], context['dataset'], context['horizon'])
        cases = read_cases(files['cases'])
        a = assignments[assignments.key.eq(key)].set_index('incident_id')
        total_ids = a.index[a.stage.eq('C')]
        final = cases.loc[total_ids]
        cp = pd.read_csv(out / 'prepared' / f'{key}_C_forecasts.csv.gz', dtype={'incident_id': str}).set_index('incident_id')
        known = final.index[final.y.notna()]
        if set(known) != set(cp.index):
            raise ValueError('C outcomes do not align with saved C forecasts')
        y = cases.loc[cp.index, 'y'].to_numpy(int)
        raw_orig = pd.read_csv(files['predictions'], dtype={'incident_id': str}).set_index('incident_id')
        if not np.array_equal(y, raw_orig.loc[cp.index, 'y'].to_numpy(int)):
            raise ValueError('C outcome differs from frozen original')
        if not np.array_equal(cp.selected.to_numpy(), cp[decision['choice']].to_numpy()):
            raise ValueError('C predictions differ from locked selected method')
        unknown = int(final.y.isna().sum())
        export = pd.Timestamp(context['source_last_record'])
        for stage in ('A', 'B', 'C'):
            stage_ids = a.index[a.stage.eq(stage)]
            c = cases.loc[stage_ids]
            cutoff = pd.Timestamp(context['fit_cutoff'] if stage == 'A' else context['selection_cutoff']) if stage != 'C' else None
            timed_n = len(available(cases, stage_ids, cutoff, 'horizon_witness')) if cutoff is not None else None
            period_start = pd.Timestamp(context['start'] if stage == 'A' else context['fit_cutoff'] if stage == 'B' else context['selection_cutoff'])
            period_stop = cutoff if cutoff is not None else pd.Timestamp(context['last_eligible_arrival']) + pd.Timedelta(nanoseconds=1)
            stage_cohorts.append(dict(common, stage=stage, eligible_n=len(c),
                saved_score_n=int(c.index.isin(raw_orig.index).sum()), final_known_n=int(c.y.notna().sum()),
                final_unknown_n=int(c.y.isna().sum()), available_for_stage_n=timed_n,
                stage_cutoff=str(cutoff) if cutoff is not None else 'frozen-log outcomes; no new deadline filter',
                unknown_deadline_after_source_end_n=int((c.y.isna() & c.deadline_at.gt(export)).sum()),
                unknown_deadline_at_or_before_source_end_n=int((c.y.isna() & c.deadline_at.le(export)).sum()),
                first_arrival=str(c.first_observed_at.min()), last_arrival=str(c.first_observed_at.max()),
                period_start=str(period_start), period_stop=str(period_stop),
                period_days=float((period_stop-period_start).total_seconds()/86400),
                arrival_span_days=float((c.first_observed_at.max()-c.first_observed_at.min()).total_seconds()/86400),
                **week_description(c.first_observed_at)))
        if cases.loc[known, 'label_available_at'].gt(export).any():
            raise ValueError('Known evidence exceeds source last-record clock')
        cohort = dict(common, eligible_n=len(total_ids), known_n=len(known), unknown_n=unknown,
                      unknown_deadline_after_source_end_n=int((final.y.isna() & final.deadline_at.gt(export)).sum()),
                      unknown_deadline_at_or_before_source_end_n=int((final.y.isna() & final.deadline_at.le(export)).sum()),
                      known_fraction=len(known)/len(total_ids), source_last_record=str(export),
                      first_arrival=str(final.first_observed_at.min()), last_arrival=str(final.first_observed_at.max()),
                      **week_description(final.first_observed_at))
        cohorts.append(cohort)
        for method in [name for name in CANDIDATES if name in cp] + ['selected']:
            rows.append(dict(common, method=method, choice=decision['choice'],
                             choice_status=decision['status'], **known_metrics(y, cp[method].to_numpy(float))))
        first = cases.loc[cp.index, 'first_observed_at']
        for method in [name for name in CANDIDATES[1:] if name in cp] + ['selected']:
            for reference in ['raw'] + ([name for name in CANDIDATES[1:] if name in cp] if method == 'selected' else []):
                delta = (cp[method].to_numpy(float)-y)**2 - (cp[reference].to_numpy(float)-y)**2
                average = float(delta.mean()) if len(delta) else None
                bounds = ([0., 0.] if method == 'selected' and decision['choice'] == reference
                          else difference_bounds(len(y), unknown, average))
                contrasts.append(dict(common, method=method, reference=reference, delta_brier=average,
                                      unknown_bound_low=bounds[0], unknown_bound_high=bounds[1],
                                      **conditional_interval(first, delta, plan['config']['uncertainty'],
                                                             plan['config']['uncertainty']['seed'] + number)))
        delta = float(np.mean((cp.selected.to_numpy()-y)**2 - (cp.raw.to_numpy()-y)**2)) if len(y) else None
        status = 'ok' if len(y) >= plan['config']['min_evaluation_cases_for_win_summary'] else 'insufficient_known_evaluation'
        conclusions.append(dict(common, status=status, choice=decision['choice'], choice_status=decision['status'],
                                validation_n=decision['validation_n'], known_C_n=len(y), unknown_C_n=unknown,
                                delta_brier_vs_raw=delta,
                                comparison_vs_raw=('win' if delta < 0 else 'loss' if delta > 0 else 'tie') if delta is not None else 'unavailable'))
        labelled = cp.copy()
        labelled.insert(0, 'y', y)
        labelled.to_csv(results / f'{key}_C_labelled.csv.gz', compression='gzip')
    for name, data in [('metrics', rows), ('contrasts', contrasts), ('cohorts', cohorts),
                       ('stage_cohorts', stage_cohorts), ('conclusions', conclusions)]:
        records_frame(data, ['key', 'dataset', 'horizon', 'method', 'status']).to_csv(results / f'{name}.csv', index=False)
    verified = load_selection(out)
    verify_inputs(plan)
    usable = [c for c in conclusions if c['status'] == 'ok']
    summary = {'context_opportunities': len(conclusions), 'usable_C_contexts': len(usable),
               'selector_wins_vs_raw': sum(c['comparison_vs_raw'] == 'win' for c in usable),
               'selector_ties_vs_raw': sum(c['comparison_vs_raw'] == 'tie' for c in usable),
               'selector_losses_vs_raw': sum(c['comparison_vs_raw'] == 'loss' for c in usable),
               'raw_chosen_by_validation': sum(c.get('status') == 'raw_selected_by_validation' for c in verified['contexts']),
               'calibration_chosen_by_validation': sum(c.get('status') == 'calibration_selected_by_validation' for c in verified['contexts']),
               'raw_fallback_contexts': sum(c.get('status', '').startswith('raw_fallback') for c in verified['contexts']),
               'base_classifier_fits': 0, 'feature_encoder_fits': 0,
               'interpretation': 'Exploratory retrospective evidence; losses conditional on known C outcomes; fixed choices and maps; no universal deployment claim.'}
    write_json(results / 'summary.json', summary)
    write_json(out / 'COMPLETE.json', {'protocol_sha256': digest(out / 'locked_protocol.json'),
                                    'selection_lock_sha256': digest(out / 'prepared' / 'selection_lock.json'),
                                    'evaluation_files': {str(p.relative_to(results)): digest(p) for p in sorted(results.iterdir()) if p.is_file()},
                                    'summary': summary})
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=['plan', 'prepare', 'evaluate'])
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--config', type=Path, default=WORK / 'configs/selection_protocol.json')
    args = parser.parse_args()
    if args.phase == 'plan':
        plan_phase(args.config, args.out)
    elif args.phase == 'prepare':
        prepare_phase(args.out)
    else:
        evaluate_phase(args.out)


if __name__ == '__main__':
    main()
