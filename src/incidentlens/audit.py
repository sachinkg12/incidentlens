"""Portable calibration-admission audit for externally frozen probabilities.

The target is no first *received/recorded* terminal record by decision+horizon.
An event's semantic timestamp is a separate diagnostic, never a substitute for
availability. A later received record witnesses follow-up; silence stays unknown.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
from pathlib import Path
import platform
import shutil
import warnings

import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from threadpoolctl import threadpool_limits

RULES = ('trace_complete', 'terminal_observed', 'horizon_witness')
EVENT_COLUMNS = ('case_id', 'event_id', 'event_time', 'available_at', 'is_terminal')
SCORE_COLUMNS = ('case_id', 'decision_at', 'score_available_at', 'score', 'model_id')
PROTOCOL_KEYS = {'schema_version', 'horizon_hours', 'calibration_start', 'test_start',
                 'test_end', 'evaluation_at', 'availability_provenance', 'model_id',
                 'model_trained_until', 'training_prevalence'}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def json_text(value):
    return json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n'


def times(values, name):
    text = pd.Series(values, copy=False).astype(str)
    if not text.str.contains(r'(?:Z|[+-]\d\d:\d\d)$', regex=True).all():
        raise ValueError(f'{name}: every timestamp must have an explicit UTC offset')
    result = pd.to_datetime(text, format='mixed', utc=True, errors='raise')
    if result.isna().any():
        raise ValueError(f'{name}: missing timestamps')
    return result


def read_inputs(events_path, scores_path, protocol_path):
    protocol = json.loads(Path(protocol_path).read_text())
    if set(protocol) - PROTOCOL_KEYS or PROTOCOL_KEYS - {'training_prevalence'} - set(protocol):
        raise ValueError('Protocol has unknown or missing keys')
    if protocol['schema_version'] != 1:
        raise ValueError('Unsupported schema version')
    if protocol['availability_provenance'] not in ('measured_first_receipt', 'historical_timestamp_assumption', 'synthetic'):
        raise ValueError('Declare availability provenance explicitly')
    horizon = float(protocol['horizon_hours'])
    if not np.isfinite(horizon) or horizon <= 0:
        raise ValueError('Horizon must be finite and positive')
    cuts = {k: times([protocol[k]], k).iloc[0]
            for k in ('calibration_start', 'test_start', 'test_end', 'evaluation_at', 'model_trained_until')}
    if not (cuts['model_trained_until'] < cuts['calibration_start'] < cuts['test_start']
            < cuts['test_end'] <= cuts['evaluation_at']):
        raise ValueError('Require training < calibration < test start < test end <= evaluation')
    if 'training_prevalence' in protocol and (not np.isfinite(protocol['training_prevalence'])
                                             or not 0 <= protocol['training_prevalence'] <= 1):
        raise ValueError('Invalid training prevalence')
    events = pd.read_csv(events_path, dtype={'case_id': str, 'event_id': str}, keep_default_na=False)
    scores = pd.read_csv(scores_path, dtype={'case_id': str, 'model_id': str}, keep_default_na=False)
    for data, required, name in [(events, EVENT_COLUMNS, 'events'), (scores, SCORE_COLUMNS, 'scores')]:
        if not set(required) <= set(data.columns) or not len(data):
            raise ValueError(f'{name}: empty input or missing required columns')
        if data[list(required)].isna().any().any() or data.case_id.str.strip().eq('').any():
            raise ValueError(f'{name}: missing required values')
    if events.event_id.str.strip().eq('').any() or events.duplicated(['case_id', 'event_id']).any():
        raise ValueError('Duplicate or empty event identity')
    if scores.case_id.duplicated().any():
        raise ValueError('One externally frozen score per case is required')
    if not scores.model_id.eq(protocol['model_id']).all() or not str(protocol['model_id']).strip():
        raise ValueError('Scores must share the declared frozen model identity')
    for name in ('event_time', 'available_at'):
        events[name] = times(events[name], name)
    for name in ('decision_at', 'score_available_at'):
        scores[name] = times(scores[name], name)
    events['is_terminal'] = pd.to_numeric(events.is_terminal, errors='raise')
    if not events.is_terminal.isin([0, 1]).all():
        raise ValueError('is_terminal must be 0 or 1')
    scores['score'] = pd.to_numeric(scores.score, errors='raise')
    if not np.isfinite(scores.score).all() or not scores.score.between(0, 1).all():
        raise ValueError('Scores must be finite probabilities in [0,1], not SVM margins')
    if scores.score_available_at.gt(scores.decision_at).any():
        raise ValueError('A forecast was not available at its decision time')
    if events.available_at.ge(cuts['evaluation_at']).any():
        raise ValueError('Input contains receipt records at/after the evaluation cutoff')
    if not set(scores.case_id) <= set(events.case_id):
        raise ValueError('Scored cases missing from event registry')
    return events, scores, protocol, cuts


def sigmoid_map(y, p, target):
    meta = dict(n=int(len(y)), positives=int(np.sum(y)))
    if len(y) < 30 or len(np.unique(y)) < 2:
        return None, dict(meta, status='insufficient_calibration_support')
    def logit(x):
        x = np.clip(np.asarray(x, float), 1e-6, 1 - 1e-6)
        return np.log(x / (1 - x))[:, None]
    with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=1):
        warnings.simplefilter('always', ConvergenceWarning)
        fit = LogisticRegression(C=1, max_iter=2000).fit(logit(p), y)
    a, b = float(fit.coef_[0, 0]), float(fit.intercept_[0])
    status = ('calibration_nonconverged' if any(issubclass(w.category, ConvergenceWarning) for w in caught)
              else 'nonpositive_calibration_slope' if a <= 0 else 'ok')
    return (fit.predict_proba(logit(target))[:, 1] if status == 'ok' and len(target) else
            np.array([]) if status == 'ok' else None), dict(meta, status=status, slope=a, intercept=b,
                                                          iterations=int(fit.n_iter_[0]))


def metrics(y, p):
    if not len(y):
        return dict(n=0, positives=0, prevalence=None, mean_probability=None, brier=None, logloss=None, auroc=None)
    return dict(n=len(y), positives=int(np.sum(y)), prevalence=float(np.mean(y)),
                mean_probability=float(np.mean(p)), brier=float(brier_score_loss(y, p)),
                logloss=float(log_loss(y, p, labels=[0, 1])),
                auroc=float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None)


def paired_brier_bounds(y, first, reference):
    """Sharp fixed-cohort bounds; NaN labels are unresolved binary outcomes.

    Forecasts must be available for EVERY supplied opportunity. This does not
    correct observation bias, authenticate known labels, or give a confidence
    interval. Endpoints allow arbitrary binary completions of unknown labels.
    """
    y, first, reference = [np.asarray(x, dtype=float) for x in (y, first, reference)]
    if any(x.ndim != 1 for x in (y, first, reference)) or not (len(y) == len(first) == len(reference)):
        raise ValueError('Bounds require aligned one-dimensional label/forecast vectors')
    if not (np.isfinite(first).all() and np.isfinite(reference).all()
            and ((first >= 0) & (first <= 1)).all() and ((reference >= 0) & (reference <= 1)).all()):
        raise ValueError('Bounds require finite probability forecasts in [0,1]')
    known = ~np.isnan(y)
    if not np.isin(y[known], [0, 1]).all():
        raise ValueError('Bounds labels must be binary or NaN for unknown')
    d0 = first**2 - reference**2
    d1 = (1-first)**2 - (1-reference)**2
    actual = (first-y)**2 - (reference-y)**2
    lower = np.where(known, actual, np.minimum(d0, d1))
    upper = np.where(known, actual, np.maximum(d0, d1))
    contributions = pd.DataFrame(dict(y=y, known_label=known, p_first=first, p_reference=reference,
        delta_if_zero=d0, delta_if_one=d1, lower_contribution=lower, upper_contribution=upper))
    n, k, u = len(y), int(known.sum()), int((~known).sum())
    if not n:
        return dict(status='no_eligible_matured_opportunities', n_total=0, n_known=0, n_unknown=0,
                    lower=None, upper=None, width=None, generic_lower=None, generic_upper=None,
                    direction='no_comparison'), contributions
    known_sum = float(np.sum(actual[known]))
    lo, hi = float(lower.sum()/n), float(upper.sum()/n)
    direction = ('first_lower_error' if hi < 0 else 'first_higher_error' if lo > 0
                 else 'equal' if lo == hi == 0 else 'unresolved')
    return dict(status='ok', n_total=n, n_known=k, n_unknown=u,
                lower=lo, upper=hi, width=float(2*np.abs(first[~known]-reference[~known]).sum()/n),
                generic_lower=float((known_sum-u)/n), generic_upper=float((known_sum+u)/n),
                direction=direction), contributions


def derive_cases(events, scores, protocol, cuts):
    g = events.groupby('case_id', sort=False)
    cases = scores.set_index('case_id').sort_index().copy()
    cases['first_record_at'] = g.available_at.min()
    cases['last_record_at'] = g.available_at.max()
    cases['first_terminal_at'] = events[events.is_terminal.eq(1)].groupby('case_id').available_at.min()
    cases['deadline_at'] = cases.decision_at + pd.Timedelta(hours=float(protocol['horizon_hours']))
    after = events.available_at.ge(events.case_id.map(cases.deadline_at))
    cases['witness_at'] = events[after].groupby('case_id').available_at.min()
    negative = cases.first_terminal_at.le(cases.deadline_at)
    known = negative | cases.witness_at.notna()
    cases['y'] = pd.Series(pd.NA, index=cases.index, dtype='Int64')
    cases.loc[known, 'y'] = (~negative[known]).astype(int)
    cases['evidence_at'] = cases.first_terminal_at.where(negative, cases.witness_at)
    cases['eligible'] = cases.first_record_at.le(cases.decision_at) & (
        cases.first_terminal_at.isna() | cases.first_terminal_at.gt(cases.decision_at))
    cases['phase'] = 'outside'
    for name, start, stop in [('calibration', cuts['calibration_start'], cuts['test_start']),
                              ('test', cuts['test_start'], cuts['test_end'])]:
        cases.loc[cases.decision_at.ge(start) & cases.decision_at.lt(stop), 'phase'] = name
    cases['reason'] = 'outside_requested_periods'
    for phase, cut in [('calibration', cuts['test_start']), ('test', cuts['evaluation_at'])]:
        pending = cases.phase.eq(phase)
        for condition, reason in [
                (~cases.first_record_at.le(cases.decision_at), 'no_record_at_decision'),
                (~cases.eligible, 'terminal_at_or_before_decision'),
                (~cases.deadline_at.lt(cut), 'deadline_not_before_cutoff'),
                (cases.y.isna(), 'unknown_followup'),
                (~cases.evidence_at.lt(cut), 'evidence_not_before_cutoff')]:
            exclude = pending & condition
            cases.loc[exclude, 'reason'] = reason
            pending &= ~exclude
        cases.loc[pending, 'reason'] = 'common_admitted'
    return cases


def audit(events, scores, protocol, cuts, *, include_bounds=False):
    cases = derive_cases(events, scores, protocol, cuts)
    cal = cases.phase.eq('calibration') & cases.reason.eq('common_admitted')
    test = cases[cases.phase.eq('test') & cases.reason.eq('common_admitted')]
    opportunities = cases[cases.phase.eq('test') & cases.reason.isin(['common_admitted', 'unknown_followup'])]
    known_positions = opportunities.index.get_indexer(test.index)
    assert np.all(known_positions >= 0)
    target_scores = opportunities.score.to_numpy(float)
    bound_predictions = pd.DataFrame(dict(case_id=opportunities.index,
        y=opportunities.y.to_numpy(dtype=float, na_value=np.nan), raw=target_scores))
    bound_variants = dict(raw=target_scores)
    bound_status = dict(raw='ok')
    y = test.y.to_numpy(int); raw = test.score.to_numpy(float)
    predictions = pd.DataFrame(dict(case_id=test.index, y=y, raw=raw))
    rows, maps, cohort = [], {}, []
    rows.append(dict(variant='raw', status='ok' if len(y) else 'no_known_test_cases', **metrics(y, raw)))
    prior = protocol.get('training_prevalence')
    if prior is not None:
        p = np.full(len(y), prior); predictions['training_prior'] = p
        rows.append(dict(variant='training_prior', status='ok' if len(y) else 'no_known_test_cases', **metrics(y, p)))
    else:
        rows.append(dict(variant='training_prior', status='not_supplied', **metrics([], [])))
    for rule in RULES:
        admit = cal.copy()
        if rule == 'terminal_observed':
            admit &= cases.first_terminal_at.lt(cuts['test_start'])
        elif rule == 'trace_complete':
            admit &= cases.first_terminal_at.notna() & cases.last_record_at.lt(cuts['test_start'])
        pool = cases.loc[admit]
        pool_y, pool_p = pool.y.to_numpy(int), pool.score.to_numpy(float)
        cohort.append(dict(rule=rule, n=len(pool), positives=int(pool_y.sum()),
                           prevalence=float(pool_y.mean()) if len(pool) else None,
                           mean_raw_score=float(pool_p.mean()) if len(pool) else None,
                           excluded_after_common_guard=int(cal.sum() - len(pool))))
        cases['admit_' + rule] = admit
        p, meta = sigmoid_map(pool_y, pool_p, target_scores)
        maps[rule] = dict(meta, case_ids=pool.index.tolist())
        for recipe, value, status in [
                ('sigmoid', p, meta['status']),
                ('constant', np.full(len(opportunities), float(pool_y.mean())) if len(pool) else None,
                 'ok' if len(pool) else 'empty_calibration_pool')]:
            variant = recipe + '_' + rule
            bound_status[variant] = status
            if value is not None:
                bound_predictions[variant] = value
                bound_variants[variant] = value
                value = value[known_positions]
                predictions[variant] = value
            rows.append(dict(variant=variant, status=status if len(y) or value is None else 'no_known_test_cases',
                             **metrics(y, value) if value is not None else dict(n=len(y), positives=int(y.sum()),
                                 prevalence=float(y.mean()) if len(y) else None, mean_probability=None,
                                 brier=None, logloss=None, auroc=None)))
    contrasts = []
    by_variant = {r['variant']: r for r in rows}
    for recipe in ('sigmoid', 'constant'):
        left = by_variant[recipe + '_terminal_observed']; right = by_variant[recipe + '_horizon_witness']
        ok = left['status'] == right['status'] == 'ok'
        contrasts.append(dict(recipe=recipe, rule0='terminal_observed', rule1='horizon_witness',
                              status='ok' if ok else 'unsupported_comparison',
                              delta_brier_witness_minus_terminal=right['brier']-left['brier'] if ok else None))
    bounds, contribution_frames = [], []
    for recipe in ('sigmoid', 'constant'):
        first = recipe + '_horizon_witness'
        for reference in (recipe + '_terminal_observed', 'raw'):
            common = dict(comparison=first+'_minus_'+reference, first=first, reference=reference,
                          first_map_status=bound_status[first], reference_status=bound_status[reference])
            if first in bound_variants and reference in bound_variants:
                row, contribution = paired_brier_bounds(bound_predictions.y,
                    bound_variants[first], bound_variants[reference])
                contribution.insert(0, 'case_id', opportunities.index)
                contribution.insert(0, 'comparison', common['comparison'])
                contribution_frames.append(contribution)
                bounds.append(dict(**common, **row))
            else:
                bounds.append(dict(**common, status='unsupported_maps', n_total=len(opportunities),
                    n_known=len(test), n_unknown=len(opportunities)-len(test), lower=None, upper=None,
                    width=None, generic_lower=None, generic_upper=None, direction='no_comparison'))
    contributions = (pd.concat(contribution_frames, ignore_index=True) if contribution_frames else
        pd.DataFrame(columns=['comparison','case_id','y','known_label','p_first','p_reference',
                              'delta_if_zero','delta_if_one','lower_contribution','upper_contribution']))
    lag = (events.available_at - events.event_time).dt.total_seconds()
    exclusions = [{'phase': str(phase), 'reason': str(reason), 'n': int(n)}
                  for (phase, reason), n in cases.groupby(['phase', 'reason']).size().items()]
    warnings_out = [
        'Target is no first terminal RECEIPT by the deadline; event time and actual completion time are different endpoints.',
        'A follow-up record witnesses the recorded endpoint only; silence is unknown and does not prove continuous coverage.',
        'Model identity, training cutoff, score-issue times and receipt provenance are caller attestations, not independently verified here.',
        'Full-trace admission is a retrospective reference, not an executable online rule.',
        'Reports are descriptive; no hypothesis selection, confidence intervals, missingness correction or operational benefit is established.',
        'No implicit fallback is used for failed maps; raw predictions are retained separately.',
        'Unknown-label bounds condition on fixed forecasts for supplied eligible matured opportunities; they are not confidence intervals, a missingness correction or evidence of authentic clocks/labels.',
    ]
    if protocol['availability_provenance'] != 'measured_first_receipt':
        warnings_out.append('Availability is synthetic or assumed from a historical timestamp; this is not real ingestion-clock evidence.')
    report = dict(schema_version=2, target='no_first_received_terminal_by_deadline',
                  protocol=protocol, input_counts=dict(events=len(events), scored_cases=len(cases),
                     unscored_event_cases=len(set(events.case_id)-set(cases.index))),
                  evidence_timing=dict(event_to_receipt_min_seconds=float(lag.min()),
                     event_to_receipt_median_seconds=float(lag.median()), event_to_receipt_max_seconds=float(lag.max()),
                     negative_clock_lags=int(lag.lt(0).sum()), delayed_records=int(lag.gt(0).sum())),
                  test=dict(candidate_cases=int(cases.phase.eq('test').sum()), known_evaluated=len(test),
                            case_ids=test.index.tolist(), matured_eligible_scored=len(opportunities),
                            unknown_matured_scored=int(opportunities.y.isna().sum())),
                  exclusions=exclusions, calibration_cohorts=cohort, maps=maps, metrics=rows,
                  contrasts=contrasts, partial_brier_bounds=bounds, limitations=warnings_out)
    result = (report, cases.reset_index(), predictions)
    return (*result, bound_predictions, contributions) if include_bounds else result


def csv_text(frame):
    return frame.to_csv(index=False, lineterminator='\n', float_format='%.17g')


def render(report):
    def table(rows):
        frame = pd.DataFrame(rows)
        return frame.to_html(index=False, escape=True, na_rep='unsupported', float_format=lambda x: f'{x:.6f}')
    coverage = {k: report[k] for k in ['input_counts', 'evidence_timing']}
    coverage['test'] = {k:v for k,v in report['test'].items() if k != 'case_ids'}
    return ('<!doctype html><html lang="en"><meta charset="utf-8"><title>Calibration admission audit</title>'
            '<style>body{font:16px system-ui;max-width:1100px;margin:36px auto;padding:0 20px;color:#182235}'
            'table{border-collapse:collapse;font-size:13px;display:block;overflow-x:auto;margin:20px 0}'
            'td,th{padding:8px;border:1px solid #ccd3dc;text-align:left}th{background:#edf1f6}'
            'li{margin:8px 0}pre{white-space:pre-wrap}</style><h1>Calibration admission audit</h1>'
            '<p>Target: absence of a first received terminal record by decision + horizon. Lower Brier error is better.</p>'
            '<h2>Timing and coverage</h2><pre>' + html.escape(json_text(coverage)) + '</pre>'
            '<h2>Cohort exclusions</h2>' + table(report['exclusions']) +
            '<h2>Calibration class mixture</h2>' + table(report['calibration_cohorts']) +
            '<h2>Raw and calibrated errors (same test cases)</h2>' + table(report['metrics']) +
            '<h2>Paired contrasts</h2>' + table(report['contrasts']) +
            '<h2>Could unknown outcomes reverse the comparison?</h2>'
            '<p>Sharp bounds allow either binary outcome for each unresolved label, conditional on the saved forecasts. '
            'Negative favors the first method. These are not confidence intervals. Unknown means no imputed outcome.</p>'
            + table(report['partial_brier_bounds']) +
            '<h2>Map status</h2>' + table([dict(rule=k, **{a:b for a,b in v.items() if a != 'case_ids'})
                                          for k,v in report['maps'].items()]) +
            '<h2>Interpretation boundaries</h2><ul>' + ''.join('<li>'+html.escape(x)+'</li>' for x in report['limitations']) +
            '</ul><h2>Declared protocol</h2><pre>'+html.escape(json_text(report['protocol']))+'</pre></html>')


def products(events, scores, protocol):
    data = read_inputs(events, scores, protocol)
    report, cases, predictions, bound_predictions, contributions = audit(*data, include_bounds=True)
    return {'audit.json': json_text(report), 'cases.csv': csv_text(cases),
            'predictions.csv': csv_text(predictions), 'metrics.csv': csv_text(pd.DataFrame(report['metrics'])),
            'cohort_summary.csv': csv_text(pd.DataFrame(report['calibration_cohorts'])),
            'partial_brier_bounds.csv': csv_text(pd.DataFrame(report['partial_brier_bounds'])),
            'bound_predictions.csv': csv_text(bound_predictions),
            'bound_contributions.csv': csv_text(contributions),
            'report.html': render(report)}


def write_audit(events, scores, protocol, out):
    out = Path(out).resolve()
    if out.exists():
        raise ValueError('Refusing to overwrite an audit directory; use a new run name')
    output = products(events, scores, protocol)  # validate before creating a result directory
    out.mkdir(parents=True); (out / 'inputs').mkdir()
    for source, name in [(events, 'events.csv'), (scores, 'scores.csv'), (protocol, 'protocol.json')]:
        shutil.copyfile(source, out / 'inputs' / name)
    for name, contents in output.items():
        (out / name).write_text(contents)
    source = Path(__file__).resolve()
    manifest = dict(schema_version=2, driver='incidentlens.audit', source_sha256=digest(source),
                    runtime=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, sklearn=sklearn.__version__),
                    files={str(p.relative_to(out)):digest(p) for p in sorted(out.rglob('*')) if p.is_file()})
    (out / 'manifest.json').write_text(json_text(manifest))
    return json.loads(output['audit.json'])


def verify(out):
    out = Path(out).resolve(); manifest = json.loads((out / 'manifest.json').read_text())
    if manifest['source_sha256'] != digest(Path(__file__)):
        raise ValueError('Audit driver changed since this run; use the recorded source version')
    expected_files = {'inputs/events.csv', 'inputs/scores.csv', 'inputs/protocol.json', 'audit.json', 'cases.csv',
                      'predictions.csv', 'metrics.csv', 'cohort_summary.csv', 'report.html',
                      'partial_brier_bounds.csv', 'bound_predictions.csv', 'bound_contributions.csv'}
    actual = {str(p.relative_to(out)) for p in out.rglob('*') if p.is_file()} - {'manifest.json'}
    if set(manifest['files']) != expected_files or actual != expected_files:
        raise ValueError('Audit file grid is incomplete or has unexpected files')
    for name, value in manifest['files'].items():
        if digest(out / name) != value:
            raise ValueError('Audit input/output hash mismatch: ' + name)
    expected = products(out/'inputs/events.csv', out/'inputs/scores.csv', out/'inputs/protocol.json')
    for name, value in expected.items():
        if (out / name).read_text() != value:
            raise ValueError('Source reconstruction differs: ' + name)
    return dict(all_checks_passed=True, verified_files=len(expected_files),
                note='Reconstruction and hashes establish internal consistency, not authenticity of caller attestations.')


def example(folder, unknown_test_cases=0):
    """Deterministic pedagogical case: calibrated raw scores, selective completion."""
    folder = Path(folder); folder.mkdir(parents=True)
    events, scores = [], []
    for phase, decision in [('cal', pd.Timestamp('2026-01-08T12:00:00Z')),
                             ('test', pd.Timestamp('2026-01-11T12:00:00Z'))]:
        for group, p, positives in [('low', .2, 24), ('high', .8, 96)]:
            for i in range(120):
                case = f'{phase}-{group}-{i:03d}'; positive = i < positives
                scores.append(dict(case_id=case, decision_at=decision.isoformat(),
                                   score_available_at=decision.isoformat(), score=p, model_id='frozen-example'))
                schedule = [(decision-pd.Timedelta(hours=1), 0), (decision+pd.Timedelta(hours=5), 0)]
                if not positive:
                    schedule.append((decision+pd.Timedelta(hours=3), 1))
                elif i < max(1, positives//10):
                    schedule.append((decision+pd.Timedelta(hours=6), 1))
                else:
                    schedule.append((pd.Timestamp('2026-01-15T00:00:00Z'), 1))
                for j, (received, terminal) in enumerate(schedule):
                    events.append(dict(case_id=case, event_id=f'{case}-{j}', event_time=received.isoformat(),
                                       available_at=received.isoformat(), is_terminal=terminal))
    # Extra opportunities have no assigned outcome and no post-horizon record.
    # Their scores are supplied; bounds must not fabricate their missing labels.
    for i in range(unknown_test_cases):
        case=f'unresolved-{i:03d}'
        scores.append(dict(case_id=case,decision_at='2026-01-11T12:00:00+00:00',
            score_available_at='2026-01-11T12:00:00+00:00',score=.2 if i%2==0 else .8,model_id='frozen-example'))
        events.append(dict(case_id=case,event_id=case+'-0',event_time='2026-01-11T11:00:00+00:00',
                           available_at='2026-01-11T11:00:00+00:00',is_terminal=0))
    protocol = dict(schema_version=1, horizon_hours=4, calibration_start='2026-01-05T00:00:00Z',
                    test_start='2026-01-10T00:00:00Z', test_end='2026-01-13T00:00:00Z',
                    evaluation_at='2026-01-20T00:00:00Z', availability_provenance='synthetic',
                    model_id='frozen-example', model_trained_until='2026-01-01T00:00:00Z', training_prevalence=.5)
    pd.DataFrame(events).to_csv(folder/'events.csv', index=False)
    pd.DataFrame(scores).to_csv(folder/'scores.csv', index=False)
    (folder/'protocol.json').write_text(json_text(protocol))
    return folder/'events.csv', folder/'scores.csv', folder/'protocol.json'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--events'); parser.add_argument('--scores'); parser.add_argument('--protocol')
    parser.add_argument('--out'); parser.add_argument('--example', action='store_true')
    parser.add_argument('--example-unknown', action='store_true', help='Worked example with 12 additional unresolved test opportunities')
    parser.add_argument('--verify', metavar='RUN_DIRECTORY')
    args = parser.parse_args()
    if args.verify:
        if args.example or args.example_unknown or any([args.events, args.scores, args.protocol, args.out]):
            parser.error('--verify takes only an existing run directory')
        print(json_text(verify(args.verify))); return
    if not args.out:
        parser.error('--out is required')
    if args.example and args.example_unknown:
        parser.error('Choose one example mode')
    if args.example or args.example_unknown:
        if any([args.events, args.scores, args.protocol]):
            parser.error('--example generates its own inputs')
        import tempfile
        with tempfile.TemporaryDirectory() as temp:
            paths = example(Path(temp)/'example',unknown_test_cases=12 if args.example_unknown else 0)
            report = write_audit(*paths, args.out)
    else:
        if not all([args.events, args.scores, args.protocol]):
            parser.error('Supply --events, --scores and --protocol, or use --example')
        report = write_audit(args.events, args.scores, args.protocol, args.out)
    print(json_text(dict(report=str(Path(args.out).resolve()/'report.html'),
                         known_test_cases=report['test']['known_evaluated'],
                         metrics=report['metrics'], contrasts=report['contrasts'])))


if __name__ == '__main__':
    main()
