"""Independent verification of the locked nonlinear-truth simulation."""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
import sys
import warnings

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'scripts')]
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from incidentlens.evaluation.provenance import digest_file, write_json_atomic
from run_incidentlens_audit import runtime_signature

CONFIG = HERE/'nonlinear_protocol.json'
CONTEXT = ['key', 'regime', 'delay_days', 'wait_hours', 'drop', 'seed']
MISSING = -1000000000000000


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=1e-11, atol=1e-12, equal_nan=True)


def exact(frame, columns, expected):
    rows = list(frame[columns].itertuples(index=False, name=None))
    assert len(rows) == len(set(rows)), 'Duplicate result keys'
    assert set(rows) == set(expected), f'Incomplete or mislabeled grid: {columns}'


def check_protocol(manifest, started):
    assert manifest['protocol'] == json.loads(CONFIG.read_text()), 'Embedded protocol changed'
    config_key = str(CONFIG.relative_to(ROOT)) if CONFIG.is_relative_to(ROOT) else str(CONFIG)
    expected = {'studies/calibration_checks/nonlinear_stream.py',
                'studies/calibration_checks/verify_nonlinear.py',
                'studies/calibration_checks/test_nonlinear.py',
                'scripts/incidentlens_controlled_stream.py', 'scripts/incidentlens_horizon_v3.py',
                'src/incidentlens/evaluation/provenance.py', config_key}
    assert set(manifest['sources']) == expected, 'Incomplete source inventory'
    for name, sha in manifest['sources'].items():
        assert digest_file(ROOT/name) == sha, name
    assert manifest['runtime'] == runtime_signature(), 'Runtime/source signature changed'
    assert started['manifest_sha256'] == manifest['_actual_manifest_sha256'], 'STARTED manifest hash mismatch'


def independent_truth(cases, regime, delay, wait, drop, seed, protocol):
    """Rebuild RNG draws without importing generator or label/admission code."""
    rng = np.random.default_rng(seed)
    for split, count in [('calibration', protocol['n_calibration']), ('test', protocol['n_test'])]:
        x = rng.normal(size=count)
        u = rng.random((count, 9))
        c = cases.loc[cases.split.eq(split)]
        assert c.index.tolist() == [('c' if split == 'calibration' else 't')+f'{i:05}' for i in range(count)]
        nonlinear_logit = protocol['truth_linear_coefficient']*x + protocol['truth_tanh_coefficient']*np.tanh(protocol['truth_tanh_scale']*x)
        truth = 1/(1+np.exp(-nonlinear_logit))
        y = (u[:, 0] < truth).astype(int)
        lo, hi = ((-90*86400, -60*86400) if regime == 'fully_matured' else (-30*86400, 0)) if split == 'calibration' else (0, 30*86400)
        arrival = lo + np.floor(u[:, 1]*(hi-lo)).astype(np.int64)
        decision = arrival + int(3600*protocol['decision_hours'])
        deadline = decision + int(3600*protocol['horizon_hours'])
        negative = decision + 1 + np.floor(u[:, 2]*(3600*protocol['horizon_hours']-1)).astype(np.int64)
        positive = deadline + np.floor((.5+u[:, 3])*delay*86400).astype(np.int64)
        terminal = np.where(y == 1, positive, negative)
        followup = deadline + 1 + np.floor(-np.log1p(-u[:, 4])*wait*3600).astype(np.int64)
        admin = terminal + np.floor((.5+2.5*u[:, 5])*86400).astype(np.int64)
        expected = dict(x=x, p_true=truth, p_raw=1/(1+np.exp(-(.8*x-.3))), y_true=y,
                        arrival_sec=arrival, decision_sec=decision, deadline_sec=deadline,
                        terminal_sec=terminal, followup_sec=followup, admin_sec=admin,
                        terminal_kept=u[:, 6] >= protocol['terminal_drop'][regime],
                        followup_kept=(u[:, 7] >= drop)&(followup < terminal), admin_kept=u[:, 8] >= drop)
        for col, values in expected.items():
            if col in ['x', 'p_true', 'p_raw']:
                close(c[col].to_numpy(), values)
            else:
                assert np.array_equal(c[col].to_numpy(), values), (regime, col)
        assert np.all(terminal > decision)
        assert np.array_equal((terminal > deadline).astype(int), y)


def independent_observation(cases, events, protocol):
    expected = []
    for label, column, retained in [('First', 'arrival_sec', np.ones(len(cases), bool)),
                                    ('Terminal', 'terminal_sec', cases.terminal_kept),
                                    ('Followup', 'followup_sec', cases.followup_kept),
                                    ('Administrative', 'admin_sec', cases.admin_kept)]:
        selected = cases.loc[retained]
        selected = selected.loc[selected[column].le(protocol['observation_export_end_days']*86400)]
        expected += list(zip(selected.index, selected[column], [label]*len(selected)))
    assert events.equals(events.sort_values(['incident_id','time_sec','event_kind'], kind='mergesort').reset_index(drop=True)), 'Event order changed'
    first = events[events.event_idx.eq(0)].set_index('incident_id')
    assert first.event_kind.eq('First').all() and set(first.index) == set(cases.index)
    assert np.array_equal(first.time_sec, cases.loc[first.index,'arrival_sec'])
    actual = list(events[['incident_id', 'time_sec', 'event_kind']].itertuples(index=False, name=None))
    assert len(actual) == len(expected) and set(actual) == set(expected)
    assert np.array_equal(events.event_idx, events.groupby('incident_id', sort=False).cumcount())
    terminal = events[events.event_kind.eq('Terminal')].groupby('incident_id').time_sec.min().reindex(cases.index)
    after = events.time_sec.ge(events.incident_id.map(cases.deadline_sec))
    witness = events.loc[after].groupby('incident_id').time_sec.min().reindex(cases.index)
    negative = terminal.le(cases.deadline_sec)
    known = negative | witness.notna()
    y = pd.Series(-1, index=cases.index)
    y.loc[known] = (~negative[known]).astype(int)
    available = terminal.where(negative, witness)
    last = events.groupby('incident_id').time_sec.max().reindex(cases.index)
    assert np.array_equal(y.to_numpy(), cases.observed_y)
    for values, name in [(terminal, 'observed_terminal_sec'), (witness, 'observed_witness_sec'), (available, 'observed_available_sec')]:
        assert np.array_equal(values.fillna(MISSING).to_numpy(np.int64), cases[name]), name
    common = cases.split.eq('calibration') & known & cases.deadline_sec.lt(0) & available.lt(0)
    return y, dict(trace_complete=common & terminal.notna() & last.lt(0),
                   terminal_observed=common & terminal.lt(0), horizon_witness=common,
                   oracle_mature=cases.split.eq('calibration') & cases.deadline_sec.lt(0))


def refit(labels, raw, test_raw):
    if len(labels) < 30 or len(np.unique(labels)) < 2:
        return None, 'insufficient_calibration_support', None, None
    q = np.clip(raw, 1e-6, 1-1e-6)
    z = np.log(q/(1-q))[:, None]
    with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=1):
        warnings.simplefilter('always', ConvergenceWarning)
        fit = LogisticRegression(C=1, max_iter=2000).fit(z, labels)
    a, b = float(fit.coef_[0, 0]), float(fit.intercept_[0])
    status = ('calibration_nonconverged' if any(issubclass(w.category, ConvergenceWarning) for w in caught)
              else 'nonpositive_calibration_slope' if a <= 0 else 'ok')
    q = np.clip(test_raw, 1e-6, 1-1e-6)
    return (expit(a*np.log(q/(1-q))+b) if status == 'ok' else None), status, a, b


def verify(out):
    manifest = json.loads((out/'manifest.json').read_text())
    manifest['_actual_manifest_sha256'] = digest_file(out/'manifest.json')
    check_protocol(manifest, json.loads((out/'STARTED.json').read_text()))
    protocol = manifest['protocol']
    ms, cs, co, contexts = [pd.read_csv(out/(n+'.csv'), float_precision='round_trip') for n in ['metrics', 'contrasts', 'cohorts', 'contexts']]
    grid = []
    for regime, delay, wait, drop, seed in itertools.product(protocol['regimes'], protocol['positive_delay_days'], protocol['followup_mean_hours'], protocol['nonterminal_drop'], protocol['seeds']):
        grid.append((f'{regime}_d{delay}_w{wait}_m{int(drop*100)}_s{seed}', regime, delay, wait, drop, seed))
    exact(contexts, CONTEXT, grid)
    exact(ms, CONTEXT+['population', 'variant'], [(*v, pop, variant) for v in grid for pop in protocol['populations'] for variant in protocol['variants']])
    exact(cs, CONTEXT+['population', 'reference'], [(*v, pop, r) for v in grid for pop in protocol['populations'] for r in ['terminal_observed', 'trace_complete', 'oracle_mature']])
    exact(co, CONTEXT+['rule'], [(*v, r) for v in grid for r in protocol['rules']])
    expected_files = {f'streams/{key}.{suffix}' for key, *_ in grid for suffix in ['cases.csv.gz', 'events.csv.gz', 'predictions.csv.gz', 'maps.json']}
    expected_files |= {n+'.csv' for n in ['contexts', 'metrics', 'contrasts', 'cohorts']}
    hashes = json.loads((out/'result_hashes.json').read_text())
    assert set(hashes) == expected_files
    assert {str(f.relative_to(out)) for f in (out/'streams').iterdir() if f.is_file()} == {n for n in expected_files if n.startswith('streams/')}
    for name, sha in hashes.items():
        assert digest_file(out/name) == sha, name
    counts = dict(contexts=0, generated_cases=0, observed_events=0, supported_map_refits=0, raw_score_clipped=0,
                  supported_metrics=0, paired_contrasts=0, fully_matured_identical_pool_checks=0)
    read = lambda path: pd.read_csv(path, dtype={'incident_id': str}, float_precision='round_trip')
    for key, regime, delay, wait, drop, seed in grid:
        cases = read(out/'streams'/f'{key}.cases.csv.gz').set_index('incident_id')
        events = read(out/'streams'/f'{key}.events.csv.gz')
        pred = read(out/'streams'/f'{key}.predictions.csv.gz').set_index('incident_id')
        maps = json.loads((out/'streams'/f'{key}.maps.json').read_text())
        assert set(maps) == set(protocol['rules'])
        independent_truth(cases, regime, delay, wait, drop, seed, protocol)
        y_obs, pools = independent_observation(cases, events, protocol)
        test = cases.split.eq('test')
        assert pred.index.equals(cases.index[test])
        close(pred.y_true, cases.loc[test, 'y_true']); close(pred.p_true, cases.loc[test, 'p_true']); close(pred.p_raw, cases.loc[test, 'p_raw'])
        close(pred.p_oracle_probability, pred.p_true)
        assert set(pred.columns) == {'y_true','p_true','p_raw','p_oracle_probability'} | {'p_cal_'+r for r,m in maps.items() if m['status']=='ok'}
        pp = dict(raw=pred.p_raw.to_numpy(), oracle_probability=pred.p_true.to_numpy())
        for rule, mask in pools.items():
            ids = cases.index[mask]
            labels = cases.loc[ids, 'y_true'].to_numpy(int) if rule == 'oracle_mature' else y_obs.loc[ids].to_numpy(int)
            cp, status, slope, intercept = refit(labels, cases.loc[ids, 'p_raw'].to_numpy(), pred.p_raw.to_numpy())
            cm = maps[rule]
            assert cm['ids'] == ids.tolist() and cm['status'] == status and cm['n'] == len(ids)
            if slope is not None:
                close(cm['slope'], slope); close(cm['intercept'], intercept)
                assert cm['n_iter'] == refit_iterations(labels, cases.loc[ids, 'p_raw'].to_numpy())
            if status == 'ok':
                pp['cal_'+rule] = cp; close(pred['p_cal_'+rule], cp)
                counts['supported_map_refits'] += 1
            else:
                assert 'p_cal_'+rule not in pred
            row = co[co.key.eq(key)&co.rule.eq(rule)].iloc[0]
            assert (row.n, row.positives, row.true_positives, row.observed_label_errors, row.status) == (len(ids), int(labels.sum()), int(cases.loc[ids,'y_true'].sum()), int(np.sum(labels != cases.loc[ids,'y_true'].to_numpy())), status)
        if regime == 'fully_matured':
            assert all(maps[r]['ids'] == maps['oracle_mature']['ids'] for r in protocol['rules'])
            for rule in protocol['rules']:
                assert maps[rule]['status'] == maps['oracle_mature']['status']
                if maps[rule]['status'] == 'ok':
                    close(pp['cal_'+rule], pp['cal_oracle_mature'])
            counts['fully_matured_identical_pool_checks'] += 1
        if regime != 'terminal_omission':
            known = y_obs.ge(0)
            assert np.array_equal(y_obs[known], cases.loc[known,'y_true'])
        for pop in protocol['populations']:
            mask = np.ones(len(pred), bool) if pop == 'all_truth' else y_obs.loc[pred.index].ge(0).to_numpy()
            y, truth = pred.y_true.to_numpy()[mask], pred.p_true.to_numpy()[mask]
            obs = y_obs.loc[pred.index].to_numpy()[mask]
            for row in ms[ms.key.eq(key)&ms.population.eq(pop)].itertuples():
                status = 'ok' if row.variant in pp else maps[row.variant[4:]]['status']
                assert row.status == status
                if status != 'ok':
                    assert all(pd.isna(getattr(row,c)) for c in ['n','brier','expected_brier_true','probability_mse','mean_probability','prevalence','apparent_observed_brier'])
                    continue
                p = pp[row.variant][mask]
                assert row.n == len(y)
                close(row.brier, np.mean((p-y)**2) if len(y) else np.nan)
                close(row.mean_probability, np.mean(p) if len(y) else np.nan)
                close(row.prevalence, np.mean(y) if len(y) else np.nan)
                if pop == 'all_truth':
                    close(row.expected_brier_true, np.mean(truth*(1-p)**2+(1-truth)*p**2))
                    close(row.probability_mse, np.mean((truth-p)**2))
                    close(row.expected_brier_true-row.probability_mse, np.mean(truth*(1-truth)))
                    assert pd.isna(row.apparent_observed_brier)
                else:
                    assert pd.isna(row.expected_brier_true) and pd.isna(row.probability_mse)
                    close(row.apparent_observed_brier, np.mean((p-obs)**2) if len(y) else np.nan)
                counts['supported_metrics'] += 1
            for row in cs[cs.key.eq(key)&cs.population.eq(pop)].itertuples():
                a, b = 'cal_horizon_witness', 'cal_'+row.reference
                supported = a in pp and b in pp and len(y) > 0
                assert row.status == ('ok' if supported else 'unsupported_comparison')
                if supported:
                    assert row.n == len(y)
                    pa, pb = pp[a][mask], pp[b][mask]
                    close(row.delta_brier, np.mean((pa-y)**2-(pb-y)**2))
                    if pop == 'all_truth':
                        close(row.delta_expected_brier, np.mean((1-truth)*pa**2+truth*(1-pa)**2-(1-truth)*pb**2-truth*(1-pb)**2))
                    else:
                        assert pd.isna(row.delta_expected_brier)
                    counts['paired_contrasts'] += 1
                else:
                    assert pd.isna(row.n) and pd.isna(row.delta_brier) and pd.isna(row.delta_expected_brier)
        context = contexts[contexts.key.eq(key)].iloc[0]
        known_test = test & y_obs.ge(0)
        assert (context.n_cases, context.n_events, context.n_test, context.test_known, context.test_label_errors, context.calibration_mature) == (len(cases),len(events),int(test.sum()),int(known_test.sum()),int(np.sum(cases.loc[known_test,'y_true']!=y_obs[known_test])),int(pools['oracle_mature'].sum()))
        clipped = int(((cases.p_raw <= 1e-6)|(cases.p_raw >= 1-1e-6)).sum())
        assert context.raw_score_clipped == clipped
        counts['raw_score_clipped'] += clipped
        counts['contexts'] += 1; counts['generated_cases'] += len(cases); counts['observed_events'] += len(events)
        if counts['contexts'] % 80 == 0:
            print('Verified nonlinear contexts:', counts['contexts'], flush=True)
    complete = json.loads((out/'COMPLETE.json').read_text())
    assert complete == dict(contexts=len(grid), metric_rows=len(ms), contrast_rows=len(cs), cohort_rows=len(co), classifier_fits=0)
    counts.update(all_checks_passed=True, exact_grid_coverage=True, source_and_manifest_locks_verified=True,
                  metric_rows=len(ms), contrast_rows=len(cs), verifier_sha256=digest_file(__file__),
                  result_hashes_sha256=digest_file(out/'result_hashes.json'),
                  scope='Known-truth mechanism/contract illustration; unconditional expected losses only on all-test population')
    if (out/'verification.json').exists():
        assert json.loads((out/'verification.json').read_text()) == counts, 'Immutable verification changed'
    else:
        write_json_atomic(out/'verification.json', counts)
    print(json.dumps(counts, indent=2))
    return counts


def refit_iterations(labels, raw):
    q = np.clip(raw, 1e-6, 1-1e-6)
    with warnings.catch_warnings(record=True), threadpool_limits(limits=1):
        fit = LogisticRegression(C=1, max_iter=2000).fit(np.log(q/(1-q))[:, None], labels)
    return int(fit.n_iter_[0])


PAIRS = [('cal_horizon_witness','cal_terminal_observed'), ('cal_horizon_witness','cal_trace_complete'),
         ('cal_horizon_witness','cal_oracle_mature'), ('cal_horizon_witness','raw'),
         ('cal_oracle_mature','oracle_probability')]
FACTORS = ['delay_days','wait_hours','drop']
LOSSES = ['brier','expected_brier_true','probability_mse']


def check_estimate(row, values):
    a = np.asarray(values, dtype=float)
    assert row.n == len(a)
    for field, expected in [('mean', np.mean(a) if len(a) else np.nan),
                            ('sd', np.std(a, ddof=1) if len(a)>1 else np.nan),
                            ('mcse', np.std(a, ddof=1)/np.sqrt(len(a)) if len(a)>1 else np.nan),
                            ('minimum', np.min(a) if len(a) else np.nan),
                            ('maximum', np.max(a) if len(a) else np.nan)]:
        close(getattr(row, field), expected)
    assert (row.negative,row.zero,row.positive) == (int(np.sum(a<0)),int(np.sum(a==0)),int(np.sum(a>0)))


def verify_summary(out):
    """Recompute exports from independently verified primary metric inventory."""
    protocol = json.loads((out/'manifest.json').read_text())['protocol']
    summary = json.loads((out/'summary.json').read_text())
    names = {'factor_metrics.csv','factor_contrasts.csv','overall_metrics.csv',
             'overall_contrasts.csv','metric_status_counts.csv','pool_status_counts.csv'}
    assert set(summary['outputs']) == names
    input_names = {'manifest.json','verification.json','metrics.csv','contrasts.csv','cohorts.csv','contexts.csv','result_hashes.json'}
    assert set(summary['inputs']) == input_names
    for name, sha in {**summary['outputs'],**summary['inputs']}.items():
        assert digest_file(out/name) == sha, name
    assert json.loads((out/'verification.json').read_text())['all_checks_passed']
    metrics = pd.read_csv(out/'metrics.csv',float_precision='round_trip')
    cohorts = pd.read_csv(out/'cohorts.csv',float_precision='round_trip')
    primary = metrics[metrics.population.eq('all_truth')]
    factors = list(itertools.product(protocol['positive_delay_days'], protocol['followup_mean_hours'], protocol['nonterminal_drop']))
    fm, fc, om, oc = [pd.read_csv(out/name,float_precision='round_trip') for name in ['factor_metrics.csv','factor_contrasts.csv','overall_metrics.csv','overall_contrasts.csv']]
    exact(fm, FACTORS+['variant','loss'], [(*f,v,l) for f in factors for v in protocol['variants'] for l in LOSSES])
    exact(fc, FACTORS+['a','b','loss'], [(*f,a,b,l) for f in factors for a,b in PAIRS for l in LOSSES[:2]])
    exact(om, ['variant','loss'], [(v,l) for v in protocol['variants'] for l in LOSSES])
    exact(oc, ['a','b','loss'], [(a,b,l) for a,b in PAIRS for l in LOSSES[:2]])
    for row in fm.itertuples():
        g = primary[primary.delay_days.eq(row.delay_days)&primary.wait_hours.eq(row.wait_hours)&primary['drop'].eq(row.drop)&primary.variant.eq(row.variant)]
        good = g[g.status.eq('ok')]
        assert row.attempts == len(g) == len(protocol['seeds']) and row.supported == len(good)
        check_estimate(row,good[row.loss])
    for row in fc.itertuples():
        g = primary[primary.delay_days.eq(row.delay_days)&primary.wait_hours.eq(row.wait_hours)&primary['drop'].eq(row.drop)&primary.status.eq('ok')]
        a,b = [g[g.variant.eq(v)].set_index('seed')[row.loss] for v in [row.a,row.b]]
        assert row.attempts == len(protocol['seeds'])
        check_estimate(row,(a-b).dropna().sort_index())
    for row in om.itertuples():
        g = primary[primary.variant.eq(row.variant)]
        good = g[g.status.eq('ok')]
        assert row.attempts == len(g) and row.supported == len(good)
        assert row.aggregation == 'mean across available eight factor cells within each seed, then across seeds'
        check_estimate(row,good.groupby('seed')[row.loss].mean())
    for row in oc.itertuples():
        g = primary[primary.status.eq('ok')]
        a,b = [g[g.variant.eq(v)].set_index(['seed']+FACTORS)[row.loss] for v in [row.a,row.b]]
        delta = (a-b).dropna()
        assert row.supported_contexts == len(delta)
        check_estimate(row,delta.groupby('seed').mean())
    for name, frame, keys in [('metric_status_counts.csv',metrics,['population','variant','status']),
                               ('pool_status_counts.csv',cohorts,['rule','status'])]:
        actual = pd.read_csv(out/name).sort_values(keys).reset_index(drop=True)
        expected = frame.groupby(keys).size().reset_index(name='rows').sort_values(keys).reset_index(drop=True)
        pd.testing.assert_frame_equal(actual,expected)
    for name, frame in [('overall_metrics',om),('overall_contrasts',oc)]:
        embedded = pd.DataFrame(summary[name])
        assert set(embedded.columns) == set(frame.columns)
        embedded = embedded[frame.columns]
        for column in frame.columns:
            if pd.api.types.is_numeric_dtype(frame[column]):
                embedded[column] = pd.to_numeric(embedded[column],errors='raise').astype(float)
        pd.testing.assert_frame_equal(embedded,frame,check_exact=False,check_dtype=False,rtol=1e-11,atol=1e-12)
    assert (summary['contexts'],summary['factor_cells'],summary['independent_seeds'],summary['classifier_fits']) == (protocol['expected_contexts'],len(factors),len(protocol['seeds']),0)
    assert summary['scope'] == protocol['status'] and summary['interpretation'] == protocol['oracle_scope'] and summary['replications'] == protocol['replications']
    result = dict(all_checks_passed=True, summary_sha256=digest_file(out/'summary.json'),
                  export_files=len(names), factor_metric_rows=len(fm), factor_contrast_rows=len(fc),
                  overall_metric_rows=len(om), overall_contrast_rows=len(oc))
    path=out/'summary_verification.json'
    if path.exists():
        assert json.loads(path.read_text()) == result
    else:
        write_json_atomic(path,result)
    print(json.dumps(result,indent=2))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, default=HERE/'outputs_nonlinear')
    parser.add_argument('--summary',action='store_true')
    args=parser.parse_args()
    if args.summary:
        verify_summary(args.run.resolve())
    else:
        verify(args.run.resolve())
