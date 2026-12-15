"""Prespecified stationary nonlinear-truth check; original outputs remain frozen."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'scripts')]
import numpy as np
import pandas as pd
from scipy.special import expit
import incidentlens_controlled_stream as original
from incidentlens.evaluation.provenance import digest_file, write_json_atomic

CONFIG = HERE/'nonlinear_protocol.json'
ORIGIN, DAY, h = original.ORIGIN, original.DAY, original.h
settings = original.settings
MISSING = -1000000000000000


def nonlinear_probability(x, protocol):
    x = np.asarray(x)
    return expit(protocol['truth_linear_coefficient']*x
                 + protocol['truth_tanh_coefficient']*np.tanh(protocol['truth_tanh_scale']*x))


def generate(protocol, spec):
    """Adapt original RNG skeleton and rebuild every outcome-dependent field.

    The original first/decision/deadline/follow-up candidates and drop draws are
    unchanged. Replacing y alone would leave contradictory terminal times.
    Therefore both candidate terminal times, the chosen terminal, administrative
    time and pre-terminal follow-up retention are explicitly reconstructed.
    """
    cases = original.generate(protocol, spec).copy()
    rng = np.random.default_rng(spec['seed'])
    for split, size in [('calibration', protocol['n_calibration']), ('test', protocol['n_test'])]:
        x, u = rng.normal(size=size), rng.random((size, 9))
        ix = cases.index[cases.split.eq(split)]
        assert np.array_equal(x, cases.loc[ix, 'x'])
        truth = nonlinear_probability(x, protocol)
        y = (u[:, 0] < truth).astype(int)
        decision = cases.loc[ix, 'decision_sec'].to_numpy()
        deadline = cases.loc[ix, 'deadline_sec'].to_numpy()
        negative = decision + 1 + (u[:, 2]*(protocol['horizon_hours']*3600-1)).astype(np.int64)
        positive = deadline + ((.5+u[:, 3])*spec['delay_days']*DAY).astype(np.int64)
        terminal = np.where(y == 1, positive, negative)
        followup = cases.loc[ix, 'followup_sec'].to_numpy()
        for column, values in dict(p_true=truth, y_true=y, terminal_sec=terminal,
                                   admin_sec=terminal+((.5+2.5*u[:, 5])*DAY).astype(np.int64),
                                   followup_kept=(u[:, 7] >= spec['drop'])&(followup < terminal)).items():
            cases.loc[ix, column] = values
    assert np.array_equal(cases.y_true, cases.terminal_sec.gt(cases.deadline_sec).astype(int))
    return cases


def source_paths(config=CONFIG):
    return [Path(__file__), HERE/'verify_nonlinear.py', HERE/'test_nonlinear.py', config,
            ROOT/'scripts/incidentlens_controlled_stream.py', ROOT/'scripts/incidentlens_horizon_v3.py',
            ROOT/'src/incidentlens/evaluation/provenance.py']


def create_run(out, protocol, config=CONFIG):
    if out.exists():
        raise ValueError('Choose a new immutable output directory')
    assert len(list(settings(protocol))) == protocol['expected_contexts']
    manifest = dict(protocol=protocol,
                    sources={str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p): digest_file(p)
                             for p in source_paths(config)},
                    runtime=h.runtime_signature(), oracle_scope=protocol['oracle_scope'])
    out.mkdir(parents=True); (out/'streams').mkdir()
    write_json_atomic(out/'manifest.json', manifest)
    write_json_atomic(out/'STARTED.json', dict(manifest_sha256=digest_file(out/'manifest.json')))
    return manifest


def run(out, protocol):
    contexts, metrics, contrasts, pools, hashes = [], [], [], [], {}
    for spec in settings(protocol):
        cases = generate(protocol, spec)
        events = original.event_rows(cases, protocol)
        observed = original.reconstruct_with_study(events, cases, protocol).reindex(cases.index)
        cal, test = cases.split.eq('calibration'), cases.split.eq('test')
        known_test = test & observed.y.notna()
        mask_by_rule = {r: cal & h.available_mask(observed, ORIGIN, r) for r in h.RULES}
        mask_by_rule['oracle_mature'] = cal & cases.deadline_sec.lt(0)
        maps, pred = {}, cases.loc[test, ['y_true', 'p_true', 'p_raw']].copy()
        pred['p_oracle_probability'] = pred.p_true
        cases['observed_y'] = observed.y.fillna(-1).to_numpy(int)
        for column, target in [('first_terminal_at', 'observed_terminal_sec'), ('witness_at', 'observed_witness_sec'), ('label_available_at', 'observed_available_sec')]:
            cases[target] = (observed[column]-ORIGIN).dt.total_seconds().fillna(MISSING).to_numpy(np.int64)
        predictions = {'raw': cases.p_raw.to_numpy(), 'oracle_probability': cases.p_true.to_numpy()}
        for rule, mask in mask_by_rule.items():
            ids = cases.index[mask]
            labels = cases.loc[ids, 'y_true'].to_numpy(int) if rule == 'oracle_mature' else observed.loc[ids, 'y'].to_numpy(int)
            cp, meta = h.sigmoid(labels, cases.loc[ids, 'p_raw'].to_numpy(), cases.p_raw.to_numpy())
            maps[rule] = dict(**meta, ids=ids.tolist())
            pools.append(dict(**spec, rule=rule, n=len(ids), positives=int(labels.sum()),
                              true_positives=int(cases.loc[ids, 'y_true'].sum()),
                              observed_label_errors=int(np.sum(labels != cases.loc[ids, 'y_true'].to_numpy())), status=meta['status']))
            if cp is not None:
                predictions['cal_'+rule] = cp
                pred['p_cal_'+rule] = cp[test.to_numpy()]
        for population, mask in [('all_truth', test), ('observed_known_truth', known_test)]:
            y, true_p = cases.loc[mask, 'y_true'].to_numpy(int), cases.loc[mask, 'p_true'].to_numpy()
            obs_y = observed.loc[mask, 'y'].to_numpy(int) if population == 'observed_known_truth' else None
            for variant in protocol['variants']:
                status = 'ok' if variant in predictions else maps[variant[4:]]['status']
                row = dict(**spec, population=population, variant=variant, status=status)
                if status == 'ok':
                    row.update(original.prediction_metrics(y, predictions[variant][mask.to_numpy()], true_p, obs_y, population == 'all_truth'))
                metrics.append(row)
            for reference in ['terminal_observed', 'trace_complete', 'oracle_mature']:
                a, b = 'cal_horizon_witness', 'cal_'+reference
                row = dict(**spec, population=population, reference=reference,
                           status='ok' if a in predictions and b in predictions and len(y) else 'unsupported_comparison',
                           n=None, delta_brier=None, delta_expected_brier=None)
                if row['status'] == 'ok':
                    pa, pb = predictions[a][mask.to_numpy()], predictions[b][mask.to_numpy()]
                    row.update(n=len(y), delta_brier=float(np.mean((pa-y)**2-(pb-y)**2)),
                               delta_expected_brier=float(np.mean((pa-true_p)**2-(pb-true_p)**2)) if population == 'all_truth' else None)
                contrasts.append(row)
        contexts.append(dict(**spec, n_cases=len(cases), n_events=len(events), n_test=int(test.sum()),
                             raw_score_clipped=int(((cases.p_raw <= 1e-6)|(cases.p_raw >= 1-1e-6)).sum()),
                             test_known=int(known_test.sum()), test_label_errors=int(np.sum(cases.loc[known_test, 'y_true'].to_numpy()!=observed.loc[known_test, 'y'].to_numpy(int))),
                             calibration_mature=int(mask_by_rule['oracle_mature'].sum())))
        for suffix, frame, index in [('cases.csv.gz', cases, True), ('events.csv.gz', events, False), ('predictions.csv.gz', pred, True)]:
            path = out/'streams'/f'{spec["key"]}.{suffix}'
            frame.to_csv(path, index=index, compression='gzip'); hashes[str(path.relative_to(out))] = digest_file(path)
        path = out/'streams'/f'{spec["key"]}.maps.json'
        write_json_atomic(path, maps); hashes[str(path.relative_to(out))] = digest_file(path)
        if len(contexts)%20 == 0:
            print('Completed nonlinear contexts:', len(contexts), flush=True)
    for name, rows in [('contexts', contexts), ('metrics', metrics), ('contrasts', contrasts), ('cohorts', pools)]:
        path=out/f'{name}.csv'; pd.DataFrame(rows).to_csv(path, index=False); hashes[path.name] = digest_file(path)
    write_json_atomic(out/'result_hashes.json', hashes)
    write_json_atomic(out/'COMPLETE.json', dict(contexts=len(contexts), metric_rows=len(metrics), contrast_rows=len(contrasts), cohort_rows=len(pools), classifier_fits=0))


def estimate(values):
    values = np.asarray(values, float)
    return dict(n=len(values), mean=float(values.mean()) if len(values) else None,
                sd=float(values.std(ddof=1)) if len(values)>1 else None,
                mcse=float(values.std(ddof=1)/np.sqrt(len(values))) if len(values)>1 else None,
                minimum=float(values.min()) if len(values) else None, maximum=float(values.max()) if len(values) else None,
                negative=int((values < 0).sum()), zero=int((values == 0).sum()), positive=int((values > 0).sum()))


def summary_frames(out, protocol):
    """Deterministic all-cell exports; overall uncertainty clusters by seed."""
    metrics, cohorts = [pd.read_csv(out/f'{n}.csv', float_precision='round_trip') for n in ['metrics', 'cohorts']]
    primary = metrics[metrics.population.eq('all_truth')]
    factors = ['delay_days', 'wait_hours', 'drop']
    metric_rows, paired_rows = [], []
    for keys, group in primary.groupby(factors, sort=False):
        for variant, g in group.groupby('variant', sort=False):
            good = g[g.status.eq('ok')]
            for loss in ['brier', 'expected_brier_true', 'probability_mse']:
                metric_rows.append(dict(zip(factors, keys), variant=variant, loss=loss, attempts=len(g), supported=len(good), **estimate(good[loss])))
        pivot = group[group.status.eq('ok')].pivot(index='seed', columns='variant', values=['brier', 'expected_brier_true'])
        for a, b in [('cal_horizon_witness','cal_terminal_observed'), ('cal_horizon_witness','cal_trace_complete'),
                     ('cal_horizon_witness','cal_oracle_mature'), ('cal_horizon_witness','raw'),
                     ('cal_oracle_mature','oracle_probability')]:
            for loss in ['brier', 'expected_brier_true']:
                d = (pivot[loss][a]-pivot[loss][b]).dropna() if a in pivot[loss] and b in pivot[loss] else pd.Series(dtype=float)
                paired_rows.append(dict(zip(factors, keys), a=a, b=b, loss=loss, attempts=len(protocol['seeds']), **estimate(d)))
    overall = []
    for variant, group in primary.groupby('variant', sort=False):
        for loss in ['brier', 'expected_brier_true', 'probability_mse']:
            good = group[group.status.eq('ok')]
            per_seed = good.groupby('seed')[loss].mean()
            overall.append(dict(variant=variant, loss=loss, attempts=len(group), supported=len(good), aggregation='mean across available eight factor cells within each seed, then across seeds', **estimate(per_seed)))
    paired_overall = []
    indexed = primary[primary.status.eq('ok')].pivot(index=['seed']+factors, columns='variant', values=['brier','expected_brier_true'])
    for a,b in [('cal_horizon_witness','cal_terminal_observed'), ('cal_horizon_witness','cal_trace_complete'),
                ('cal_horizon_witness','cal_oracle_mature'), ('cal_horizon_witness','raw'), ('cal_oracle_mature','oracle_probability')]:
        for loss in ['brier', 'expected_brier_true']:
            delta = (indexed[loss][a]-indexed[loss][b]).dropna() if a in indexed[loss] and b in indexed[loss] else pd.Series(dtype=float)
            per_seed = delta.groupby('seed').mean() if len(delta) else delta
            paired_overall.append(dict(a=a,b=b,loss=loss,supported_contexts=len(delta), **estimate(per_seed)))
    return {'factor_metrics.csv':pd.DataFrame(metric_rows), 'factor_contrasts.csv':pd.DataFrame(paired_rows),
            'overall_metrics.csv':pd.DataFrame(overall), 'overall_contrasts.csv':pd.DataFrame(paired_overall),
            'metric_status_counts.csv':metrics.groupby(['population','variant','status']).size().reset_index(name='rows'),
            'pool_status_counts.csv':cohorts.groupby(['rule','status']).size().reset_index(name='rows')}


def summarize(out, protocol):
    assert json.loads((out/'verification.json').read_text())['all_checks_passed']
    assert not (out/'summary.json').exists(), 'Keep summary outputs immutable'
    frames = summary_frames(out, protocol)
    for name, frame in frames.items():
        assert not (out/name).exists(), name
        frame.to_csv(out/name, index=False)
    summary = dict(scope=protocol['status'], contexts=protocol['expected_contexts'],
                   factor_cells=len(protocol['positive_delay_days'])*len(protocol['followup_mean_hours'])*len(protocol['nonterminal_drop']),
                   independent_seeds=len(protocol['seeds']), classifier_fits=0,
                   interpretation=protocol['oracle_scope'], replications=protocol['replications'],
                   overall_metrics=frames['overall_metrics.csv'].astype(object).where(pd.notna(frames['overall_metrics.csv']),None).to_dict(orient='records'),
                   overall_contrasts=frames['overall_contrasts.csv'].astype(object).where(pd.notna(frames['overall_contrasts.csv']),None).to_dict(orient='records'),
                   outputs={name:digest_file(out/name) for name in frames},
                   inputs={name:digest_file(out/name) for name in ['manifest.json','verification.json','metrics.csv','contrasts.csv','cohorts.csv','contexts.csv','result_hashes.json']})
    write_json_atomic(out/'summary.json', summary)


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--out', type=Path, default=HERE/'outputs_nonlinear')
    parser.add_argument('--summarize', action='store_true')
    args=parser.parse_args(); protocol=json.loads(CONFIG.read_text())
    out=args.out.resolve()
    assert out.is_relative_to(HERE), 'Keep all new results in the calibration study directory'
    if args.summarize:
        summarize(out, protocol)
    else:
        create_run(out, protocol); run(out, protocol)


if __name__ == '__main__':
    main()
