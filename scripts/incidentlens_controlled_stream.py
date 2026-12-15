"""Known-truth mechanism/contract stress test; no public data or classifier fits."""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]
import numpy as np
import pandas as pd
from scipy.special import expit

import incidentlens_horizon_v3 as h
from incidentlens.data.loader import RawIncidentEventLog
from incidentlens.evaluation.provenance import digest_file, write_json_atomic

CONFIG = ROOT / 'configs/incidentlens_controlled_stream_20261117.json'
ORIGIN = pd.Timestamp('2020-01-01')
DAY = 86400


def settings(protocol):
    for regime, delay, wait, drop, seed in itertools.product(
            protocol['regimes'], protocol['positive_delay_days'], protocol['followup_mean_hours'],
            protocol['nonterminal_drop'], protocol['seeds']):
        key = f'{regime}_d{delay}_w{wait}_m{int(drop*100)}_s{seed}'
        yield dict(key=key, regime=regime, delay_days=delay, wait_hours=wait, drop=drop, seed=seed)


def fixed_score(x):
    return expit(.8 * np.asarray(x) - .3)


def generate(protocol, spec):
    """Integer timestamps and shared random numbers permit exact reconstruction."""
    rng = np.random.default_rng(spec['seed'])
    frames = []
    for split, size in [('calibration', protocol['n_calibration']), ('test', protocol['n_test'])]:
        x = rng.normal(size=size)
        u = rng.random((size, 9))
        shift = protocol['test_logit_shift'][spec['regime']] if split == 'test' else 0.
        truth_p = expit(x + shift)
        y = (u[:, 0] < truth_p).astype(int)
        start, stop = ((-90*DAY, -60*DAY) if spec['regime'] == 'fully_matured' else (-30*DAY, 0)) if split == 'calibration' else (0, 30*DAY)
        arrival = start + (u[:, 1] * (stop - start)).astype(np.int64)
        decision = arrival + int(protocol['decision_hours'] * 3600)
        deadline = decision + int(protocol['horizon_hours'] * 3600)
        negative = decision + 1 + (u[:, 2] * (protocol['horizon_hours']*3600 - 1)).astype(np.int64)
        positive = deadline + ((.5 + u[:, 3]) * spec['delay_days'] * DAY).astype(np.int64)
        terminal = np.where(y == 1, positive, negative)
        followup = deadline + 1 + (-np.log1p(-u[:, 4]) * spec['wait_hours'] * 3600).astype(np.int64)
        admin = terminal + ((.5 + 2.5*u[:, 5])*DAY).astype(np.int64)
        frames.append(pd.DataFrame(dict(
            incident_id=[('c' if split == 'calibration' else 't')+f'{i:05}' for i in range(size)],
            split=split, x=x, p_true=truth_p, p_raw=fixed_score(x), y_true=y,
            arrival_sec=arrival, decision_sec=decision, deadline_sec=deadline,
            terminal_sec=terminal, followup_sec=followup, admin_sec=admin,
            terminal_kept=u[:, 6] >= protocol['terminal_drop'][spec['regime']],
            followup_kept=(u[:, 7] >= spec['drop']) & (followup < terminal),
            admin_kept=u[:, 8] >= spec['drop'])))
    return pd.concat(frames, ignore_index=True).set_index('incident_id')


def event_rows(cases, protocol):
    rows = []
    for kind, time, mask in [('First', 'arrival_sec', np.ones(len(cases), bool)),
                             ('Followup', 'followup_sec', cases.followup_kept),
                             ('Terminal', 'terminal_sec', cases.terminal_kept),
                             ('Administrative', 'admin_sec', cases.admin_kept)]:
        chosen = cases.loc[mask]
        rows.append(pd.DataFrame(dict(incident_id=chosen.index, time_sec=chosen[time].to_numpy(), event_kind=kind)))
    events = pd.concat(rows, ignore_index=True).sort_values(['incident_id', 'time_sec', 'event_kind'], kind='mergesort')
    events = events.loc[events.time_sec.le(protocol['observation_export_end_days'] * DAY)].copy()
    events['event_idx'] = events.groupby('incident_id', sort=False).cumcount()
    return events.reset_index(drop=True)


def reconstruct_with_study(events, cases, protocol):
    ev = events.copy()
    ev['sys_updated_at'] = ORIGIN + pd.to_timedelta(ev.time_sec, unit='s')
    ev['opened_at'] = ORIGIN + pd.to_timedelta(ev.incident_id.map(cases.arrival_sec), unit='s')
    ev['incident_state'] = ev.event_kind
    raw = RawIncidentEventLog(ev, 'controlled_stream', 'synthetic', {}, len(cases), len(ev))
    return h.observed_cases(raw, ['Terminal'], protocol['horizon_hours'], protocol['decision_hours'])


def prediction_metrics(y, p, truth_p, observed_y=None, all_truth=True):
    if not len(y):
        return dict(n=0, brier=None, expected_brier_true=None, probability_mse=None,
                    mean_probability=None, prevalence=None, apparent_observed_brier=None)
    expected = truth_p*(1-p)**2 + (1-truth_p)*p**2
    return dict(n=len(y), brier=float(np.mean((p-y)**2)), expected_brier_true=float(expected.mean()) if all_truth else None,
                probability_mse=float(np.mean((p-truth_p)**2)) if all_truth else None, mean_probability=float(p.mean()),
                prevalence=float(np.mean(y)),
                apparent_observed_brier=float(np.mean((p-observed_y)**2)) if observed_y is not None else None)


def run(out, protocol):
    contexts, metrics, contrasts, pools = [], [], [], []
    result_files = {}
    for spec in settings(protocol):
        cases = generate(protocol, spec)
        events = event_rows(cases, protocol)
        observed = reconstruct_with_study(events, cases, protocol).reindex(cases.index)
        cal = cases.split.eq('calibration')
        test = cases.split.eq('test')
        known_test = test & observed.y.notna()
        mask_by_rule = {r: cal & h.available_mask(observed, ORIGIN, r) for r in h.RULES}
        mask_by_rule['oracle_mature'] = cal & cases.deadline_sec.lt(0)
        masks = {'all_truth': test, 'observed_known_truth': known_test}
        maps, pred = {}, cases.loc[test, ['y_true', 'p_true', 'p_raw']].copy()
        pred['p_oracle_probability'] = pred.p_true
        cases['observed_y'] = observed.y.fillna(-1).to_numpy(int)
        for col, target in [('first_terminal_at', 'observed_terminal_sec'), ('witness_at', 'observed_witness_sec'), ('label_available_at', 'observed_available_sec')]:
            values = (observed[col] - ORIGIN).dt.total_seconds()
            cases[target] = values.fillna(-1000000000000000).to_numpy(np.int64)
        rule_predictions = {'raw': cases.p_raw.to_numpy(), 'oracle_probability': cases.p_true.to_numpy()}
        for rule, mask in mask_by_rule.items():
            ids = cases.index[mask]
            labels = cases.loc[ids, 'y_true'].to_numpy(int) if rule == 'oracle_mature' else observed.loc[ids, 'y'].to_numpy(int)
            cp, meta = h.sigmoid(labels, cases.loc[ids, 'p_raw'].to_numpy(), cases.p_raw.to_numpy())
            maps[rule] = dict(**meta, ids=ids.tolist())
            pools.append(dict(**spec, rule=rule, n=len(ids), positives=int(labels.sum()),
                              true_positives=int(cases.loc[ids, 'y_true'].sum()),
                              observed_label_errors=int(np.sum(labels != cases.loc[ids, 'y_true'].to_numpy())), status=meta['status']))
            if cp is not None:
                rule_predictions['cal_' + rule] = cp
                pred['p_cal_' + rule] = cp[test.to_numpy()]
        for population, mask in masks.items():
            y = cases.loc[mask, 'y_true'].to_numpy(int)
            true_p = cases.loc[mask, 'p_true'].to_numpy()
            obs_y = observed.loc[mask, 'y'].to_numpy(int) if population == 'observed_known_truth' else None
            for variant in protocol['variants']:
                status = 'ok' if variant in rule_predictions else maps[variant[4:]]['status']
                row = dict(**spec, population=population, variant=variant, status=status)
                if status == 'ok':
                    pp = rule_predictions[variant][mask.to_numpy()]
                    row.update(prediction_metrics(y, pp, true_p, obs_y, population == 'all_truth'))
                metrics.append(row)
            witness = 'cal_horizon_witness'
            for reference in ['terminal_observed', 'trace_complete', 'oracle_mature']:
                ref = 'cal_' + reference
                row = dict(**spec, population=population, reference=reference,
                           status='ok' if witness in rule_predictions and ref in rule_predictions and len(y) else 'unsupported_comparison',
                           n=None, delta_brier=None, delta_expected_brier=None)
                if row['status'] == 'ok':
                    a, b = [rule_predictions[k][mask.to_numpy()] for k in [witness, ref]]
                    row.update(n=len(y), delta_brier=float(np.mean((a-y)**2-(b-y)**2)),
                               delta_expected_brier=float(np.mean((a-true_p)**2-(b-true_p)**2)) if population == 'all_truth' else None)
                contrasts.append(row)
        contexts.append(dict(**spec, n_cases=len(cases), n_events=len(events), n_test=int(test.sum()),
                             test_known=int(known_test.sum()),
                             test_label_errors=int(np.sum(cases.loc[known_test, 'y_true'].to_numpy()!=observed.loc[known_test, 'y'].to_numpy(int))),
                             calibration_mature=int(mask_by_rule['oracle_mature'].sum())))
        key = spec['key']
        for suffix, frame, index in [('cases.csv.gz', cases, True), ('events.csv.gz', events, False), ('predictions.csv.gz', pred, True)]:
            path = out / 'streams' / f'{key}.{suffix}'
            frame.to_csv(path, index=index, compression='gzip')
            result_files[str(path.relative_to(out))] = digest_file(path)
        write_json_atomic(out / 'streams' / f'{key}.maps.json', maps)
        result_files[f'streams/{key}.maps.json'] = digest_file(out / 'streams' / f'{key}.maps.json')
        if len(contexts) % 40 == 0:
            print('Completed controlled contexts:', len(contexts), flush=True)
    for name, rows in [('contexts', contexts), ('metrics', metrics), ('contrasts', contrasts), ('cohorts', pools)]:
        path = out / f'{name}.csv'; pd.DataFrame(rows).to_csv(path, index=False)
        result_files[path.name] = digest_file(path)
    write_json_atomic(out / 'result_hashes.json', result_files)
    write_json_atomic(out / 'COMPLETE.json', dict(contexts=len(contexts), metric_rows=len(metrics),
                                                 contrast_rows=len(contrasts), cohort_rows=len(pools), classifier_fits=0))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', default='outputs/incidentlens_controlled_stream_20261117')
    args = parser.parse_args()
    out = ROOT / args.out
    if out.exists():
        raise ValueError('Choose a new immutable output directory')
    protocol = json.loads(CONFIG.read_text())
    assert len(list(settings(protocol))) == protocol['expected_contexts']
    sources = [Path(__file__), ROOT/'scripts/verify_incidentlens_controlled_stream.py',
               ROOT/'tests/test_incidentlens_controlled_stream.py', ROOT/'scripts/incidentlens_horizon_v3.py',
               ROOT/'src/incidentlens/evaluation/provenance.py', CONFIG]
    manifest = dict(protocol=protocol, sources={str(f.relative_to(ROOT)): digest_file(f) for f in sources},
                    runtime=h.runtime_signature(), oracle_scope=protocol['oracle_scope'])
    out.mkdir(parents=True); (out/'streams').mkdir()
    write_json_atomic(out/'manifest.json', manifest)
    write_json_atomic(out/'STARTED.json', dict(manifest_sha256=digest_file(out/'manifest.json')))
    run(out, protocol)


if __name__ == '__main__':
    main()
