"""Known-truth timer admission, including omitted terminals and silent truncation."""
from pathlib import Path
import argparse
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]
import numpy as np
import pandas as pd
import incidentlens_controlled_stream as base
import incidentlens_horizon_v3 as h
from incidentlens.evaluation.provenance import digest_file, write_json_atomic

CONFIG = ROOT / 'configs/incidentlens_calendar_maturity_20261118.json'
TIMERS = ['calendar_naive', 'calendar_certified']
RULES = [*h.RULES, 'oracle_mature', *TIMERS]


def sources(config):
    paths = [config, ROOT / json.loads(config.read_text())['base_protocol']]
    paths += [ROOT / 'scripts' / n for n in ['incidentlens_calendar_maturity.py',
        'verify_incidentlens_calendar_maturity.py', 'incidentlens_controlled_stream.py',
        'verify_incidentlens_controlled_stream.py', 'incidentlens_horizon_v3.py', 'run_incidentlens_audit.py']]
    paths += [ROOT / 'tests/test_incidentlens_calendar_maturity.py', ROOT / 'src/incidentlens/evaluation/provenance.py']
    return paths


def timer_labels(cases, events, coverage, cutoff=0):
    prefix = events[events.time_sec.lt(cutoff)]
    terminal = prefix[prefix.event_kind.eq('Terminal')].groupby('incident_id').time_sec.min().reindex(cases.index)
    first = prefix.groupby('incident_id').time_sec.min().reindex(cases.index)
    eligible = cases.split.eq('calibration') & cases.deadline_sec.lt(cutoff)
    eligible &= first.le(cases.decision_sec) & ~terminal.le(cases.decision_sec)
    negative = terminal.le(cases.deadline_sec)
    labels = pd.Series(-1, index=cases.index, dtype=int)
    labels.loc[eligible] = (~negative[eligible]).astype(int)
    naive = eligible
    certified = eligible & (negative | coverage.clip(upper=cutoff).ge(cases.deadline_sec))
    return labels, {'calendar_naive': naive, 'calendar_certified': certified}


def truncate(cases, events, protocol, seed):
    ids = cases.index[cases.split.eq('calibration')]
    rng = np.random.default_rng(seed + protocol['stress']['seed_offset'])
    chosen = set(rng.permutation(ids)[:int(len(ids)*protocol['stress']['truncation_fraction'])])
    selected = cases.index.isin(chosen)
    coverage = pd.Series(protocol['_base']['observation_export_end_days']*86400, index=cases.index)
    coverage.loc[selected] = (cases.loc[selected, 'decision_sec'] + np.floor(
        (cases.loc[selected, 'deadline_sec']-cases.loc[selected, 'decision_sec']) *
        protocol['stress']['coverage_horizon_fraction']).astype(np.int64))
    kept = events.time_sec.le(events.incident_id.map(coverage))
    out = events.loc[kept].copy().reset_index(drop=True)
    out['event_idx'] = out.groupby('incident_id', sort=False).cumcount()
    return out, coverage, selected


def fit_all(cases, events, coverage, protocol):
    observed = base.reconstruct_with_study(events, cases, protocol['_base']).reindex(cases.index)
    common = cases.split.eq('calibration')
    masks = {r: common & h.available_mask(observed, base.ORIGIN, r) for r in h.RULES}
    masks['oracle_mature'] = common & cases.deadline_sec.lt(0)
    timer_y, timers = timer_labels(cases, events, coverage)
    masks.update(timers)
    maps, probabilities, labels = {}, {}, {}
    test = cases.split.eq('test')
    for rule, mask in masks.items():
        ids = cases.index[mask]
        y = (cases.loc[ids, 'y_true'].to_numpy(int) if rule == 'oracle_mature' else
             timer_y.loc[ids].to_numpy(int) if rule in TIMERS else observed.loc[ids, 'y'].to_numpy(int))
        pred, meta = h.sigmoid(y, cases.loc[ids, 'p_raw'].to_numpy(), cases.loc[test, 'p_raw'].to_numpy())
        maps[rule] = dict(**meta, ids=ids.tolist())
        labels[rule] = y
        if pred is not None:
            probabilities['cal_'+rule] = pred
    return observed, timer_y, masks, maps, probabilities, labels


def run(out, protocol, base_protocol):
    p = dict(protocol, _base=base_protocol)
    directory = ROOT / p['base_run']
    contexts, metrics, contrasts, cohorts, hashes = [], [], [], [], {}
    for spec in base.settings(base_protocol):
        key = spec['key']
        read = lambda suffix: pd.read_csv(directory/'streams'/f'{key}.{suffix}', float_precision='round_trip')
        cases = read('cases.csv.gz').set_index('incident_id')
        events = read('events.csv.gz')
        stress = p['stress']
        arms = ['base']
        if (spec['regime'], spec['delay_days'], spec['wait_hours'], spec['drop']) == (
                stress['regime'], stress['positive_delay_days'], stress['followup_mean_hours'], stress['nonterminal_drop']):
            arms.append('silent_truncation')
        for arm in arms:
            context_key = key + '__' + arm
            if arm == 'silent_truncation':
                arm_events, coverage, truncated = truncate(cases, events, p, spec['seed'])
            else:
                arm_events = events
                coverage = pd.Series(base_protocol['observation_export_end_days']*86400, index=cases.index)
                truncated = np.zeros(len(cases), bool)
            observed, timer_y, masks, maps, predictions, labels = fit_all(cases, arm_events, coverage, p)
            test = cases.split.eq('test')
            pred = cases.loc[test, ['y_true','p_true','p_raw']].copy()
            pred['p_oracle_probability'] = pred.p_true
            for name, values in predictions.items():
                pred[name] = values
            predictions.update(raw=pred.p_raw.to_numpy(), oracle_probability=pred.p_true.to_numpy())
            fields = dict(**spec, arm=arm, context_key=context_key)
            label_frame = cases[['split','decision_sec','deadline_sec','y_true','p_raw']].copy()
            label_frame['coverage_end_sec'] = coverage
            label_frame['coverage_certified_until_sec'] = coverage.clip(upper=0)
            label_frame['truncated'] = truncated
            label_frame['calendar_y'] = timer_y
            label_frame['observed_y'] = observed.y.fillna(-1).astype(int)
            for rule, mask in masks.items():
                ids = cases.index[mask]
                label_frame['admitted_'+rule] = mask
                y = labels[rule]
                cohorts.append(dict(**fields, rule=rule, n=len(ids), positives=int(y.sum()),
                    true_positives=int(cases.loc[ids,'y_true'].sum()),
                    label_errors=int(np.sum(y != cases.loc[ids,'y_true'].to_numpy())), status=maps[rule]['status']))
            for population in p['populations']:
                selected = np.ones(len(pred), bool) if population == 'all_truth' else observed.loc[pred.index, 'y'].notna().to_numpy()
                y, truth = pred.y_true.to_numpy()[selected], pred.p_true.to_numpy()[selected]
                observed_y = observed.loc[pred.index, 'y'].to_numpy()[selected]
                for variant in p['variants']:
                    supported = variant in predictions
                    status = 'ok' if supported else maps[variant[4:]]['status']
                    row = dict(**fields, population=population, variant=variant, status=status,
                        n=None, brier=None, expected_brier=None, apparent_observed_brier=None)
                    if supported:
                        probability = predictions[variant][selected]
                        row.update(n=len(y), brier=float(np.mean((probability-y)**2)) if len(y) else None,
                            expected_brier=float(np.mean(truth*(1-probability)**2+(1-truth)*probability**2)) if population=='all_truth' and len(y) else None,
                            apparent_observed_brier=float(np.mean((probability-observed_y)**2)) if population!='all_truth' and len(y) else None)
                    metrics.append(row)
                for timer in TIMERS:
                    for reference in ['horizon_witness','terminal_observed','oracle_mature']:
                        a, b = 'cal_'+timer, 'cal_'+reference
                        row = dict(**fields, population=population, timer=timer, reference=reference,
                            status='ok' if a in predictions and b in predictions and len(y) else 'unsupported_comparison',
                            n=None, delta_brier=None, delta_expected_brier=None)
                        if row['status']=='ok':
                            pa, pb = predictions[a][selected], predictions[b][selected]
                            row.update(n=len(y), delta_brier=float(np.mean((pa-y)**2-(pb-y)**2)),
                                delta_expected_brier=float(np.mean((pa-truth)**2-(pb-truth)**2)) if population=='all_truth' else None)
                        contrasts.append(row)
            contexts.append(dict(**fields, n_cases=len(cases), n_test=int(test.sum()), n_events=len(arm_events),
                known_test=int(observed.loc[pred.index,'y'].notna().sum()), truncated_calibration=int(np.sum(truncated)),
                terminal_completeness_violated=spec['regime']=='terminal_omission'))
            for suffix, frame in [('labels.csv.gz',label_frame),('predictions.csv.gz',pred)]:
                path=out/'streams'/f'{context_key}.{suffix}';frame.to_csv(path,index=True,compression='gzip')
                hashes[str(path.relative_to(out))]=digest_file(path)
            path=out/'streams'/f'{context_key}.maps.json';write_json_atomic(path,maps);hashes[str(path.relative_to(out))]=digest_file(path)
            if arm=='silent_truncation':
                path=out/'streams'/f'{context_key}.events.csv.gz';arm_events.to_csv(path,index=False,compression='gzip');hashes[str(path.relative_to(out))]=digest_file(path)
        if len(contexts)%80==0:
            print('Timer contexts completed:',len(contexts),flush=True)
    assert len(contexts)==p['expected_base_contexts']+p['expected_truncation_contexts']
    for name, rows in [('contexts',contexts),('metrics',metrics),('contrasts',contrasts),('cohorts',cohorts)]:
        path=out/(name+'.csv');pd.DataFrame(rows).to_csv(path,index=False);hashes[path.name]=digest_file(path)
    write_json_atomic(out/'result_hashes.json',hashes)
    write_json_atomic(out/'COMPLETE.json',dict(contexts=len(contexts),metric_rows=len(metrics),
        contrast_rows=len(contrasts),cohort_rows=len(cohorts),classifier_fits=0,calibration_map_attempts=6*len(contexts)))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--protocol',type=Path,default=CONFIG);args=parser.parse_args()
    out=args.out.resolve();config=args.protocol.resolve();p=json.loads(config.read_text())
    bp=json.loads((ROOT/p['base_protocol']).read_text());assert not out.exists(),'Choose a new immutable run directory'
    assert len(list(base.settings(bp)))==p['expected_base_contexts']
    assert len(bp['seeds'])==p['expected_truncation_contexts']
    original=ROOT/p['base_run'];base_files=[original/n for n in ['manifest.json','STARTED.json','COMPLETE.json','result_hashes.json']]
    for spec in base.settings(bp):
        base_files += [original/'streams'/f"{spec['key']}.{suffix}" for suffix in ['cases.csv.gz','events.csv.gz','predictions.csv.gz','maps.json']]
    out.mkdir(parents=True);(out/'streams').mkdir();(out/'frozen_sources').mkdir()
    inventory={str(f.relative_to(ROOT)) if f.is_relative_to(ROOT) else str(f):digest_file(f) for f in sources(config)}
    for f in sources(config):
        (out/'frozen_sources'/f.name).write_bytes(f.read_bytes())
    manifest=dict(protocol=p,protocol_path=str(config.relative_to(ROOT)) if config.is_relative_to(ROOT) else str(config),
        protocol_sha256=digest_file(config),source_hashes=inventory,runtime=h.runtime_signature(),
        base_inputs={str(f.relative_to(ROOT)) if f.is_relative_to(ROOT) else str(f):digest_file(f) for f in base_files})
    write_json_atomic(out/'manifest.json',manifest);write_json_atomic(out/'STARTED.json',dict(manifest_sha256=digest_file(out/'manifest.json')))
    run(out,p,bp)


if __name__=='__main__':main()
