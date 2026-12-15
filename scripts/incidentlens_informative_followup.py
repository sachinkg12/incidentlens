"""Matched score-by-outcome follow-up control, with no new classifier fits."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'scripts')]
import numpy as np
import pandas as pd
from scipy.special import expit
import incidentlens_controlled_stream as base
import incidentlens_horizon_v3 as h
from incidentlens.evaluation.provenance import digest_file, write_json_atomic

CONFIG = ROOT/'configs/incidentlens_informative_followup_20261118.json'
RULES = [*h.RULES, 'oracle_mature']


def base_protocol(protocol):
    result = json.loads((ROOT/protocol['base_protocol']).read_text())
    result['n_calibration'] = protocol['n_calibration']
    result['n_test'] = protocol['n_test']
    assert result['terminal_drop'][protocol['base_regime']] == protocol['terminal_drop'] == 0
    assert result['test_logit_shift'][protocol['base_regime']] == 0
    assert protocol['expected_event_contexts'] == len(protocol['seeds'])*len(protocol['betas'])
    assert protocol['expected_statistical_controls'] == protocol['expected_event_contexts']
    assert protocol['stratum_days'] == 7 and protocol['followup_seconds_after_deadline'] >= 1
    assert 0 <= protocol['selection_fraction'] <= 1
    return result


def spec_for(protocol, seed):
    return dict(regime=protocol['base_regime'], delay_days=protocol['positive_delay_days'],
                wait_hours=protocol['followup_mean_hours'], drop=protocol['nonterminal_drop'], seed=seed)


def cutoff_pools(cases, observed):
    cal = cases.split.eq('calibration')
    pools = {rule: cases.index[cal & h.available_mask(observed, base.ORIGIN, rule)] for rule in h.RULES}
    pools['oracle_mature'] = cases.index[cal & cases.deadline_sec.lt(0)]
    return pools


def selection_frame(cases, observed, protocol, seed):
    """Freeze candidates and shared random numbers ONCE, before any beta arm."""
    common = h.available_mask(observed, base.ORIGIN, 'horizon_witness')
    eligible = (cases.split.eq('calibration') & cases.y_true.eq(1) &
                cases.deadline_sec.add(protocol['followup_seconds_after_deadline']).lt(0) &
                cases.terminal_sec.ge(0) & ~common)
    result = cases.loc[eligible, ['arrival_sec', 'deadline_sec', 'terminal_sec', 'x', 'p_raw']].copy()
    result['stratum'] = np.floor_divide(result.arrival_sec, protocol['stratum_days']*base.DAY)
    result['raw_logit'] = .8*result.x-.3
    u = np.random.default_rng(seed+protocol['selection_seed_offset']).random(len(cases))
    result['gumbel'] = -np.log(-np.log(np.clip(pd.Series(u,index=cases.index).loc[result.index],1e-15,1-1e-15)))
    result['selected_per_stratum'] = result.stratum.map(
        np.floor(result.groupby('stratum').size()*protocol['selection_fraction']).astype(int))
    return result


def select_ids(candidates, beta):
    if candidates.empty:
        return []
    ranked = candidates.assign(priority=beta*candidates.raw_logit+candidates.gumbel)
    selected = []
    for _, group in ranked.groupby('stratum', sort=True):
        # Stable ID ordering resolves any exact priority ties.
        group = group.reset_index().sort_values(['priority','incident_id'],ascending=[False,True],kind='mergesort')
        selected.extend(group.iloc[:int(group.selected_per_stratum.iloc[0])].incident_id.tolist())
    return sorted(selected)


def add_followup(events, cases, ids, protocol):
    if not ids:
        return events.copy()
    added = pd.DataFrame(dict(incident_id=ids,
        time_sec=cases.loc[ids,'deadline_sec'].to_numpy()+protocol['followup_seconds_after_deadline'],
        event_kind='FollowupAudit'))
    result = pd.concat([events.drop(columns='event_idx'), added],ignore_index=True)
    result = result.sort_values(['incident_id','time_sec','event_kind'],kind='mergesort').reset_index(drop=True)
    result['event_idx'] = result.groupby('incident_id',sort=False).cumcount()
    return result


def evaluate(y, p, truth, population):
    result = dict(n=len(y), brier=None, expected_brier=None)
    if len(y):
        result['brier'] = float(np.mean((p-y)**2))
        if population == 'all_truth':
            result['expected_brier'] = float(np.mean(truth*(1-p)**2+(1-truth)*p**2))
    return result


def run(out, protocol):
    bp = base_protocol(protocol)
    for name in ['baseline','arms','statistical_controls']:
        (out/name).mkdir()
    metrics, contrasts, cohorts, strata, controls, contexts = [], [], [], [], [], []
    failures = attempts = 0
    for seed in protocol['seeds']:
        cases = base.generate(bp,spec_for(protocol,seed))
        events = base.event_rows(cases,bp)
        observed = base.reconstruct_with_study(events,cases,bp).reindex(cases.index)
        candidates = selection_frame(cases,observed,protocol,seed)
        cases.to_csv(out/'baseline'/f'{seed}.cases.csv.gz',compression='gzip')
        events.to_csv(out/'baseline'/f'{seed}.events.csv.gz',index=False,compression='gzip')
        candidates.to_csv(out/'baseline'/f'{seed}.candidates.csv.gz',compression='gzip')
        frozen_pools = cutoff_pools(cases,observed)
        test = cases.split.eq('test')
        test_ids = cases.index[test]
        known_test = test & observed.y.notna()
        populations = dict(all_truth=test, observed_known_truth=known_test)
        mature_ids = frozen_pools['oracle_mature']
        z = .8*cases.x.to_numpy()-.3
        analytic = expit(1.25*z+.375)
        np.testing.assert_allclose(analytic,cases.p_true,rtol=1e-13,atol=1e-14)
        mask_u = pd.Series(np.random.default_rng(seed+protocol['score_mask_seed_offset']).random(len(cases)),index=cases.index)
        stat_frame = cases.loc[mature_ids,['p_raw','p_true','y_true']].copy()
        mask_meta = {}
        expected_composition = None
        invariant_meta = {}
        for beta in protocol['betas']:
            name = f'{seed}_b{beta}'
            chosen = select_ids(candidates,beta)
            augmented = add_followup(events,cases,chosen,protocol)
            arm_observed = base.reconstruct_with_study(augmented,cases,bp).reindex(cases.index)
            pools = cutoff_pools(cases,arm_observed)
            assert set(pools['horizon_witness']) == set(frozen_pools['horizon_witness']) | set(chosen)
            for rule in ['trace_complete','terminal_observed','oracle_mature']:
                assert pools[rule].equals(frozen_pools[rule])
            assert np.array_equal(arm_observed.loc[test,'y'].fillna(-1),observed.loc[test,'y'].fillna(-1))
            assert augmented[augmented.incident_id.isin(test_ids)].reset_index(drop=True).equals(
                events[events.incident_id.isin(test_ids)].reset_index(drop=True))
            witness_ids = pools['horizon_witness']
            composition = cases.loc[witness_ids].assign(stratum=lambda f:np.floor_divide(f.arrival_sec,protocol['stratum_days']*base.DAY)).groupby(['stratum','y_true']).size()
            if expected_composition is None:
                expected_composition = composition
            else:
                pd.testing.assert_series_equal(composition,expected_composition)
            for (stratum,label), n in composition.items():
                strata.append(dict(seed=seed,beta=beta,stratum=int(stratum),y=int(label),n=int(n)))
            predictions = cases.loc[test_ids,['y_true','p_true','p_raw']].copy()
            predictions['observed_known'] = known_test.loc[test_ids]
            predictions['analytic_mature'] = analytic[test.to_numpy()]
            all_scores = dict(raw=cases.p_raw.to_numpy(),analytic_mature=analytic)
            map_meta = {}
            for rule, ids in pools.items():
                labels = (cases.loc[ids,'y_true'].to_numpy(int) if rule=='oracle_mature'
                          else arm_observed.loc[ids,'y'].to_numpy(int))
                assert np.array_equal(labels,cases.loc[ids,'y_true'])
                p, meta = h.sigmoid(labels,cases.loc[ids,'p_raw'].to_numpy(),cases.p_raw.to_numpy())
                attempts += 1; failures += int(p is None)
                map_meta[rule] = dict(meta,ids=ids.tolist())
                if rule != 'horizon_witness':
                    if rule in invariant_meta:
                        assert map_meta[rule] == invariant_meta[rule]
                    else:
                        invariant_meta[rule] = map_meta[rule]
                cohorts.append(dict(seed=seed,beta=beta,rule=rule,n=len(ids),positives=int(labels.sum()),
                    mean_positive_logit=float((.8*cases.loc[ids].loc[cases.loc[ids,'y_true'].eq(1),'x']-.3).mean()) if labels.sum() else None,
                    status=meta['status'],slope=meta.get('slope'),intercept=meta.get('intercept')))
                if p is not None:
                    all_scores['cal_'+rule] = p
                    predictions['cal_'+rule] = p[test.to_numpy()]
            for population, mask in populations.items():
                y = cases.loc[mask,'y_true'].to_numpy(int)
                truth = cases.loc[mask,'p_true'].to_numpy()
                for variant in ['raw','analytic_mature']+['cal_'+r for r in RULES]:
                    row = dict(seed=seed,beta=beta,population=population,variant=variant,
                        status='ok' if variant in all_scores else map_meta[variant[4:]]['status'])
                    row.update(evaluate(y,all_scores[variant][mask.to_numpy()],truth,population)
                               if variant in all_scores else dict(n=len(y),brier=None,expected_brier=None))
                    metrics.append(row)
                for reference in ['terminal_observed','oracle_mature']:
                    a,b = 'cal_horizon_witness','cal_'+reference
                    ok = a in all_scores and b in all_scores and len(y)>0
                    row = dict(seed=seed,beta=beta,population=population,reference=reference,
                        status='ok' if ok else 'unsupported_comparison',n=len(y),delta_brier=None,delta_expected_brier=None)
                    if ok:
                        pa,pb = all_scores[a][mask.to_numpy()],all_scores[b][mask.to_numpy()]
                        row['delta_brier'] = float(np.mean((pa-y)**2-(pb-y)**2))
                        if population=='all_truth':
                            row['delta_expected_brier'] = float(np.mean((pa-truth)**2-(pb-truth)**2))
                    contrasts.append(row)
            # Separate statistical control: same probability of selection for both Y.
            propensity = pd.Series(expit(beta*z),index=cases.index).loc[mature_ids]
            selected = mature_ids[mask_u.loc[mature_ids].to_numpy()<propensity.to_numpy()]
            p,meta = h.sigmoid(cases.loc[selected,'y_true'].to_numpy(int),cases.loc[selected,'p_raw'].to_numpy(),cases.loc[test_ids,'p_raw'].to_numpy())
            attempts += 1; failures += int(p is None)
            selected_truth = cases.loc[mature_ids,'p_true'].to_numpy()
            r = propensity.to_numpy()
            conditional = selected_truth*r/(selected_truth*r+(1-selected_truth)*r)
            error = float(np.max(np.abs(conditional-selected_truth))) if len(mature_ids) else 0.
            assert error < 1e-13
            stat_frame[f'propensity_b{beta}'] = propensity
            stat_frame[f'observed_b{beta}'] = stat_frame.index.isin(selected)
            mask_meta[str(beta)] = dict(meta,ids=selected.tolist())
            controls.append(dict(seed=seed,beta=beta,status=meta['status'],n=len(selected),
                positives=int(cases.loc[selected,'y_true'].sum()),slope=meta.get('slope'),intercept=meta.get('intercept'),
                max_conditional_probability_change=error,
                analytic_map_error=float(np.max(np.abs(analytic-cases.p_true))),
                fitted_expected_brier=evaluate(cases.loc[test_ids,'y_true'].to_numpy(),p,cases.loc[test_ids,'p_true'].to_numpy(),'all_truth')['expected_brier'] if p is not None else None))
            augmented.to_csv(out/'arms'/f'{name}.events.csv.gz',index=False,compression='gzip')
            predictions.to_csv(out/'arms'/f'{name}.predictions.csv.gz',compression='gzip')
            write_json_atomic(out/'arms'/f'{name}.maps.json',dict(seed=seed,beta=beta,
                added_ids=chosen,candidate_ids=candidates.index.tolist(),maps=map_meta,
                all_test_ids=test_ids.tolist(),known_test_ids=cases.index[known_test].tolist()))
            contexts.append(dict(seed=seed,beta=beta,added_followups=len(chosen),witness_n=len(witness_ids),
                                 witness_positive=int(cases.loc[witness_ids,'y_true'].sum()),test_n=len(test_ids),
                                 known_test_n=int(known_test.sum())))
        stat_frame.to_csv(out/'statistical_controls'/f'{seed}.csv.gz',compression='gzip')
        write_json_atomic(out/'statistical_controls'/f'{seed}.maps.json',mask_meta)
        print(f'Completed seed {seed}',flush=True)
    for name,rows in [('contexts',contexts),('metrics',metrics),('contrasts',contrasts),('cohorts',cohorts),
                      ('arrival_strata',strata),('statistical_controls',controls)]:
        pd.DataFrame(rows).to_csv(out/f'{name}.csv',index=False)
    files={str(p.relative_to(out)):digest_file(p) for p in sorted(out.rglob('*'))
           if p.is_file() and p.name not in ['result_hashes.json','COMPLETE.json']}
    write_json_atomic(out/'result_hashes.json',files)
    write_json_atomic(out/'COMPLETE.json',dict(event_contexts=len(contexts),statistical_controls=len(controls),
        attempted_calibration_maps=attempts,failed_calibration_maps=failures,classifier_fits=0,
        metric_rows=len(metrics),contrast_rows=len(contrasts),cohort_rows=len(cohorts),stratum_rows=len(strata)))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--protocol',type=Path,default=CONFIG)
    args=parser.parse_args();out=args.out.resolve()
    if out.exists():
        raise ValueError('Choose a new immutable output directory')
    protocol=json.loads(args.protocol.read_text());base_protocol(protocol)
    sources=[Path(__file__),ROOT/'scripts/verify_incidentlens_informative_followup.py',
        ROOT/'tests/test_incidentlens_informative_followup.py',ROOT/'scripts/incidentlens_controlled_stream.py',
        ROOT/'scripts/verify_incidentlens_controlled_stream.py',
        ROOT/'scripts/incidentlens_horizon_v3.py',ROOT/protocol['base_protocol'],args.protocol.resolve()]
    out.mkdir(parents=True);(out/'frozen_sources').mkdir()
    source_hashes={}
    for source in sources:
        key=str(source.relative_to(ROOT)) if source.is_relative_to(ROOT) else str(source)
        source_hashes[key]=digest_file(source)
        destination=out/'frozen_sources'/source.name
        shutil.copy2(source,destination)
    protocol_path=str(args.protocol.resolve().relative_to(ROOT)) if args.protocol.resolve().is_relative_to(ROOT) else str(args.protocol.resolve())
    manifest=dict(protocol=protocol,protocol_path=protocol_path,protocol_sha256=digest_file(args.protocol),
                  source_hashes=source_hashes,runtime=h.runtime_signature())
    write_json_atomic(out/'manifest.json',manifest)
    write_json_atomic(out/'STARTED.json',dict(manifest_sha256=digest_file(out/'manifest.json')))
    run(out,protocol)


if __name__=='__main__':
    main()
