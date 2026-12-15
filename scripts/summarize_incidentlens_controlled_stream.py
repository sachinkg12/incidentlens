"""Export every prespecified simulation factor cell; never choose favorable seeds."""
from pathlib import Path
import argparse
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
import numpy as np
import pandas as pd
from incidentlens.evaluation.provenance import digest_file, write_json_atomic


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',default='outputs/incidentlens_controlled_stream_20261117_v2')
    out=ROOT/parser.parse_args().run
    verification=json.loads((out/'verification.json').read_text());assert verification['all_checks_passed']
    assert not (out/'summary.json').exists(), 'Keep exported summaries immutable'
    protocol=json.loads((out/'manifest.json').read_text())['protocol']
    contrasts=pd.read_csv(out/'contrasts.csv');contexts=pd.read_csv(out/'contexts.csv')
    cohorts=pd.read_csv(out/'cohorts.csv');metrics=pd.read_csv(out/'metrics.csv')
    primary=contrasts[contrasts.population.eq('all_truth')&contrasts.reference.eq('terminal_observed')].copy()
    factors=['regime','delay_days','wait_hours','drop']
    cells=[]
    for values,g in primary.groupby(factors,sort=False):
        assert len(g)==len(protocol['seeds']) and set(g.seed)==set(protocol['seeds'])
        good=g[g.status.eq('ok')]
        ctx=contexts[contexts.key.isin(g.key)]
        c=cohorts[cohorts.key.isin(g.key)]
        cells.append(dict(zip(factors,values),replicates=len(g),supported_replicates=len(good),
                          mean_delta_brier=float(good.delta_brier.mean()),
                          mean_delta_expected_brier=float(good.delta_expected_brier.mean()),
                          sd_delta_expected_brier=float(good.delta_expected_brier.std(ddof=1)),
                          mcse_delta_expected_brier=float(good.delta_expected_brier.std(ddof=1)/np.sqrt(len(good))) if len(good)>1 else None,
                          mean_known_test_fraction=float((ctx.test_known/ctx.n_test).mean()),
                          mean_observed_test_label_error_fraction=float((ctx.test_label_errors/ctx.test_known).mean()),
                          mean_terminal_calibration_n=float(c[c.rule.eq('terminal_observed')].n.mean()),
                          mean_witness_calibration_n=float(c[c.rule.eq('horizon_witness')].n.mean())))
    cell=pd.DataFrame(cells);assert len(cell)==32
    cell.to_csv(out/'factor_cell_summary.csv',index=False)
    ranges=[]
    for regime,g in cell.groupby('regime',sort=False):
        ranges.append(dict(regime=regime,factor_cells=len(g),expected_delta_min=float(g.mean_delta_expected_brier.min()),
                           expected_delta_max=float(g.mean_delta_expected_brier.max()),
                           realized_delta_min=float(g.mean_delta_brier.min()),realized_delta_max=float(g.mean_delta_brier.max()),
                           known_fraction_min=float(g.mean_known_test_fraction.min()),known_fraction_max=float(g.mean_known_test_fraction.max()),
                           observed_label_error_min=float(g.mean_observed_test_label_error_fraction.min()),
                           observed_label_error_max=float(g.mean_observed_test_label_error_fraction.max())))
    ranges=pd.DataFrame(ranges);ranges.to_csv(out/'regime_ranges.csv',index=False)
    metrics.groupby(['population','variant','status']).size().reset_index(name='rows').to_csv(out/'metric_status_counts.csv',index=False)
    summary=dict(contexts=len(contexts),factor_cells=len(cell),replicates_per_cell=len(protocol['seeds']),
                 generated_cases=int(contexts.n_cases.sum()),observed_events=int(contexts.n_events.sum()),
                 metric_rows=len(metrics),contrast_rows=len(contrasts),cohort_rows=len(cohorts),classifier_fits=0,
                 interpretation='Mechanism/contract illustration, not a new selection principle or external validation; cells share random numbers within seeds',
                 primary='All generated test cases, true labels and known unconditional outcome probabilities',
                 subset='Observed-known diagnostics use realized true/observed labels only; expected loss and probability MSE remain null',
                 ranges=ranges.to_dict(orient='records'),
                 summary_source_sha256=digest_file(__file__),
                 inputs={name:digest_file(out/name) for name in ['manifest.json','verification.json','contexts.csv','metrics.csv','contrasts.csv','cohorts.csv']})
    write_json_atomic(out/'summary.json',summary)
    (out/'REPLICATION_REPORT.txt').write_text(
        'KNOWN-TRUTH CONTROLLED EVENT STREAM - 17 NOVEMBER 2026\n\n'
        +json.dumps(summary,indent=2)+'\n\n'
        'The 32 factor cells each retain all 20 fixed seeds. Ranges summarize the eight cell means within each regime; '
        'they are neither confidence intervals nor independent deployment replications. No favorable cell or seed is selected. '
        'The raw predictor depends only on x available at the first event. No classifier is trained. '
        'The oracle_mature map uses complete-history calibration labels before the cutoff; '
        'it is not a test-distribution oracle under prevalence drift. oracle_probability is the known generating probability '
        'and has its expected-loss lower-bound interpretation only for the full generated test population.\n\n'
        'Fully-matured is an exact equal-pool negative control. Stationary_delays varies completion time and recording. '
        'Prevalence_drop deliberately changes test conditional probabilities. Terminal_omission removes 60% of terminal '
        'records and explicitly violates the complete-history observation contract: observed recorded endpoints can differ '
        'from latent complete-history endpoints. This does not establish missing terminals or invalid timestamps in public data.\n\n'
        'Every observed stream is truncated at day 35; latent truth extends past that date. Unknown outcomes remain unknown '
        'in observed diagnostics. Conditional expected loss is deliberately not computed for the outcome-selected known subset. '
        'Independent verification regenerates draws, events, labels, admission, maps, metrics and all grid/status records.\n')
    print(ranges.to_string(index=False))


if __name__=='__main__':main()
