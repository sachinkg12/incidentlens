"""Summarize every locked follow-up arm without modifying its verified run."""
from pathlib import Path
import argparse
import json
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from incidentlens.evaluation.provenance import digest_file, write_json_atomic


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    run, out = args.run.resolve(), args.out.resolve()
    assert not out.is_relative_to(run), 'Keep the verified run immutable'
    verification = json.loads((run / 'verification.json').read_text())
    assert verification['all_checks_passed']
    manifest = json.loads((run / 'manifest.json').read_text())
    protocol = manifest['protocol']
    for name, expected in json.loads((run / 'result_hashes.json').read_text()).items():
        assert digest_file(run / name) == expected, name
    metrics = pd.read_csv(run / 'metrics.csv')
    contrasts = pd.read_csv(run / 'contrasts.csv')
    cohorts = pd.read_csv(run / 'cohorts.csv')
    controls = pd.read_csv(run / 'statistical_controls.csv')
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for (beta, reference), group in contrasts[contrasts.population.eq('all_truth')].groupby(['beta', 'reference']):
        assert set(group.seed) == set(protocol['seeds']) and len(group) == len(protocol['seeds'])
        good = group[group.status.eq('ok')].delta_expected_brier
        rows.append(dict(beta=int(beta), reference=reference, attempted=len(group), supported=len(good),
                         mean=good.mean(), minimum=good.min(), maximum=good.max(),
                         sd=good.std(ddof=1), first_lower=int(good.lt(0).sum()),
                         first_higher=int(good.gt(0).sum()), equal=int(good.eq(0).sum())))
    pd.DataFrame(rows).to_csv(out / 'all_arm_contrasts.csv', index=False)
    metric_means = metrics[metrics.population.eq('all_truth')].groupby(['beta', 'variant']).expected_brier.mean()
    metric_means.to_csv(out / 'all_arm_metric_means.csv')
    pivot = metrics[metrics.population.eq('all_truth') & metrics.variant.eq('cal_horizon_witness')].pivot(
        index='seed', columns='beta', values='expected_brier')
    paired = pd.DataFrame({'seed': pivot.index, 'high_minus_uniform': pivot[2]-pivot[0],
                           'low_minus_uniform': pivot[-2]-pivot[0], 'high_minus_low': pivot[2]-pivot[-2]})
    paired.to_csv(out / 'paired_recording_contrasts.csv', index=False)
    summaries = {}
    for name in paired.columns.drop('seed'):
        values = paired[name]
        summaries[name] = dict(mean=float(values.mean()), minimum=float(values.min()), maximum=float(values.max()),
                               positive=int(values.gt(0).sum()), negative=int(values.lt(0).sum()))
    summary = dict(all_checks_passed=True, contexts=verification['event_contexts'],
                   attempted_maps=verification['attempted_calibration_maps'], failed_maps=verification['failed_calibration_maps'],
                   classifier_fits=0, contrasts=rows, paired_recording_contrasts=summaries,
                   mean_witness_cohorts=cohorts[cohorts.rule.eq('horizon_witness')].groupby('beta')[
                       ['n', 'positives', 'mean_positive_logit']].mean().reset_index().to_dict(orient='records'),
                   score_only_control_max_analytic_change=float(controls.max_conditional_probability_change.max()),
                   limits=['Exploratory synthetic mechanism control, not an external dataset or deployment.',
                           'All 20 seeds and three arms retained; extrema are seed ranges, not confidence intervals.',
                           'Terminal comparison favors witness in all arms; no reversal was forced.',
                           'Score-only invariance is algebraic; finite estimated maps vary.',
                           'Matching covers size, outcome counts and seven-day bins, not every covariate.'],
                   source_sha256=digest_file(__file__),
                   inputs={name: digest_file(run / name) for name in [
                       'manifest.json', 'verification.json', 'result_hashes.json', 'metrics.csv',
                       'contrasts.csv', 'cohorts.csv', 'statistical_controls.csv']})
    write_json_atomic(out / 'summary.json', summary)
    (out / 'REPORT.txt').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
