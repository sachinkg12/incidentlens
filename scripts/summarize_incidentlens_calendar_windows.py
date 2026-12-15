"""Export all calendar-window findings without choosing a winning window."""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--out',default='outputs/incidentlens_calendar_windows_20261117_v3')
    out=ROOT/parser.parse_args().out
    verification=json.loads((out/'verification.json').read_text());assert verification['all_checks_passed']
    if (out/'summary.json').exists():
        raise ValueError('Preserve existing summary')
    m=pd.read_csv(out/'metrics.csv');c=pd.read_csv(out/'contrasts.csv');ctx=pd.read_csv(out/'contexts.csv')
    cohort=pd.read_csv(out/'cohorts.csv')
    status=m.groupby(['variant','status']).size().reset_index(name='rows')
    status.to_csv(out/'status_counts.csv',index=False)
    final=c[c.fold.eq('f70')&c.reference.eq('terminal_observed')].pivot(index=['dataset','horizon'],columns='window_days',values='delta_brier')
    final.to_csv(out/'final_window_contrasts.csv')
    scores=[]
    for (ds,horizon),g in m[m.fold.eq('f70')].groupby(['dataset','horizon']):
        for days in [7,14,28]:
            r=dict(dataset=ds,horizon=horizon,window_days=days)
            for name in ['raw','training_prior']:
                r[name]=float(g.loc[g.variant.eq(name),'brier'].iloc[0])
            for rule in ['trace_complete','terminal_observed','horizon_witness']:
                rec=g[g.window_days.eq(days)&g.rule.eq(rule)].iloc[0]
                r[f'{rule}_status']=rec.status
                r[f'{rule}_brier']=None if pd.isna(rec.brier) else float(rec.brier)
                r[f'{rule}_n']=int(rec.n_cal)
                r[f'{rule}_positive']=int(rec.positive_cal)
            scores.append(r)
    pd.DataFrame(scores).to_csv(out/'final_scores_and_support.csv',index=False)
    cohort[cohort.fold.eq('f70')].to_csv(out/'final_calibration_cohorts.csv',index=False)
    attempts=int(((m.variant=='calibrated')&~m.status.isin(['insufficient_calibration_support','classifier_unavailable'])).sum())
    summary=dict(status='Exploratory sensitivity; not independent confirmation, tuning or a causal recency experiment',
                 complete=json.loads((out/'COMPLETE.json').read_text()),calibration_fit_attempts=attempts,
                 accepted_calibration_maps=int(((m.variant=='calibrated')&m.status.eq('ok')).sum()),
                 rejected_calibration_slopes=int(m.status.eq('nonpositive_calibration_slope').sum()),
                 insufficient_calibration_support=int(m.status.eq('insufficient_calibration_support').sum()),
                 verified=True,verification=verification,
                 summary_driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                 inputs_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [out/'contexts.csv',out/'metrics.csv',out/'contrasts.csv',out/'cohorts.csv',out/'week_concentration.csv']})
    initial=ROOT/'outputs/incidentlens_calendar_windows_20261117/manifest.json'
    if initial.exists():
        before=json.loads(initial.read_text());current=json.loads((out/'manifest.json').read_text())
        driver='scripts/incidentlens_calendar_windows.py'
        assert before['protocol']==current['protocol'] and before['source_hashes'][driver]==current['source_hashes'][driver]
        assert before['data']==current['data'] and before['immutable_input_tree']==current['immutable_input_tree']
        (out/'initial_lock_manifest.json').write_bytes(initial.read_bytes())
        summary['initial_lock_manifest_sha256']=hashlib.sha256(initial.read_bytes()).hexdigest()
        summary['initial_numeric_protocol_driver_data_and_prior_run_hashes_unchanged']=True
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    report=f'''Calendar-reserved calibration sensitivity — definitive v3, 17 November 2026

Design: All six sources, both 4h/24h horizons and all three original temporal
test blocks. Original test-start/stop timestamps, exact case IDs/order and labels
are preserved. The new training cutoff is test-start minus 28 calendar days.
Training arrivals and both deadline/evidence timestamps must strictly precede
that cutoff; early negative evidence may precede its deadline. One training-only
encoder and one original-specification GB model are fitted per supported context.
The same new scores are used for every admission rule and each 7/14/28-day
calibration arrival window. All windows end strictly before original test-start;
their left boundary is inclusive. Training/calibration/test arrivals are disjoint.
The maps use fixed clipped-logit C1 sigmoid calibration, with support, slope and
convergence failures explicit and no fallback. Raw and training-prior baselines
are retained. Unknown outcomes remain excluded and are counted independently.

Counts: {summary['complete']['context_opportunities']} context opportunities;
{summary['complete']['classifier_fit_attempts']} attempted and
{summary['complete']['successful_classifier_fits']} successful GB fits;
{summary['complete']['skipped_unsupported_contexts']} unsupported training contexts.
There are 324 planned window/rule maps and 72 explicit baseline records.
Calibration fitting is attempted in {attempts} maps; {summary['accepted_calibration_maps']}
maps are accepted, {summary['rejected_calibration_slopes']} have nonpositive slopes,
and {summary['insufficient_calibration_support']} lack support. All 396 metric,
324 cohort, 216 contrast, 36 context and 396 week-support rows are verified.

Final-block witness-minus-terminal Brier contrasts, negative favoring witness:
{final.to_string(float_format=lambda x:f'{x:+.6f}')}

Interpretation: The large negative ServiceNow and loan contrasts persist in the
final block across all three windows, but magnitudes change substantially.
BPIC-2014/24h changes direction between 7-day and longer windows. Some short
windows produce failed maps. The separately acquired helpdesk no longer gives
the original near-null comparison under this new short-window protocol.
BPIC-2013 has supported maps in several new windows, but its witnessed-case
results still do not represent its many unknown cases. These are counterexamples
to invariance across calibration-window geometry, not grounds to select the
best-performing width. Review all blocks, support, base error and predicted means.
In the first loan 4h block, the 28-day contrast reverses to +.003225. The final
new-helpdesk 4h 7-day terminal/witness pools have only 32/43 cases: Brier changes
from .130143 to .109676, while raw .098109 beats both. Large admission contrasts
can therefore reflect reduced recalibration harm rather than improvement over raw.

This experiment changes the training cutoff relative to the original procedure;
therefore original-versus-calendar differences cannot be attributed solely to
calibration-window length. Within each new context the model is fixed across
windows, but window length changes recency, sample size and composition jointly.
No map, window or fitting threshold was selected using these test results.
The new checks do not correct informative follow-up or establish deployment
utility. Week concentration is descriptive, not a confidence interval or an
independence assumption. No test-period scores were used to fit an encoder,
classifier or probability map.

Verification: Independent raw-event endpoint/evidence reconstruction, independent
original quantile cutoff reconstruction, exact complete context/window/rule grids,
train-only feature/encoded-array fingerprints, all supported GB classifier refits,
every calibrator refit/status check, every reported metric including AUROC/AP,
all contrasts, unknown/support/week counts, source and input file hashes,
embedded protocol/config equality, STARTED/manifest digest and runtime checks.
Eleven focused tests include boundary ties, unknown labels, early negatives, test
isolation, missing grid rows, forged calibration failures/ranking metrics, and
contradictory protocol locks, and mixed fractional/whole ISO timestamp precision.
The earlier numerical v1/v2 runs remain preserved; v2 strengthens verification
provenance and v3 fixes valid mixed-precision timestamp parsing. The numerical
driver is unchanged. initial_lock_manifest.json preserves the first lock;
summary.json verifies unchanged numerical protocol, driver, source data and
earlier-result fingerprints across that initial lock and the definitive run.

Reproduce from repository root (choose a fresh output directory):
  .venv/bin/python -m pytest -q tests/test_incidentlens_calendar_windows.py
  .venv/bin/python scripts/incidentlens_calendar_windows.py --out outputs/CHOOSE_NEW_PATH
  .venv/bin/python scripts/verify_incidentlens_calendar_windows.py --out outputs/CHOOSE_NEW_PATH
  .venv/bin/python scripts/summarize_incidentlens_calendar_windows.py --out outputs/CHOOSE_NEW_PATH

No old helper, prior experiment, manuscript, or Git state was changed by this
experiment. Code and numeric results remain in the code repository; no TeX or
Markdown artifact was emitted.
'''
    (out/'REPLICATION_REPORT.txt').write_text(report)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
