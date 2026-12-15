"""Export concise, reproducible post-hoc controls summaries after verification."""
from pathlib import Path
import argparse
import hashlib
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out',default='outputs/incidentlens_calibration_controls_20261117_v3')
    out = ROOT/parser.parse_args().out
    assert json.loads((out/'verification.json').read_text())['all_checks_passed']
    if (out/'summary.json').exists():
        raise ValueError('Preserve completed summary')
    m = pd.read_csv(out/'metrics.csv')
    c = pd.read_csv(out/'contrasts.csv')
    terminal = c[c.reference.eq('terminal_observed')]
    pivot = terminal.pivot(index=['dataset','horizon','fold','family'],columns='recipe',values='delta_brier')
    paired = pivot.dropna(subset=['existing_c1','unpenalized'])
    final = paired.reset_index().query('fold=="f70"')
    agreement = int((paired.existing_c1*paired.unpenalized>0).sum())
    final_agreement = int((final.existing_c1*final.unpenalized>0).sum())
    statuses = m.groupby(['recipe','status']).size().reset_index(name='rows')
    statuses.to_csv(out/'status_counts.csv',index=False)
    final_all = pivot.reset_index().query('fold=="f70"')
    final_all.to_csv(out/'final_model_recipe_contrasts.csv',index=False)
    final_gb = final_all.query('family=="gb"').drop(columns=['fold','family'])
    final_gb.to_csv(out/'final_gb_controls_table.csv',index=False)
    d = pd.read_csv(out/'leave_one_calibration_week.csv')
    deletion = d.groupby(['dataset','horizon']).agg(deletions=('removed_week','size'),supported=('delta_brier','count'),
                                                  minimum=('delta_brier','min'),maximum=('delta_brier','max')).reset_index()
    deletion.to_csv(out/'calibration_week_summary.csv',index=False)
    w = pd.read_csv(out/'week_concentration.csv')
    w.query('family=="gb" and fold=="f70"').to_csv(out/'final_week_concentration.csv',index=False)
    b = pd.read_csv(out/'unknown_bounds.csv')
    b[b.family.eq('gb')&b.fold.eq('f70')&b.recipe.eq('existing_c1')&b.reference.eq('terminal_observed')].to_csv(out/'final_unknown_bounds.csv',index=False)
    summary = dict(status='Exploratory post-hoc falsification, not independent confirmation',
                   settings=108,metric_rows=len(m),contrast_rows=len(c),
                   c1_unpenalized_terminal_supported=len(paired),sign_agreement=agreement,
                   final_supported=len(final),final_sign_agreement=final_agreement,
                   calibration_week_deletions=len(d),calibration_week_supported=int(d.delta_brier.notna().sum()),
                   no_base_classifier_fits=True,complete_grid_independently_verified=True,
                   summary_driver_sha256=digest(Path(__file__)),
                   input_hashes={p.name:digest(p) for p in out.glob('*.csv') if p.name in ['metrics.csv','contrasts.csv','unknown_bounds.csv','week_concentration.csv','witness_lag.csv','leave_one_test_week.csv','leave_one_calibration_week.csv']})
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    report = f'''Frozen-score calibration audit — definitive run v3, 17 November 2026

Scope: 6 sources x 2 horizons x 3 arrival blocks x 3 families = 108 fixed
classifier settings. No base classifier was refitted. Three admission rules and
four recipes produce 1,296 map/constant records; raw and training-prior records
add 216, including explicitly inapplicable SVM raw probability records. All
1,728 planned contrasts and their unsupported statuses are retained.

Recipes were fixed before execution: existing C=1 maps, unpenalized sigmoid,
fixed-slope-one intercept adjustment for GB/RF, and calibration-pool prevalence.
The unpenalized objective is optimized after a calibration-only affine input
transformation and converted back to original score units; this improves numeric
conditioning without changing the unpenalized statistical model. Stationarity,
support, sign and separation are checked; no test-selected recipe or fallback.
SVM intercept-only is explicitly inapplicable because it has no native probability
scale. Constants require a nonempty pool and can use a single class; they do not
inherit the sigmoid's two-class/30-case support rule.

Main result: C=1 and unpenalized terminal-versus-witness contrast signs agree in
{agreement}/{len(paired)} supported settings and {final_agreement}/{len(final)} final-block settings. The two earlier
disagreements are Italian-helpdesk RF contrasts around 1e-5. Final GB 24h
ServiceNow contrasts are -.029064 (C1), -.028922 (unpenalized), and -.027170
(intercept-only); loan contrasts are -.037717, -.037518 and -.040240. Large
effects persist without the C1 penalty and under a level-only probability update.
This weakens the arbitrary-penalty explanation and supports composition/level
shift; it does not identify class prevalence as the sole mechanism.

Counterexamples remain: BPIC-2014 GB/4h is +.005689 (C1), +.005697
(unpenalized), +.004996 (intercept-only), while pool-prior constants give
-.001113. Thus class-prevalence-only forecasts do not reproduce every map
comparison. BPIC-2014 remains model dependent. New-helpdesk contrasts remain
near zero; an intercept-only 4h change even reverses its GB sign at negligible
magnitude. Raw forecasts and training-prior baselines are retained; lower loss
than another recalibration does not imply improvement over raw.

Support statuses: existing C1 and unpenalized each have 270 accepted maps,
42 insufficient-support maps and 12 nonpositive slopes. Intercept-only has
188 accepted, 28 insufficient, and 108 SVM-inapplicable records. Pool constants
have 294 accepted and 30 empty-pool records. No separated unpenalized optimum
or failure of the prescribed stationarity criterion arose in this observed grid.
Four BFGS runs reported precision-loss messages despite maximum gradients
1.8e-9 to 3.0e-9, below the prespecified 1e-7 acceptance threshold. Their flags
and messages remain recorded; independent unpenalized fits reproduce their
probabilities. Acceptance follows the locked gradient criterion, not a fallback.

Follow-up selection: hypothetical all-eligible Brier-contrast envelopes use
unknown outcomes only, with each unknown loss difference bounded by [-1,1].
They are not confidence intervals or censoring corrections. Loan/24h remains
negative [-.038883,-.036459]; BPIC-2014/4h [-.003012,+.014292] and new-helpdesk/24h
[-.021875,+.022590] include both signs. They do not validate availability times,
detect missing terminals among known cases, or correct one-hour eligibility.
Witness-delay summaries are descriptive and do not establish representativeness.

Temporal sensitivity: 8,760 test-week deletion records and 167 joint calibration-
week deletion records are retained. The latter are final-block GB C1 only and
refit probability maps on fixed scores. Of 167 deletions, 165 permit the contrast.
Supported final directions persist, but failures matter. ServiceNow has 38
occupied final test weeks, one with 35.14% of cases, and a concentration effective
week count of 4.17. Its calibration has only two occupied weeks; omitting the
main week makes both 24h slopes nonpositive (remaining terminal n102, witness
n108). Loan/24h ranges from -.053609 to -.021766 over three calibration-week
deletions. These are sensitivity ranges, not sampling intervals or independent
replications. Fitting uncertainty of base classifiers remains unmeasured.

Verification: verification.json records exact setting/metric/contrast/diagnostic
key sets, independent probability/loss/gradient/bound/calendar reconstruction,
original C1 map refits, and exact unchanged file trees for all five earlier runs.
The nine focused tests cover affine-score invariance, objective stationarity,
intercept odds preservation, separation, support/failure semantics, bounds, and
three forged-failure attacks on deleted-calibration-week status verification.

Reproduce from repository root:
  .venv/bin/python -m pytest -q tests/test_incidentlens_calibration_controls.py
  .venv/bin/python scripts/incidentlens_calibration_controls.py --out outputs/CHOOSE_NEW_PATH
  .venv/bin/python scripts/verify_incidentlens_calibration_controls.py --out outputs/CHOOSE_NEW_PATH
  .venv/bin/python scripts/summarize_incidentlens_calibration_controls.py --out outputs/CHOOSE_NEW_PATH

Every run refuses to overwrite an existing directory. The first run is preserved
but its verifier used an overstrict exact equality on a CSV-versus-JSON float.
Version 2 locks the corrected 1e-14 comparison and passed verification. Version 3
also independently refits every deleted calibration pool to reconstruct failure
status, and independently fits each supported unpenalized pool to validate status
and probabilities. The numerical analysis driver is unchanged across versions.
Use v3 as definitive. No original experiment output or manuscript was edited.
'''
    (out/'REPLICATION_REPORT.txt').write_text(report)
    print(json.dumps(summary,indent=2))


if __name__ == '__main__':
    main()
