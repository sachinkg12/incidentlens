# Method

IncidentLens compares how the choice of past cases affects probability calibration. Calibration learns an adjustment to the percentages already produced by a classifier. We fit separate adjustments using alternate samples, then compare their probability errors on the same test cases.

## Prediction and evidence

The historical replay sets one prediction time per eligible case, one hour after its first recorded appearance. For a first record at 9 a.m., the prediction time is 10 a.m. and the four-hour deadline is 2 p.m. The 24-hour version uses the same prediction time and a deadline of 10 a.m. the next day. Only information available by prediction time is used for the forecast.

For incident logs, a first recorded Resolved or Closed transition counts as completion. Completion at or before the deadline gives an outcome of `0`. A record at or after the deadline can establish an outcome of `1` when no completion was recorded by the deadline and earlier completion records are complete. A last update before the deadline can leave the outcome unknown. Dataset-specific state mappings are documented in the configurations.

## One cutoff for a group of cases

Cases enter chronological training, calibration and test periods according to their first recorded appearance. The start of testing is the shared fitting cutoff for the calibration sample. A calibration candidate must have both its deadline and the evidence establishing its outcome strictly before the cutoff.

| Rule | Further requirement |
| --- | --- |
| Follow-up | A known outcome can qualify through either a completion record or later follow-up. |
| Completion-only | The case must also have a completion record before the cutoff. |
| Entire history | The last record in the exported case history must also precede the cutoff. |

The entire-history rule uses information about the end of the export. The historical replay assumes timestamps are usable as availability times. Audit inputs can instead supply measured receipt times.

## Evaluation

We compare raw predictions and adjusted probabilities using Brier score and log loss. Both are lower-is-better measures of probability error. AUROC measures ranking. The 7-, 14- and 28-day window comparison shares one earlier-trained classifier and one test cohort across window lengths within a context. The longer windows change both case count and recency.

The [saved schema](../SCHEMA.txt), [source descriptions](../DATA_SOURCES.txt) and [numerical results](../RESULTS.txt) provide definitions, source terms and the limits of the conclusions. The [supplement](https://github.com/sachinkg12/incidentlens/releases/tag/supplement-v1) reports unsupported fits and complete comparison grids.
