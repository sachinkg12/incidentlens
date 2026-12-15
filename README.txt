IncidentLens: How Case Selection Affects Probability Calibration

IncidentLens studies how the cases chosen for probability calibration change
the resulting forecasts. A model predicts whether a case will remain incomplete
at a fixed deadline. A calibration map adjusts its probability using earlier
cases whose outcomes are available before a cutoff.

The comparison keeps the classifier and evaluated cases fixed. Terminal
selection requires a completion record before the calibration cutoff. Follow-up
selection can also use a later nonterminal record to establish that a case was
still incomplete at its deadline. Both rules require the deadline and supporting
evidence to precede the cutoff. Historical record times are assumed usable;
they are not independently verified receipt times.

Completion filtering often changes the fraction of positive outcomes. Its
effect depends on the calibration window and completion delay. Longer windows
often reduce the difference. Raw forecasts are frequently best. The results
support an evaluation procedure, not a universally superior calibrator or a
validated rule for operational deployment.

Start with REPRODUCE.txt for exact saved-result checks. RESULTS.txt describes
the main findings and limitations. DATA_SOURCES.txt identifies the original
datasets and the scope of the distributed derived data. SCHEMA.txt defines the
saved case and prediction fields. This repository contains research software
and numerical evidence; manuscript sources and publication assets are separate.

The code uses gradient boosting, logistic regression and other standard
classifiers, with sigmoid, isotonic and beta calibration comparisons. Scientific
model descriptions and failed calibration fits are retained.
