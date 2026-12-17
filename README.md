# IncidentLens

**How case selection affects probability calibration**

IncidentLens studies whether the tickets we use to adjust model probabilities change how well those probabilities work on later tickets. The forecast is the chance that a case has **no recorded completion by its deadline**. We compare adjustments learned from different sets of past cases on the same test forecasts.

[Preview the interactive docs](#preview-the-docs-locally) · [Find the code guide](#code-guide) · [Reproduce saved results](REPRODUCE.txt) · [Supplementary results](https://github.com/sachinkg12/incidentlens/releases/tag/supplement-v1)

## The question in one example

Two cases first appear at hour 0. Both receive a forecast at hour 1 for a deadline at hour 5. One completes at hour 3. The other has a follow-up update at hour 6 and completes at hour 48. With complete earlier completion records, the update at hour 6 establishes that the second case missed its deadline. At the shared hour-12 cutoff, a sample that requires completion includes one case. A sample that uses follow-up can include both.

```mermaid
flowchart LR
    A[First record at hour 0] --> B[Prediction at hour 1]
    B --> C[Deadline at hour 5]
    C --> D{Outcome established before the shared cutoff?}
    D -->|Yes| E[Consider the case for calibration]
    D -->|Outcome unknown| F[Record the exclusion]
    E --> G[Fit an adjustment and score later forecasts]
```

## What the study found

| Comparison | Finding |
| --- | --- |
| Original probabilities vs. follow-up calibration | Original forecasts had lower Brier error in 16 of 31 supported comparisons. |
| Original probabilities vs. completion-only calibration | Original forecasts had lower Brier error in 18 of 30 supported comparisons. |
| ServiceNow, 24-hour forecasts | The absolute Brier gap between follow-up and completion-only calibration fell from 0.0361 with 7 days of calibration history to 0.0030 with 28 days. |

The win counts describe comparisons that reuse some cases. Longer windows include both more and older cases. Historical timestamps stand in for availability, and historical test scores use cases with known outcomes. [Results and limits](RESULTS.txt)

## Run a worked example

Use Python 3.14.3 to match the verified distribution. Run these commands from the repository root. Choose a new output path for each run.

```bash
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements-locked.txt
.venv/bin/python scripts/run_audit.py --example --out validation_runs/example
.venv/bin/python scripts/run_audit.py --verify validation_runs/example
```

Open `validation_runs/example/report.html` to inspect the case counts, timing exclusions, forecast errors and bounds for unknown outcomes. The example uses synthetic records with known receipt times. It requires no provider data download.

Run these commands to check the distribution and reconstruct its saved results.

```bash
.venv/bin/python scripts/verify_distribution.py
.venv/bin/python scripts/reproduce_numbers.py --out validation_runs/numbers
```

The distribution includes research code, derived cases, saved probabilities, result tables and complete nonlinear simulation streams. The reproduction commands use those saved inputs. Original provider archives and fitted base classifiers are excluded. [Full reproduction instructions](REPRODUCE.txt)

## Preview the docs locally

```bash
python3 -m http.server 8765 --bind 127.0.0.1 --directory docs
```

Open [http://127.0.0.1:8765/](http://127.0.0.1:8765/) to replay the two-case timeline, switch selection rules and compare real ServiceNow errors across calibration windows. The site runs in the browser with local HTML, CSS and JavaScript.

## Code guide

In the local preview, select **Code** for a [developer guide](docs/code.html) with the command for each task, a repository map, the CSV and JSON inputs, and the files each run produces.

- Start with [scripts/run_audit.py](scripts/run_audit.py) for an audit of your own log and saved probabilities. [src/incidentlens/audit.py](src/incidentlens/audit.py) implements the timing rules, calibration, scoring and reference checks.
- Use [scripts/reproduce_numbers.py](scripts/reproduce_numbers.py) to reconstruct the main numerical results from the distributed inputs.
- Use [tests/](tests/) to check timing, missing outcomes and audit reproducibility when you change the code.

| Read next | What it covers |
| --- | --- |
| [Methods](docs/methods.md) | Prediction timing, evidence, sample selection and evaluation |
| [Reproduction guide](docs/reproduction.md) | Working through the saved results and auditing a new log |
| [Data sources](DATA_SOURCES.txt) | Provider links, terms and what is distributed |
| [Saved data schema](SCHEMA.txt) | Case times, labels and probability fields |
| [Authorship and reuse](AUTHORS.txt) | Research attribution and software reuse status |

**Sachin Gupta**, Independent Researcher · [ORCID](https://orcid.org/0009-0009-7422-4967)
