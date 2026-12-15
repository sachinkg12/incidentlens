"""Verify final saved scores and summarize conditional test-week reliability ranges.

No model fitting. All original runs are read-only. Publication files are never written.
The protocol contains the original paper table snapshots used for reproducibility.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd
from scipy.special import expit
import scipy
from sklearn.metrics import roc_auc_score
import sklearn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PRIOR = ROOT / "outputs/incidentlens_prior_shift_20261118_v1"
GOOD = {"ok", "ok_boundary"}
NAMES = dict(zip(["uci", "bpic2013", "bpic2014", "helpdesk", "bpic2012", "external_helpdesk"],
                 ["ServiceNow", "BPIC-2013", "BPIC-2014", "Helpdesk", "BPIC-2012", "Helpdesk-2025"]))
ORIGINAL = {"raw": ("p", "raw"), "terminal": ("p_cal_terminal_observed", "cal_terminal_observed"),
            "witness": ("p_cal_horizon_witness", "cal_horizon_witness")}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def read(path, **kwargs):
    return pd.read_csv(path, float_precision="round_trip", **kwargs)


def close(a, b, atol=2e-12):
    np.testing.assert_allclose(a, b, rtol=2e-10, atol=atol, equal_nan=True)


def binary_metrics(y, p):
    y, p = np.asarray(y), np.asarray(p, float)
    assert y.ndim == p.ndim == 1 and len(y) == len(p) and len(y)
    assert np.isin(y, [0, 1]).all()
    assert np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
    # Evaluation clipping is not the 1e-6 clipping used as sigmoid inputs.
    clipped = np.clip(p, np.finfo(float).eps, 1 - np.finfo(float).eps)
    return dict(brier=float(np.mean((p-y)**2)),
                logloss=float(-np.mean(y*np.log(clipped)+(1-y)*np.log1p(-clipped))),
                mean_probability=float(p.mean()), prevalence=float(y.mean()),
                auroc=float(roc_auc_score(y, p)) if np.unique(y).size == 2 else None)


def parse_main_table(snapshot):
    rows = []
    inverse = {v: k for k, v in NAMES.items()}
    for line in snapshot.splitlines():
        cells = [x.strip() for x in line.removesuffix(r"\\").split("&")]
        if cells[0] not in inverse:
            continue
        assert len(cells) == 8
        def plain(x):
            return x.removeprefix(r"\textbf{").removesuffix("}")
        rows.append(dict(dataset=inverse[cells[0]], horizon=int(cells[1]),
                         positive_percent=cells[2], auroc=cells[3],
                         **dict(zip(["raw", "terminal", "terminal_corrected_em", "witness"],
                                    map(plain, cells[4:])))))
    assert len(rows) == 12
    return rows


def assert_display(value, text):
    if text == "--":
        assert value is None or pd.isna(value)
    else:
        decimals = len(text.split(".")[1]) if "." in text else 0
        assert f"{value:.{decimals}f}" == text, (value, text)


def check_inputs(protocol):
    for name, expected in protocol["input_sha256"].items():
        assert digest(ROOT / name) == expected, f"Changed input: {name}"
    for suffix, field in [("horizon_scores.tex", "paper_table_snapshot"),
                          ("horizon_cohorts.tex", "paper_cohort_table_snapshot")]:
        reference = next(v for k, v in protocol["paper_reference_sha256"].items() if k.endswith(suffix))
        assert hashlib.sha256(protocol[field].encode()).hexdigest() == reference


def original_root(dataset):
    return ROOT / "outputs" / ("incidentlens_external_helpdesk_20261117" if dataset == "external_helpdesk"
                               else "incidentlens_horizon_20261117")


def collect_scores(protocol):
    saved_metrics = read(PRIOR / "metrics.csv")
    contexts = read(PRIOR / "contexts.csv").set_index("key")
    table = parse_main_table(protocol["paper_table_snapshot"])
    assert [(r["dataset"], r["horizon"]) for r in table] == [
        (ds, h) for ds in protocol["score_table"]["datasets_in_order"] for h in [4, 24]]
    rows, alignments, all_predictions = [], [], {}
    for displayed in table:
        ds, h = displayed["dataset"], displayed["horizon"]
        key = f"{ds}_f70_h{h}"
        base = original_root(ds)
        prefix = base / "predictions" / f"{key}_horizon_witness_dynamic"
        original_path = Path(str(prefix)+".csv.gz")
        pred = read(PRIOR / "predictions" / f"{key}.csv.gz", dtype={"incident_id": str})
        original = read(original_path, dtype={"incident_id": str})
        cases = read(base / f"{ds}_h{h}_cases.csv.gz", dtype={"incident_id": str}).set_index("incident_id")
        meta = json.loads(Path(str(prefix)+".meta.json").read_text())
        assert meta["prediction_sha256"] == digest(original_path)
        assert pred.incident_id.is_unique and original.incident_id.is_unique and cases.index.is_unique
        assert pred.incident_id.tolist() == original.incident_id.tolist()
        assert np.array_equal(pred.y, original.y)
        assert np.isin(pred.y, [0, 1]).all()
        first = pd.to_datetime(cases.first_observed_at)
        assert first.notna().all()
        eligible = cases.eligible
        assert eligible.dtype == bool
        candidate = eligible & first.ge(pd.Timestamp(meta["calibration_end"])) & first.lt(pd.Timestamp(meta["test_stop"]))
        known_test = cases.index[candidate & cases.y.notna()]
        assert set(known_test) == set(pred.incident_id)
        assert np.array_equal(cases.loc[pred.incident_id, "y"].to_numpy(int), pred.y)
        y = pred.y.to_numpy(int)
        bm = read(base / "metrics.csv")
        bm = bm[bm.dataset.eq(ds) & bm.horizon.eq(h) & bm.fold.eq("f70") &
                bm.train_rule.eq("horizon_witness") & bm.policy.eq("dynamic")].set_index("variant")
        assert bm.index.is_unique
        raw_metrics = binary_metrics(y, pred.raw)
        close(raw_metrics["auroc"], bm.loc["raw", "auroc"])
        assert_display(100*raw_metrics["prevalence"], displayed["positive_percent"])
        assert_display(raw_metrics["auroc"], displayed["auroc"])
        source = contexts.loc[key]
        for method in protocol["score_table"]["methods_in_order"]:
            select = saved_metrics[saved_metrics.key.eq(key) & saved_metrics.variant.eq(method)]
            assert len(select) == 1
            saved = select.iloc[0]
            assert (saved.dataset, saved.horizon, saved.fold) == (ds, h, "f70")
            assert saved.n_test == len(pred)
            status = saved.status
            supported = status in GOOD
            computed = dict.fromkeys(["brier", "logloss", "mean_probability", "prevalence", "auroc"], None)
            if supported:
                assert method in pred
                computed = binary_metrics(y, pred[method].to_numpy(float))
                for metric in ["brier", "logloss", "mean_probability", "prevalence"]:
                    close(computed[metric], saved[metric])
            else:
                assert method not in pred
                assert saved[["brier", "logloss", "mean_probability", "prevalence"]].isna().all()
            if method in ORIGINAL:
                column, variant = ORIGINAL[method]
                assert status == bm.loc[variant, "status"]
                if supported:
                    close(pred[method].to_numpy(float), original[column].to_numpy(float), atol=2e-14)
                    close(computed["brier"], bm.loc[variant, "brier"])
                    close(computed["auroc"], bm.loc[variant, "auroc"])
                    if method != "raw":
                        rule = "terminal_observed" if method == "terminal" else "horizon_witness"
                        model = meta["calibration"][rule]
                        assert model["status"] == status and model["slope"] > 0
                        inp = np.clip(pred.raw.to_numpy(float), 1e-6, 1-1e-6)
                        reconstructed = expit(model["slope"]*np.log(inp/(1-inp))+model["intercept"])
                        close(reconstructed, pred[method].to_numpy(float), atol=2e-14)
                else:
                    assert column not in original
            else:
                assert method == "terminal_corrected_em" and status == source.em_status
                if supported:
                    q = np.clip(pred.terminal.to_numpy(float), 1e-6, 1-1e-6)
                    pi = np.clip(source.em_estimated_prior, 1e-6, 1-1e-6)
                    a, b = q*pi/source.source_prior, (1-q)*(1-pi)/(1-source.source_prior)
                    close(a/(a+b), pred[method].to_numpy(float), atol=2e-14)
                else:
                    assert status == "source_map_"+source.source_status
            assert_display(computed["brier"], displayed[method])
            rows.append(dict(dataset=ds, dataset_label=NAMES[ds], horizon=h, fold="f70", key=key,
                             method=method, status=status, supported=supported, n_test=len(pred),
                             positives=int(y.sum()), **computed,
                             table_brier=displayed[method], original_ids_sha256=hashlib.sha256(
                                 "\n".join(pred.incident_id).encode()).hexdigest()))
        alignments.append(dict(dataset=ds, horizon=h, fold="f70", key=key,
                               candidate_test_n=int(candidate.sum()), known_test_n=len(pred),
                               unknown_test_n=int((candidate & cases.y.isna()).sum()), positives=int(y.sum()),
                               prevalence=float(y.mean()), raw_auroc=raw_metrics["auroc"],
                               prediction_sha256=digest(original_path), all_checks_passed=True))
        all_predictions[key] = (pred, cases.loc[pred.incident_id].reset_index())
    scores = pd.DataFrame(rows)
    assert len(scores) == 48 and len(alignments) == 12
    wide = []
    for displayed in table:
        sub = scores[scores.dataset.eq(displayed["dataset"]) & scores.horizon.eq(displayed["horizon"])].set_index("method")
        first = sub.iloc[0]
        row = {k: first[k] for k in ["dataset", "dataset_label", "horizon", "fold", "key", "n_test", "positives"]}
        for method in protocol["score_table"]["methods_in_order"]:
            row[method+"_logloss"] = sub.loc[method, "logloss"]
            row[method+"_status"] = sub.loc[method, "status"]
        wide.append(row)
    return scores, pd.DataFrame(wide), pd.DataFrame(alignments), all_predictions


def bin_membership(probabilities):
    p = np.asarray(probabilities, float)
    assert np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
    # Reproduce explicit boundaries; avoid floor(p*10) rounding ambiguities.
    membership = np.full(len(p), -1, int)
    for j in range(10):
        inside = (p >= j/10) & ((p < (j+1)/10) if j < 9 else p <= 1)
        membership[inside] = j
    assert (membership >= 0).all()
    return membership


def effective_weeks(counts):
    counts = np.asarray(counts)
    return float(counts.sum()**2 / np.square(counts).sum()) if counts.sum() else 0.0


def summarize_bin(y, p, inside, group, draws, n_groups):
    """Compute explicit support/status and all replicate statistics for one bin."""
    y, p, inside, group, draws = map(np.asarray, [y, p, inside, group, draws])
    count = np.bincount(group[inside], minlength=n_groups)
    positive = np.bincount(group[inside], weights=y[inside], minlength=n_groups)
    total_probability = np.bincount(group[inside], weights=p[inside], minlength=n_groups)
    denom = count[draws].sum(axis=1)
    observed, predicted = np.full(len(draws), np.nan), np.full(len(draws), np.nan)
    nonempty = denom > 0
    observed[nonempty] = positive[draws].sum(axis=1)[nonempty]/denom[nonempty]
    predicted[nonempty] = total_probability[draws].sum(axis=1)[nonempty]/denom[nonempty]
    valid = nonempty & np.isfinite(observed) & np.isfinite(predicted)
    n, successes, weeks = int(inside.sum()), int(valid.sum()), int((count > 0).sum())
    effective = effective_weeks(count)
    row = dict(n=n, positives=int(y[inside].sum()), predicted=float(p[inside].mean()) if n else None,
               observed=float(y[inside].mean()) if n else None, sparse=n < 30,
               occupied_weeks=weeks, effective_weeks=effective, thin_week_support=weeks <= 2 or effective < 2,
               resamples=len(draws), nonempty_resamples=int(nonempty.sum()), finite_resamples=successes,
               empty_resamples=int((~nonempty).sum()), nonfinite_nonempty_resamples=int((nonempty & ~valid).sum()),
               all_zero_outcomes=bool(n and y[inside].sum() == 0),
               all_one_outcomes=bool(n and y[inside].sum() == n))
    for metric, array in [("observed", observed), ("predicted", predicted)]:
        q = np.quantile(array[valid], [.025, .975], method="linear") if successes else [None, None]
        row[metric+"_low"], row[metric+"_high"] = [float(x) if x is not None else None for x in q]
        row[metric+"_degenerate"] = bool(successes and np.isclose(q[0], q[1], rtol=0, atol=1e-15))
    flags = []
    if not n: flags.append("empty_original_bin")
    if not successes: flags.append("zero_success")
    if n and weeks == 1: flags.append("single_week_support")
    if n and row["thin_week_support"]: flags.append("thin_week_support")
    if n and row["sparse"]: flags.append("sparse")
    if row["empty_resamples"]: flags.append("empty_resample_bins")
    if n and successes < 950: flags.append("fewer_than_950_finite_resamples")
    if row["observed_degenerate"]: flags.append("degenerate_observed_range")
    if row["predicted_degenerate"]: flags.append("degenerate_predicted_range")
    if row["all_zero_outcomes"]: flags.append("all_zero_outcomes")
    if row["all_one_outcomes"]: flags.append("all_one_outcomes")
    row["support_status"] = ";".join(flags) if flags else "ok"
    row["display_vertical_range"] = bool(n >= 30 and weeks >= 2 and successes >= 950 and not row["observed_degenerate"])
    return row, pd.DataFrame(dict(replicate=np.arange(len(draws)), n=denom,
                                 observed=observed, predicted=predicted, valid=valid))


def collect_reliability(protocol, all_predictions):
    pred, cases = all_predictions["uci_f70_h24"]
    assert len(pred) == protocol["reliability"]["expected_test_n"]
    first = pd.to_datetime(cases.first_observed_at)
    weeks = first.dt.to_period("W").astype(str).to_numpy()
    labels, group = np.unique(weeks, return_inverse=True)
    draws = np.random.default_rng(8401).integers(0, len(labels), (1000, len(labels)))
    membership = pd.DataFrame(dict(incident_id=pred.incident_id, first_observed_at=first.astype(str),
                                   first_observation_week=weeks, group=group, y=pred.y))
    counts = np.bincount(group)
    week_summary = pd.DataFrame(dict(group=np.arange(len(labels)), first_observation_week=labels,
                                     n=counts, positives=np.bincount(group, weights=pred.y).astype(int)))
    bins, replicates = [], []
    old_frames = [read(ROOT / "outputs" / folder / "reliability_bins.csv") for folder in
                  ["incidentlens_horizon_20261117/analysis", "incidentlens_reader_revision_20261118"]]
    for method in protocol["reliability"]["methods"]:
        p, y = pred[method].to_numpy(float), pred.y.to_numpy(int)
        assigned = bin_membership(p)
        membership[method+"_bin"] = assigned
        for j in range(10):
            inside = assigned == j
            row, samples = summarize_bin(y, p, inside, group, draws, len(labels))
            row.update(dataset="uci", horizon=24, fold="f70", method=method, bin=j, lower=j/10, upper=(j+1)/10)
            original_variant = ORIGINAL[method][1]
            for old in old_frames:
                ref = old[old.dataset.eq("uci") & old.horizon.eq(24) & old.fold.eq("f70") &
                          old.variant.eq(original_variant) & old.bin.eq(j)]
                if row["n"]:
                    assert len(ref) == 1
                    for field in ["n", "predicted", "observed"]:
                        close(row[field], ref.iloc[0][field], atol=1e-12)
                else:
                    assert len(ref) == 0
            # Independent direct row expansion, every replicate for every bin.
            # This verifies grouped arithmetic, including empty and sparse bins.
            direct_n, direct_y, direct_p = [], [], []
            rows_by_week = [np.flatnonzero(group == g) for g in range(len(labels))]
            for draw in draws:
                ids = np.concatenate([rows_by_week[g] for g in draw])
                ids = ids[inside[ids]]
                direct_n.append(len(ids))
                direct_y.append(float(y[ids].mean()) if len(ids) else np.nan)
                direct_p.append(float(p[ids].mean()) if len(ids) else np.nan)
            np.testing.assert_array_equal(samples.n, direct_n)
            close(samples.observed, direct_y, atol=2e-14)
            close(samples.predicted, direct_p, atol=2e-14)
            samples["method"], samples["bin"] = method, j
            bins.append(row)
            replicates.append(samples)
        assert sum(r["n"] for r in bins if r["method"] == method) == 2766
    draw_frame = pd.DataFrame(draws, columns=[f"draw_{i}" for i in range(len(labels))])
    draw_frame.insert(0, "replicate", np.arange(len(draws)))
    summary = dict(known_test_n=len(pred), occupied_weeks=len(labels), effective_weeks=effective_weeks(counts),
                   maximum_week_fraction=float(counts.max()/counts.sum()), resamples=1000,
                   methods=3, bins_per_method=10, original_bins=30,
                   current_panel_only=True, grouped_and_direct_row_expansion_agree=True)
    return pd.DataFrame(bins), pd.concat(replicates, ignore_index=True), draw_frame, membership, week_summary, summary


def frame_schema(frame):
    return dict(rows=len(frame), columns={k: str(v) for k, v in frame.dtypes.items()},
                null_counts={k: int(v) for k, v in frame.isna().sum().items()})


def reliability_support_summary(bins):
    # Explicit column access avoids pandas' DataFrame.sparse accessor.
    occupied = bins["n"].gt(0)
    return dict(occupied_bins=int(occupied.sum()), empty_bins=int((~occupied).sum()),
                sparse_occupied_bins=int((occupied & bins["sparse"]).sum()),
                thin_occupied_bins=int((occupied & bins["thin_week_support"]).sum()),
                zero_success_bins=int(bins["finite_resamples"].eq(0).sum()),
                zero_success_occupied_bins=int((occupied & bins["finite_resamples"].eq(0)).sum()),
                eligible_vertical_ranges=int(bins["display_vertical_range"].sum()),
                degenerate_observed_occupied_bins=int((occupied & bins["observed_degenerate"]).sum()),
                minimum_occupied_bin_finite_resamples=int(bins.loc[occupied, "finite_resamples"].min()))


def run(protocol_path, out):
    protocol_path, out = Path(protocol_path).resolve(), Path(out).resolve()
    protocol = json.loads(protocol_path.read_text())
    assert out.parent == HERE and out.name.startswith("outputs_saved"), "Output must stay in this experiment"
    assert not out.exists(), "Immutable output already exists; choose a new run path"
    assert protocol["status"] == "distribution-verification", "Unexpected protocol context"
    check_inputs(protocol)
    out.mkdir()
    frozen = out / "frozen_sources"
    frozen.mkdir()
    source_paths = [Path(__file__).resolve(), HERE / "test_saved_scores.py", protocol_path]
    for path in source_paths:
        shutil.copyfile(path, frozen / path.name)
    scores, wide, alignment, predictions = collect_scores(protocol)
    bins, replicates, draws, membership, weeks, reliability_summary = collect_reliability(protocol, predictions)
    frames = dict(final_logloss_long=scores, final_logloss_wide=wide, cohort_alignment=alignment,
                  reliability_bins=bins, reliability_replicates=replicates, week_draws=draws,
                  test_week_membership=membership, test_week_summary=weeks)
    for name, frame in frames.items():
        frame.to_csv(out / (name+".csv"), index=False)
    score_summary = dict(contexts=12, method_rows=48, supported=int(scores.supported.sum()),
                         unsupported=int((~scores.supported).sum()),
                         statuses={k: int(v) for k, v in scores.status.value_counts().items()},
                         identical_saved_cohorts_verified=True, original_displayed_brier_auroc_verified=True,
                         saved_logloss_independently_recomputed=True, evaluation_clipping=float(np.finfo(float).eps),
                         sigmoid_input_clipping=1e-6)
    reliability_summary.update(reliability_support_summary(bins))
    limitations = ["Ranges condition on saved forecasts, fixed calibration maps, fixed bins and known test outcomes.",
                  "Only first-observation test weeks are resampled; calibration fitting and missing labels are not resampled.",
                  "Pointwise percentiles are descriptive resampling ranges, without guaranteed or simultaneous coverage.",
                  "Empty-bin replicates are excluded from that bin's percentiles and reported; ranges condition on nonempty bins.",
                  "Sparse, thin-week and degenerate bins retain explicit flags; a zero-width range does not establish certainty.",
                  "Resampling test weeks does not cure the two-week calibration support limitation."]
    summary = dict(all_checks_passed=True, classifier_fits=0, calibrator_fits=0,
                   score_table=score_summary, reliability=reliability_summary, limitations=limitations)
    write_json(out / "summary.json", summary)
    text = "Saved-score analysis verified.\n" + json.dumps(score_summary, indent=2) + "\n\n" + json.dumps(reliability_summary, indent=2)
    text += "\n\n" + "\n".join(limitations) + "\n"
    (out / "SUMMARY_SAVED.txt").write_text(text)
    check_inputs(protocol)
    manifest = dict(protocol_path=str(protocol_path.relative_to(ROOT)), protocol_sha256=digest(protocol_path),
                    input_sha256=protocol["input_sha256"], paper_reference_sha256=protocol["paper_reference_sha256"],
                    source_sha256={str(p.relative_to(ROOT)): digest(p) for p in source_paths},
                    runtime=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                                 scipy=scipy.__version__, sklearn=sklearn.__version__),
                    schemas={name+".csv": frame_schema(frame) for name, frame in frames.items()},
                    reproduction="python -B studies/calibration_checks/analyze_saved_scores.py --protocol studies/calibration_checks/saved_scores_protocol.json --out studies/calibration_checks/outputs_saved_reproduced",
                    source_only=True, original_outputs_unchanged=True, paper_files_written=0)
    write_json(out / "manifest.json", manifest)
    hashes = {str(p.relative_to(out)): digest(p) for p in sorted(out.rglob("*")) if p.is_file()}
    write_json(out / "result_hashes.json", hashes)
    write_json(out / "COMPLETE.json", dict(all_checks_passed=True, classifier_fits=0, calibrator_fits=0,
                                           result_hashes_sha256=digest(out / "result_hashes.json"),
                                           manifest_sha256=digest(out / "manifest.json")))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=HERE / "saved_scores_protocol.json")
    parser.add_argument("--out", type=Path, default=HERE / "outputs_saved")
    args = parser.parse_args()
    print(json.dumps(run(args.protocol, args.out), indent=2))
