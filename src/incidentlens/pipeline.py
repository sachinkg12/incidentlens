"""End-to-end pipeline: raw CSV -> labels -> snapshots -> models -> metrics/triage CSVs.

Runs one or more analysis *regimes* over {window k} x {target label} x {model}:
  - strict      : at-risk population (still open at event k) + elapsed excluded for resolution
  - operational : full population + elapsed included (operational upper bound)

Temporal split is primary. Encoders/thresholds fit on TRAIN only; final numbers from TEST.
"""
from __future__ import annotations

import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .data.loader import load_event_log
from .evaluation.metrics import compute_metrics, recall_at_budget
from .evaluation.triage import triage_report
from .features.builder import build_snapshot_features, make_encoder
from .features.leakage import assert_no_outcome_features, excluded_features_for
from .evaluation.calibration import expected_calibration_error, isotonic_calibrate, reliability_curve
from .evaluation.stats import delong_roc_test
from .features.population import at_risk_mask
from .features.target_encode import OOFTargetEncoder
from .features.workload import add_congestion, congestion_features
from .labels.difficulty import COMPONENT_LABELS, build_incident_facts, derive_labels
from .labels.future import FUTURE_TARGETS, build_future_labels
from .models.registry import build_models, gradient_boosting_backend
from .split import split_incidents

TARGETS = ["difficult_incident"] + COMPONENT_LABELS


def _keep_mask(feature_names: list[str], target: str, exclude_elapsed: bool) -> np.ndarray:
    excluded = excluded_features_for(target, exclude_elapsed=exclude_elapsed)
    keep = np.ones(len(feature_names), dtype=bool)
    for i, name in enumerate(feature_names):
        for base in excluded:
            if name == base or name.startswith(base + "=") or name.startswith(base + "__"):
                keep[i] = False
    return keep


def _pick_threshold(y_val, p_val) -> float:
    from sklearn.metrics import f1_score
    y_val = np.asarray(y_val, dtype=int)
    if len(np.unique(y_val)) < 2:
        return 0.5
    grid = np.unique(np.quantile(p_val, np.linspace(0.05, 0.95, 19)))
    best_t, best_f1 = 0.5, -1.0
    for t in grid:
        f1 = f1_score(y_val, (np.asarray(p_val) >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_t, best_f1 = float(t), f1
    return best_t


def run(config: dict, run_id: str, timestamp: str) -> dict:
    out_dir = Path(config["outputs"]["root_dir"]) / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    raw = load_event_log(config)
    facts = build_incident_facts(raw)

    if config["split"].get("strategy") == "stratified":
        provisional = derive_labels(facts, facts.index, config).labels["difficult_incident"]
        split = split_incidents(facts, config, strat=provisional)
    else:
        split = split_incidents(facts, config)

    label_res = derive_labels(facts, split.train, config)
    labels = label_res.labels
    congestion = congestion_features(raw, facts)

    regimes = config["analysis"]["regimes"]
    terminal_states = config["analysis"]["terminal_states"]
    budget = config["metrics"]["escalation_budget"]
    tp = config["triage_policy"]
    models_cfg = config["models"]["enabled"]

    all_metrics, all_triage, all_importance, coverage = [], [], [], []

    for k in config["snapshots"]["windows"]:
        feats_full = add_congestion(build_snapshot_features(raw, k, config), congestion)
        arm = at_risk_mask(raw, k, terminal_states)

        for regime in regimes:
            rname = regime["name"]
            if regime["population"] == "at_risk":
                keep_ids = feats_full.index[arm.reindex(feats_full.index).fillna(True).to_numpy()]
            else:
                keep_ids = feats_full.index
            feats = feats_full.loc[keep_ids]

            tr = feats.index.intersection(split.train)
            va = feats.index.intersection(split.val)
            te = feats.index.intersection(split.test)
            coverage.append({"regime": rname, "window_k": k, "n_incidents": len(feats),
                             "n_train": len(tr), "n_val": len(va), "n_test": len(te)})

            encoder = make_encoder(config).fit(feats.loc[tr])
            Xtr_all, names = encoder.transform(feats.loc[tr])
            Xva_all, _ = encoder.transform(feats.loc[va])
            Xte_all, _ = encoder.transform(feats.loc[te])
            assert_no_outcome_features(names)
            excl_elapsed = regime.get("exclude_elapsed_for_resolution", False)

            for target in TARGETS:
                if target not in labels.columns:
                    continue
                keep = _keep_mask(names, target, excl_elapsed)
                kept_names = [n for n, kp in zip(names, keep) if kp]
                Xtr, Xva, Xte = Xtr_all[:, keep], Xva_all[:, keep], Xte_all[:, keep]
                ytr = labels.loc[tr, target].to_numpy(dtype=int)
                yva = labels.loc[va, target].to_numpy(dtype=int)
                yte = labels.loc[te, target].to_numpy(dtype=int)

                for mname in models_cfg:
                    model = build_models(config)[mname]
                    model.fit(Xtr, ytr, feature_names=kept_names)
                    p_va = model.predict_proba(Xva)
                    p_te = model.predict_proba(Xte)
                    thr = _pick_threshold(yva, p_va)
                    m = compute_metrics(yte, p_te, threshold=thr)
                    m.update({"regime": rname, "window_k": k, "target": target,
                              "model": mname, "threshold": thr,
                              "recall_at_budget": recall_at_budget(yte, p_te, budget)})
                    all_metrics.append(m)

                    if target == "difficult_incident":
                        t = triage_report(yte, p_te, tp["low_threshold"], tp["high_threshold"])
                        t.update({"regime": rname, "window_k": k, "model": mname})
                        all_triage.append(t)
                        imp = model.importances(kept_names)
                        if imp:
                            for rank, (feat, val) in enumerate(sorted(imp.items(), key=lambda kv: -kv[1])[:15], 1):
                                all_importance.append({"regime": rname, "window_k": k, "model": mname,
                                                       "rank": rank, "feature": feat, "importance": val})

    if config.get("future_analysis", {}).get("enabled"):
        _run_future_analysis(config, raw, facts, split, congestion, out_dir)
    _clean_rq2(config, raw, facts, split, congestion, out_dir)  # the decisive accrual test

    metrics_df = pd.DataFrame(all_metrics)
    metrics_df.to_csv(out_dir / "metrics_all_regimes.csv", index=False)
    pd.DataFrame(all_triage).to_csv(out_dir / "triage_policy_results.csv", index=False)
    pd.DataFrame(all_importance).to_csv(out_dir / "feature_importance.csv", index=False)
    pd.DataFrame(coverage).to_csv(out_dir / "window_coverage.csv", index=False)
    _write_summaries(out_dir, raw, facts, labels, label_res.thresholds)

    manifest = {
        "run_id": run_id, "timestamp": timestamp,
        "dataset_name": raw.dataset_name, "dataset_hash": raw.dataset_hash,
        "n_incidents": raw.n_incidents, "n_events": raw.n_events,
        "split_strategy": split.strategy, "split_meta": split.meta,
        "n_train": len(split.train), "n_val": len(split.val), "n_test": len(split.test),
        "windows": config["snapshots"]["windows"], "targets": TARGETS,
        "regimes": regimes, "models": models_cfg,
        "gradient_boosting_backend": gradient_boosting_backend(),
        "seed": config["split"]["seed"], "python": sys.version.split()[0],
        "numpy": np.__version__, "pandas": pd.__version__, "platform": platform.platform(),
        "label_thresholds": label_res.thresholds,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    (out_dir / "config_used.json").write_text(json.dumps(config, indent=2, default=str))
    return {"out_dir": str(out_dir), "manifest": manifest, "metrics": metrics_df}


def _cohort_ids(config, raw, k):
    fa = config["future_analysis"]
    mode = fa.get("cohort_mode", "per_window_at_risk")
    kk = fa["cohort_window"] if mode == "fixed" else k
    m = at_risk_mask(raw, kk, config["analysis"]["terminal_states"])
    return m[m].index


def _future_matrices(config, raw, facts, split, congestion, k, target, cohort_ids):
    """Build train/val/test matrices for one (window, target): base features + OOF target encoding.
    Returns (indices, X, y) per split plus feature names. Future labels are post-k -> no exclusions.
    """
    use_te = config["future_analysis"].get("target_encoding", True)
    te_cols = config["features"]["target_encode_columns"]
    seed = config["split"]["seed"]

    feats = add_congestion(build_snapshot_features(raw, k, config), congestion)
    feats = feats.loc[feats.index.intersection(cohort_ids)]
    labels_k = build_future_labels(raw, k, config, facts).reindex(feats.index)

    idx = {"tr": feats.index.intersection(split.train),
           "va": feats.index.intersection(split.val),
           "te": feats.index.intersection(split.test)}

    base_df = feats.drop(columns=[c for c in te_cols if c in feats.columns]) if use_te else feats
    base_enc = make_encoder(config).fit(base_df.loc[idx["tr"]])
    X = {s: base_enc.transform(base_df.loc[idx[s]])[0] for s in idx}
    names = base_enc.transform(base_df.loc[idx["tr"]])[1]
    assert_no_outcome_features(names)

    y = {s: labels_k.loc[idx[s], target].to_numpy(dtype=int) for s in idx}
    if use_te:
        enc = OOFTargetEncoder(te_cols, seed=seed)
        X["tr"] = np.hstack([X["tr"], enc.fit_transform_train(feats.loc[idx["tr"]], y["tr"])])
        X["va"] = np.hstack([X["va"], enc.transform(feats.loc[idx["va"]])])
        X["te"] = np.hstack([X["te"], enc.transform(feats.loc[idx["te"]])])
        names = list(names) + enc.names_
    return idx, X, y, names, feats


def _run_future_analysis(config, raw, facts, split, congestion, out_dir):
    """Forecast task (per-window at-risk by default) + OOF target encoding + calibration.

    Future labels are strictly post-decision-point, so ALL decision-point features are fair game.
    Isotonic calibration (fit on val) makes the triage risk score trustworthy.
    """
    budget = config["metrics"]["escalation_budget"]
    tp = config["triage_policy"]
    models_cfg = config["models"]["enabled"]
    kmax = config["future_analysis"]["cohort_window"]
    windows = [w for w in config["snapshots"]["windows"] if w <= kmax]

    # Some datasets lack fields for a future target (e.g. no priority -> no future_escalation).
    available = set(build_future_labels(raw, min(windows), config, facts).columns)
    future_targets = [t for t in FUTURE_TARGETS if t in available]

    rows, triage_rows, imp_rows, cov, rel_rows = [], [], [], [], []
    for k in windows:
        cohort_ids = _cohort_ids(config, raw, k)
        cov_added = False
        for target in future_targets:
            idx, X, y, names, _ = _future_matrices(config, raw, facts, split, congestion, k, target, cohort_ids)
            if not cov_added:
                cov.append({"window_k": k, "n_cohort": len(idx["tr"]) + len(idx["va"]) + len(idx["te"]),
                            "n_train": len(idx["tr"]), "n_val": len(idx["va"]), "n_test": len(idx["te"])})
                cov_added = True
            for mname in models_cfg:
                model = build_models(config)[mname].fit(X["tr"], y["tr"], feature_names=names)
                thr = _pick_threshold(y["va"], model.predict_proba(X["va"]))
                p_raw = model.predict_proba(X["te"])
                p_cal = isotonic_calibrate(model.predict_proba(X["va"]), y["va"], p_raw)
                m = compute_metrics(y["te"], p_raw, threshold=thr)
                m.update({"window_k": k, "target": target, "model": mname, "threshold": thr,
                          "recall_at_budget": recall_at_budget(y["te"], p_raw, budget),
                          "ece_calibrated": expected_calibration_error(y["te"], p_cal)})
                rows.append(m)
                if target == "future_difficult":
                    t = triage_report(y["te"], p_cal, tp["low_threshold"], tp["high_threshold"])
                    t.update({"window_k": k, "model": mname})
                    triage_rows.append(t)
                    imp = model.importances(names)
                    if imp:
                        for rank, (feat, val) in enumerate(sorted(imp.items(), key=lambda kv: -kv[1])[:15], 1):
                            imp_rows.append({"window_k": k, "model": mname, "rank": rank,
                                             "feature": feat, "importance": val})
                    if mname == "gradient_boosting":
                        for r in reliability_curve(y["te"], p_cal):
                            r.update({"window_k": k}); rel_rows.append(r)

    pd.DataFrame(rows).to_csv(out_dir / "metrics_future.csv", index=False)
    pd.DataFrame(triage_rows).to_csv(out_dir / "triage_future.csv", index=False)
    pd.DataFrame(imp_rows).to_csv(out_dir / "feature_importance_future.csv", index=False)
    pd.DataFrame(cov).to_csv(out_dir / "future_coverage.csv", index=False)
    pd.DataFrame(rel_rows).to_csv(out_dir / "reliability_future.csv", index=False)


def _clean_rq2(config, raw, facts, split, congestion, out_dir):
    """The decisive RQ2 test: does more early information help, honestly?

    Holds the TERMINAL `difficult_incident` label (k-independent) and the POPULATION fixed,
    uses leakage-safe features (difficult exclusions + elapsed excluded), and varies ONLY the
    window k. Because both label and test incidents are identical across windows, the paired
    DeLong test (k=1 vs k=max) is valid — unlike a cross-window comparison of future labels
    (which change meaning with k) or of at-risk populations (which change composition with k).

    Two fixed populations:
      full         -- all incidents (the general early-prediction task)
      fixed_cohort -- incidents still open at the largest window (the hard survivors)
    """
    from .evaluation.metrics import bootstrap_ci
    from sklearn.metrics import roc_auc_score

    stats_cfg = config["metrics"]
    seed = config["split"]["seed"]
    windows = config["snapshots"]["windows"]
    kmax = max(windows)
    labels = derive_labels(facts, split.train, config).labels
    tgt = "difficult_incident"
    arm = at_risk_mask(raw, kmax, config["analysis"]["terminal_states"])
    populations = {"full": facts.index, "fixed_cohort": arm[arm].index}

    rows = []
    for popname, ids in populations.items():
        preds = {}
        for k in windows:
            feats = add_congestion(build_snapshot_features(raw, k, config), congestion)
            feats = feats.loc[feats.index.intersection(ids)]
            tr = feats.index.intersection(split.train)
            te = feats.index.intersection(split.test)
            enc = make_encoder(config).fit(feats.loc[tr])
            Xtr, names = enc.transform(feats.loc[tr])
            Xte, _ = enc.transform(feats.loc[te])
            keep = _keep_mask(names, tgt, exclude_elapsed=True)
            kn = [n for n, kp in zip(names, keep) if kp]
            ytr = labels.loc[tr, tgt].to_numpy(dtype=int)
            yte = labels.loc[te, tgt].to_numpy(dtype=int)
            model = build_models(config)["gradient_boosting"].fit(Xtr[:, keep], ytr, feature_names=kn)
            p = model.predict_proba(Xte[:, keep])
            preds[k] = (te, yte, p)
            lo, hi = bootstrap_ci(yte, p, roc_auc_score, stats_cfg["bootstrap_samples"], seed,
                                  stats_cfg["confidence_level"])
            auc = float(roc_auc_score(yte, p)) if len(np.unique(yte)) > 1 else float("nan")
            rows.append({"population": popname, "window_k": k, "n_test": len(te),
                         "positive_rate": float(yte.mean()), "auroc": auc,
                         "ci_low": lo, "ci_high": hi, "comparison": "", "p_value": ""})
        # Valid paired DeLong: same terminal label, same incidents, only the window differs.
        if 1 in preds and kmax in preds:
            i1, y1, p1 = preds[1]; ik, _, pk = preds[kmax]
            common = i1.intersection(ik)
            s1 = pd.Series(p1, index=i1).loc[common].to_numpy()
            sk = pd.Series(pk, index=ik).loc[common].to_numpy()
            yc = pd.Series(y1, index=i1).loc[common].to_numpy()
            d = delong_roc_test(yc, s1, sk)
            rows.append({"population": popname, "window_k": f"1v{kmax}", "n_test": len(common),
                         "positive_rate": "", "auroc": "", "ci_low": "", "ci_high": "",
                         "comparison": f"k1_vs_k{kmax}", "p_value": d["p_value"]})
    pd.DataFrame(rows).to_csv(out_dir / "metrics_clean_rq2.csv", index=False)


def _write_summaries(out_dir, raw, facts, labels, thresholds):
    ev = raw.events
    cat_cols = [c for c in ev.columns if str(ev[c].dtype) in ("string", "object")]
    num_cols = [c for c in ev.columns if c not in cat_cols and not c.startswith("_")]
    pd.DataFrame([{
        "dataset": raw.dataset_name, "n_incidents": raw.n_incidents, "n_events": raw.n_events,
        "median_events_per_incident": float(facts["n_events"].median()),
        "n_categorical_fields": len(cat_cols), "n_numeric_fields": len(num_cols),
        "overall_missing_rate": float(ev.drop(columns=[c for c in ev.columns if c.startswith("_")]).isna().mean().mean()),
    }]).to_csv(out_dir / "dataset_summary.csv", index=False)

    rows = []
    for lbl in labels.columns:
        rows.append({"label": lbl, "positive_count": int(labels[lbl].sum()),
                     "negative_count": int((~labels[lbl]).sum()),
                     "positive_rate": float(labels[lbl].mean()),
                     "threshold": json.dumps(thresholds.get(lbl, {}), default=str)})
    pd.DataFrame(rows).to_csv(out_dir / "label_summary.csv", index=False)
