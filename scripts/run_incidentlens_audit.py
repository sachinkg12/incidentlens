"""Reproduce the INCIDENTLENS audit. Writes ONLY raw research outputs in the code repo.

No manuscript assets are produced by this script. Every model prediction is saved
with its incident, label, and decision time; aggregate tables can be rechecked.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import sklearn
import yaml
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import scipy

from incidentlens.data.loader import load_event_log
from incidentlens.evaluation.forecast_audit import (
    completion_times, eligible_before_threshold, prefix_status, purged_train_ids,
)
from incidentlens.evaluation.provenance import (
    array_digest, digest_file, ensure_manifest, frame_digest, json_digest, write_json_atomic,
)
from incidentlens.features.builder import build_snapshot_features, make_encoder
from incidentlens.labels.difficulty import build_incident_facts, derive_labels
from incidentlens.pipeline import _keep_mask

CONFIGS = {
    "uci": "configs/experiment_default.yaml", "bpic2013": "configs/dataset_bpic2013.yaml",
    "bpic2014": "configs/dataset_bpic2014.yaml", "helpdesk": "configs/dataset_helpdesk.yaml",
}


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def runtime_signature():
    sources = sorted((ROOT / "src").rglob("*.py")) + [Path(__file__).resolve()]
    return {"source_hashes": {str(p.relative_to(ROOT)): digest_file(p) for p in sources},
            "versions": {"python": sys.version, "numpy": np.__version__,
                         "pandas": pd.__version__, "sklearn": sklearn.__version__,
                         "scipy": scipy.__version__}}


def audit_feature_frame(raw, k, cfg, ds):
    """Frozen v2 policy: no unverified arrival/backlog or outcome features."""
    frame = build_snapshot_features(raw, k, cfg)
    drop = ["knowledge_0", "notify_0"]
    if ds == "bpic2014":
        drop += ["category_0", "subcategory_0", "cmdb_ci_0", "priority_0", "impact_0", "urgency_0"]
    return frame.drop(columns=drop, errors="ignore")


def make_model(name, seed):
    if name == "gb":
        return HistGradientBoostingClassifier(max_iter=200, learning_rate=.05,
            max_depth=4, l2_regularization=1, early_stopping=False,
            class_weight="balanced", random_state=seed)
    if name == "lr":
        return make_pipeline(StandardScaler(), LogisticRegression(
            C=1, max_iter=2000, class_weight="balanced", random_state=seed))
    raise ValueError(f"Unknown model: {name}")


def interval(y, p, samples=500, seed=8401):
    if len(np.unique(y)) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    values = []
    for _ in range(samples):
        idx = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
        values.append(roc_auc_score(y[idx], p[idx]))
    return tuple(np.quantile(values, [.025, .975]))


class Study:
    def __init__(self, out: Path, bootstrap: int):
        self.out, self.bootstrap = out, bootstrap
        self.pred = out / "predictions"
        self.pred.mkdir(parents=True, exist_ok=True)
        self.rows, self.datasets, self.folds = [], [], []
        self.runtime = runtime_signature()

    def fit(self, ds, fold, target, percentile, cohort, k, policy, model_name,
            feats, y, train_ids, test_ids, cfg, status, seed=42):
        key = f"{ds}_{fold}_{target}_q{percentile}_{cohort}_k{k}_{policy}_{model_name}_s{seed}"
        path = self.pred / (key + ".csv.gz")
        sidecar = self.pred / (key + ".meta.json")
        tr, te = feats.index.intersection(train_ids), feats.index.intersection(test_ids)
        meta = dict(key=key, dataset=ds, fold=fold, target=target, percentile=percentile,
                    cohort=cohort, window_k=k, policy=policy, model=model_name, seed=seed,
                    n_train=len(tr), n_test=len(te))
        if min(len(tr), len(te)) < 10 or y.loc[tr].nunique() < 2 or y.loc[te].nunique() < 2:
            if path.exists() or sidecar.exists():
                raise ValueError(f"Cached fit no longer has the same class support: {key}")
            self.rows.append({**meta, "status": "insufficient_class_support"})
            return
        selected = feats.copy()
        static = [c for c in selected if c.endswith("_0") or c.startswith("open_")]
        if policy in {"static", "no_entities", "no_arrivals"}:
            selected = selected[static]
            if policy == "no_entities":
                entities = {f"{c}_0" for c in cfg["features"]["high_cardinality_columns"]}
                selected = selected.drop(columns=list(entities), errors="ignore")
        elif policy == "elapsed":
            selected = selected[["elapsed_hours"]]
        elif policy == "static_plus_elapsed":
            selected = selected[static + ["elapsed_hours"]]
        enc = make_encoder(cfg).fit(selected.loc[tr])
        xtr, names = enc.transform(selected.loc[tr])
        xte, _ = enc.transform(selected.loc[te])
        if policy == "legacy" or (target == "composite" and policy == "static"):
            keep = _keep_mask(names, "difficult_incident", exclude_elapsed=True)
            xtr, xte = xtr[:, keep], xte[:, keep]
            names = [n for n, retained in zip(names, keep) if retained]
        xtr, xte = np.nan_to_num(xtr), np.nan_to_num(xte)
        model = make_model(model_name, seed)
        yt = y.loc[te].to_numpy(int)
        inputs = dict(config=cfg, model_params=model.get_params(deep=True), runtime=self.runtime,
            train_frame=frame_digest(selected.loc[tr]), test_frame=frame_digest(selected.loc[te]),
            train_labels=frame_digest(y.loc[tr]), test_labels=frame_digest(y.loc[te]),
            train_ids=frame_digest(pd.Series(tr.astype(str))), test_ids=frame_digest(pd.Series(te.astype(str))),
            decision_times=frame_digest(status.loc[te]), encoded_names=names,
            xtrain=array_digest(xtr), xtest=array_digest(xte),
            bootstrap_samples=self.bootstrap, bootstrap_seed=8401, confidence_level=.95)
        fingerprint = json_digest(inputs)
        if path.exists() or sidecar.exists():
            if not path.exists() or not sidecar.exists():
                raise ValueError(f"Incomplete or unversioned prediction cache: {key}; use a fresh directory")
            cached = json.loads(sidecar.read_text())
            if cached["input_fingerprint"] != fingerprint:
                raise ValueError(f"Incompatible cached inputs: {key}; use a fresh directory")
            if digest_file(path) != cached["prediction_sha256"]:
                raise ValueError(f"Prediction cache integrity failure: {key}")
            saved = pd.read_csv(path, dtype={"incident_id": str})
            if saved.incident_id.tolist() != te.astype(str).tolist() or not np.array_equal(saved.y, yt):
                raise ValueError(f"Cached prediction identity or label mismatch: {key}")
            p = saved.p.to_numpy(float)
            lo, hi = cached["auc_interval"]
        else:
            with threadpool_limits(limits=1):
                model.fit(xtr, y.loc[tr].to_numpy(int))
                p = model.predict_proba(xte)[:, 1]
            saved = pd.DataFrame({"incident_id": te, "y": yt, "p": p,
                                  "decision_at": status.loc[te, "decision_at"].astype(str).to_numpy()})
            if "opened_at" in status:
                saved["opened_at"] = status.loc[te, "opened_at"].astype(str).to_numpy()
            temp = path.with_name(path.name + ".tmp")
            saved.to_csv(temp, index=False, compression="gzip")
            temp.replace(path)
            lo, hi = interval(yt, p, samples=self.bootstrap)
            # Store concrete, serializable provenance as well as the digest.
            provenance = json.loads(json.dumps(inputs, sort_keys=True, default=str))
            write_json_atomic(sidecar, dict(input_fingerprint=fingerprint, inputs=provenance,
                prediction_sha256=digest_file(path), auc_interval=[float(lo), float(hi)]))
        self.rows.append({**meta, "status": "ok", "positive_rate": float(yt.mean()),
                          "auroc": roc_auc_score(yt, p), "auprc": average_precision_score(yt, p),
                          "auc_low": lo, "auc_high": hi})
        pd.DataFrame(self.rows).to_csv(self.out / "metrics.csv", index=False)
        print(f"{key}: n={len(te)} AUC={roc_auc_score(yt,p):.3f} AP={average_precision_score(yt,p):.3f}", flush=True)

    def dataset(self, ds, cfg):
        raw = load_event_log(cfg)
        facts = build_incident_facts(raw)
        completed = completion_times(raw, facts)
        valid = facts.resolution_hours.gt(0) & np.isfinite(facts.resolution_hours)
        ordered = facts.sort_values("opened_at", kind="mergesort").index
        cutoff = facts.loc[ordered[int(round(.7 * len(ordered)))], "opened_at"]
        test_start = facts.loc[ordered[int(round(.8 * len(ordered)))], "opened_at"]
        train = purged_train_ids(facts, completed, cutoff)
        test = facts.index[valid & facts.opened_at.ge(test_start)]
        states = cfg["analysis"]["terminal_states"]
        status = {k: prefix_status(raw, facts, k, states) for k in (1, 2, 3, 5)}
        first = raw.events[raw.events.event_idx.eq(0)].set_index("incident_id")
        metadata = dict(dataset=ds, dataset_name=raw.dataset_name, hash=raw.dataset_hash,
            n_incidents=raw.n_incidents, n_events=raw.n_events, n_valid=int(valid.sum()),
            missing_resolution=int(facts.resolved_at.isna().sum()),
            nonpositive_duration=int(facts.resolution_hours.le(0).sum()),
            first_terminal=int(first.incident_state.isin(states).sum()),
            first_after_open=int((first.sys_updated_at - facts.opened_at).gt(pd.Timedelta(0)).sum()),
            train_cutoff=str(cutoff), test_start=str(test_start), n_train=len(train), n_test=len(test),
            unpurged_train=int(facts.opened_at.lt(cutoff).sum()),
            start=str(facts.opened_at.min()), end=str(facts.opened_at.max()))
        self.datasets.append(metadata)
        pd.DataFrame(self.datasets).to_csv(self.out / "datasets.csv", index=False)
        print(f"DATASET {metadata}", flush=True)

        features = {k: audit_feature_frame(raw, k, cfg, ds) for k in (1, 2, 3, 5)}

        threshold = float(facts.loc[train, "resolution_hours"].quantile(.75))
        for k in (1, 2, 3, 5):
            y = facts.resolution_hours.gt(threshold).astype(int)
            populations = {
                "all_capped": facts.index[valid],
                "open": facts.index[valid & status[k].open_supported],
                "prethreshold": facts.index[valid & eligible_before_threshold(status[k], threshold)],
            }
            for cohort, ids in populations.items():
                for policy in ("static", "dynamic"):
                    self.fit(ds, "main", "long", 75, cohort, k, policy, "gb", features[k], y,
                             train.intersection(ids), test.intersection(ids), cfg, status[k])
                if cohort == "prethreshold" and k in (1, 5):
                    for policy in ("static", "elapsed"):
                        self.fit(ds, "main", "long", 75, cohort, k, policy, "lr", features[k], y,
                                 train.intersection(ids), test.intersection(ids), cfg, status[k])
                    for policy in ("elapsed", "static_plus_elapsed"):
                        self.fit(ds, "main", "long", 75, cohort, k, policy, "gb", features[k], y,
                                 train.intersection(ids), test.intersection(ids), cfg, status[k])
            for cohort, ids in populations.items():
                self.folds.append(dict(dataset=ds, fold="main", percentile=75, window_k=k,
                    cohort=cohort, threshold_hours=threshold, n_train=len(train.intersection(ids)),
                    n_test=len(test.intersection(ids)),
                    positive_rate=float(y.loc[test.intersection(ids)].mean())))

        if ds == "uci":
            labels = derive_labels(facts, train, cfg).labels.difficult_incident.astype(int)
            fixed = facts.index[valid & status[5].open_supported]
            for k in (1, 2, 3, 5):
                for cohort, ids in {"all_capped": facts.index[valid], "open": facts.index[valid & status[k].open_supported],
                                    "fixed_open5": fixed}.items():
                    for policy in ("static", "legacy", "dynamic"):
                        self.fit(ds, "main", "composite", 75, cohort, k, policy, "gb", features[k], labels,
                                 train.intersection(ids), test.intersection(ids), cfg, status[k])
            # Sensitivity checks were fixed before reading these new test metrics.
            for q in (50, 90):
                self.duration_sensitivity(ds, "main", q, facts, train, test, status, features, cfg)
            for fraction in (.4, .6, .8):
                traincut = facts.loc[ordered[int(round(fraction * len(ordered)))], "opened_at"]
                stop_idx = min(int(round((fraction + .2) * len(ordered))), len(ordered))
                teststop = facts.loc[ordered[stop_idx], "opened_at"] if stop_idx < len(ordered) else pd.Timestamp.max
                tr = purged_train_ids(facts, completed, traincut)
                te = facts.index[valid & facts.opened_at.ge(traincut) & facts.opened_at.lt(teststop)]
                self.duration_sensitivity(ds, f"roll{int(fraction*100)}", 75, facts, tr, te, status, features, cfg)
            for k in (1, 5):
                y = facts.resolution_hours.gt(threshold).astype(int)
                ids = facts.index[valid & eligible_before_threshold(status[k], threshold)]
                for seed in (17, 91):
                    for policy in ("static", "dynamic"):
                        self.fit(ds, "main", "long", 75, "prethreshold", k, policy, "gb", features[k], y,
                                 train.intersection(ids), test.intersection(ids), cfg, status[k], seed)
                self.fit(ds, "main", "long", 75, "prethreshold", k, "no_entities", "gb", features[k], y,
                         train.intersection(ids), test.intersection(ids), cfg, status[k])
        pd.DataFrame(self.folds).to_csv(self.out / "cohorts.csv", index=False)

    def duration_sensitivity(self, ds, fold, q, facts, train, test, status, features, cfg):
        threshold = float(facts.loc[train, "resolution_hours"].quantile(q / 100))
        y = facts.resolution_hours.gt(threshold).astype(int)
        valid = facts.resolution_hours.gt(0) & np.isfinite(facts.resolution_hours)
        for k in (1, 5):
            ids = facts.index[valid & eligible_before_threshold(status[k], threshold)]
            self.folds.append(dict(dataset=ds, fold=fold, percentile=q, window_k=k,
                cohort="prethreshold", threshold_hours=threshold,
                n_train=len(train.intersection(ids)), n_test=len(test.intersection(ids)),
                positive_rate=float(y.loc[test.intersection(ids)].mean())))
            for policy in ("static", "dynamic"):
                self.fit(ds, fold, "long", q, "prethreshold", k, policy, "gb", features[k], y,
                         train.intersection(ids), test.intersection(ids), cfg, status[k])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="outputs/incidentlens_20261116_v2")
    parser.add_argument("--datasets", nargs="+", default=list(CONFIGS))
    parser.add_argument("--bootstrap", type=int, default=500)
    args = parser.parse_args()
    out = Path(args.out)
    config = {ds: yaml.safe_load(Path(CONFIGS[ds]).read_text()) for ds in args.datasets}
    signature = runtime_signature()
    manifest = dict(protocol="v2: strictly unresolved, no workload, fingerprinted fits", python=sys.version,
        platform=platform.platform(), numpy=np.__version__, pandas=pd.__version__, sklearn=sklearn.__version__,
        model="HistGradientBoostingClassifier", max_iter=200, max_depth=4, learning_rate=.05,
        l2_regularization=1, early_stopping=False, class_weight="balanced", seeds=[42, 17, 91],
        bootstrap_samples=args.bootstrap, confidence_level=.95, configs=config,
        source_hashes=signature["source_hashes"], versions=signature["versions"],
        dataset_hashes={ds: digest_file(cfg["dataset"]["path"]) for ds, cfg in config.items()})
    ensure_manifest(out, manifest)
    pd.DataFrame(columns=["status"]).to_csv(out / "RUNNING.csv", index=False)
    study = Study(out, args.bootstrap)
    for ds, cfg in config.items():
        study.dataset(ds, cfg)
    # Preserve unsupported final comparisons too; there may be no later
    # successful fit to trigger the incremental metric-table write.
    pd.DataFrame(study.rows).to_csv(out / "metrics.csv", index=False)
    (out / "RUNNING.csv").unlink()
    (out / "COMPLETE.json").write_text(json.dumps({"fits": len(study.rows), "datasets": study.datasets}, indent=2))


if __name__ == "__main__":
    main()
