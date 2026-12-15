"""Produce traceable creation-time and per-component tables for the paper (UCI-498).

Writes outputs/run_honest/creation_time_models.csv and component_accrual.csv so every
number in the paper's Table I and the per-component discussion traces to a committed file.
"""
import sys; sys.path.insert(0, "src")
from pathlib import Path
import numpy as np, pandas as pd, yaml
from sklearn.metrics import roc_auc_score, average_precision_score
from incidentlens.data.loader import load_event_log
from incidentlens.labels.difficulty import build_incident_facts, derive_labels
from incidentlens.split import split_incidents
from incidentlens.features.builder import build_snapshot_features, make_encoder
from incidentlens.features.workload import congestion_features, add_congestion
from incidentlens.features.population import at_risk_mask
from incidentlens.pipeline import _keep_mask
from incidentlens.models.registry import build_models

cfg = yaml.safe_load(open("configs/experiment_default.yaml"))
raw = load_event_log(cfg); facts = build_incident_facts(raw); split = split_incidents(facts, cfg)
labels = derive_labels(facts, split.train, cfg).labels; cong = congestion_features(raw, facts)
OUT = Path("outputs/run_honest"); OUT.mkdir(parents=True, exist_ok=True)


def fit_auc(k, target, ids, models):
    feats = add_congestion(build_snapshot_features(raw, k, cfg), cong)
    feats = feats.loc[feats.index.intersection(ids)]
    tr = feats.index.intersection(split.train); te = feats.index.intersection(split.test)
    enc = make_encoder(cfg).fit(feats.loc[tr])
    Xtr, names = enc.transform(feats.loc[tr]); Xte, _ = enc.transform(feats.loc[te])
    keep = _keep_mask(names, target, exclude_elapsed=True); kn = [n for n, x in zip(names, keep) if x]
    ytr = labels.loc[tr, target].to_numpy(int); yte = labels.loc[te, target].to_numpy(int)
    out = {}
    for m in models:
        mdl = build_models(cfg)[m].fit(Xtr[:, keep], ytr, feature_names=kn)
        p = mdl.predict_proba(Xte[:, keep])
        out[m] = (roc_auc_score(yte, p) if len(np.unique(yte)) > 1 else float("nan"),
                  average_precision_score(yte, p))
    return out, yte

# Table I: creation-time (k=1, full pop, leakage-safe difficult), all models
models = ["majority_baseline", "priority_only_baseline", "logistic_regression",
          "random_forest", "gradient_boosting"]
res, _ = fit_auc(1, "difficult_incident", facts.index, models)
pd.DataFrame([{"model": m, "auroc": round(res[m][0], 3), "auprc": round(res[m][1], 3)}
             for m in models]).to_csv(OUT / "creation_time_models.csv", index=False)

# Per-component accrual on the fixed cohort (strict leakage-safe), GB
fixed = at_risk_mask(raw, 5, cfg["analysis"]["terminal_states"])
fixed = fixed[fixed].index
rows = []
for target in ["difficult_incident", "long_resolution", "high_reassignment", "high_priority", "reopened"]:
    a1 = fit_auc(1, target, fixed, ["gradient_boosting"])[0]["gradient_boosting"][0]
    a5 = fit_auc(5, target, fixed, ["gradient_boosting"])[0]["gradient_boosting"][0]
    pos = float(labels.loc[labels.index.intersection(fixed), target].mean())
    rows.append({"target": target, "pos_rate": round(pos, 3), "k1": round(a1, 3), "k5": round(a5, 3)})
pd.DataFrame(rows).to_csv(OUT / "component_accrual.csv", index=False)

print("creation_time_models.csv:")
print(pd.read_csv(OUT / "creation_time_models.csv").to_string(index=False))
print("\ncomponent_accrual.csv (fixed cohort, strict, GB):")
print(pd.read_csv(OUT / "component_accrual.csv").to_string(index=False))
