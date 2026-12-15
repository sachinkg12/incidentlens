"""Landmark-cohort feature-sensitivity of the residual accrual (paper Table II, rows 1-3).

Shows how the residual accrual on the landmark cohort (incidents still open at the largest window,
terminal difficult label) depends on which within-window features are deemed leakage-safe. Static
and congestion features do not vary with the window, so they are flat by construction; the residual
comes entirely from within-window features, and whether each is "signal" or a "leak twin" is the
judgment the paper makes explicit. Writes outputs/run_honest/feature_sensitivity.csv.
"""
import sys; sys.path.insert(0, "src")
from pathlib import Path
import numpy as np, pandas as pd, yaml
from sklearn.metrics import roc_auc_score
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
fixed = at_risk_mask(raw, 5, cfg["analysis"]["terminal_states"]); fixed = fixed[fixed].index
TGT = "difficult_incident"

# within-window feature groups (the count accumulators are already dropped by _keep_mask)
REASS_TWINS = {"latest_assignment_group", "incident_state_changed"}  # boolean/identity of a reassignment
CURRENT_STATE = {"latest_state"}
DIAG_CHANGE = {"priority_changed", "impact_changed", "urgency_changed",
               "category_changed", "subcategory_changed"}
ALL_WINDOWED = REASS_TWINS | CURRENT_STATE | DIAG_CHANGE


def auroc(k, drop):
    feats = add_congestion(build_snapshot_features(raw, k, cfg), cong)
    feats = feats.loc[feats.index.intersection(fixed)]
    tr = feats.index.intersection(split.train); te = feats.index.intersection(split.test)
    enc = make_encoder(cfg).fit(feats.loc[tr])
    Xtr, names = enc.transform(feats.loc[tr]); Xte, _ = enc.transform(feats.loc[te])
    keep = _keep_mask(names, TGT, exclude_elapsed=True)
    for i, n in enumerate(names):
        if any(n == d or n.startswith(d + "=") or n.startswith(d + "__") for d in drop):
            keep[i] = False
    kn = [n for n, x in zip(names, keep) if x]
    ytr = labels.loc[tr, TGT].to_numpy(int); yte = labels.loc[te, TGT].to_numpy(int)
    mdl = build_models(cfg)["gradient_boosting"].fit(Xtr[:, keep], ytr, feature_names=kn)
    return roc_auc_score(yte, mdl.predict_proba(Xte[:, keep]))


rows = [
    ("static + congestion only", ALL_WINDOWED),
    ("+ qualitative early signals (state, change flags)", REASS_TWINS),
    ("+ reassignment-twin features (excluded as leak)", set()),
]
out = [{"feature_set": name, "k1": round(auroc(1, drop), 3), "k5": round(auroc(5, drop), 3)}
       for name, drop in rows]
df = pd.DataFrame(out)
Path("outputs/run_honest").mkdir(parents=True, exist_ok=True)
df.to_csv("outputs/run_honest/feature_sensitivity.csv", index=False)
print(df.to_string(index=False))
