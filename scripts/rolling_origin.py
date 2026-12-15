"""Rolling-origin (expanding-window) temporal CV robustness check.

Tests whether the headline numbers are a single-split artifact by re-estimating them over several
expanding-window temporal folds: for each fold, train on the earliest blocks, test on the next.
Reports, per fold and as mean +/- std: creation-time AUROC (k=1, full population, leakage-safe),
the naive/leaky k=5 (all features), the full-population leakage-safe k=5, and the landmark k1->k5
under the STRICT feature set (reassignment twins excluded).
"""
import sys; sys.path.insert(0, "src")
import numpy as np, pandas as pd, yaml
from sklearn.metrics import roc_auc_score
from incidentlens.data.loader import load_event_log
from incidentlens.labels.difficulty import build_incident_facts, derive_labels
from incidentlens.features.builder import build_snapshot_features, make_encoder
from incidentlens.features.workload import congestion_features, add_congestion
from incidentlens.features.population import at_risk_mask
from incidentlens.pipeline import _keep_mask
from incidentlens.models.registry import build_models

cfg = yaml.safe_load(open("configs/experiment_default.yaml"))
raw = load_event_log(cfg); facts = build_incident_facts(raw); cong = congestion_features(raw, facts)
TGT = "difficult_incident"
STRICT = {"latest_assignment_group", "incident_state_changed"}  # reassignment twins -> excluded
terminal = cfg["analysis"]["terminal_states"]

order = facts.sort_values("opened_at", kind="mergesort").index.to_numpy()
N_BLOCKS = 6
blocks = np.array_split(order, N_BLOCKS)


def auc(k, train_ids, test_ids, target, drop_extra=(), leaky=False, cohort=None):
    labels = derive_labels(facts, train_ids, cfg).labels
    feats = add_congestion(build_snapshot_features(raw, k, cfg), cong)
    ids = feats.index if cohort is None else feats.index.intersection(cohort)
    feats = feats.loc[ids]
    tr = feats.index.intersection(train_ids); te = feats.index.intersection(test_ids)
    enc = make_encoder(cfg).fit(feats.loc[tr])
    Xtr, names = enc.transform(feats.loc[tr]); Xte, _ = enc.transform(feats.loc[te])
    if leaky:
        keep = np.ones(len(names), bool)  # admit everything (naive)
    else:
        keep = _keep_mask(names, target, exclude_elapsed=True)
        for i, n in enumerate(names):
            if any(n == d or n.startswith(d + "=") or n.startswith(d + "__") for d in drop_extra):
                keep[i] = False
    kn = [n for n, x in zip(names, keep) if x]
    ytr = labels.loc[tr, target].to_numpy(int); yte = labels.loc[te, target].to_numpy(int)
    if len(np.unique(ytr)) < 2 or len(np.unique(yte)) < 2:
        return float("nan")
    mdl = build_models(cfg)["gradient_boosting"].fit(Xtr[:, keep], ytr, feature_names=kn)
    return roc_auc_score(yte, mdl.predict_proba(Xte[:, keep]))


rows = []
for i in range(2, N_BLOCKS):  # need >=2 train blocks; test on block i
    train_ids = pd.Index(np.concatenate(blocks[:i]))
    test_ids = pd.Index(blocks[i])
    cohort = at_risk_mask(raw, 5, terminal); cohort = cohort[cohort].index
    r = {
        "fold": i - 1, "n_train": len(train_ids), "n_test": len(test_ids),
        "creation_k1": auc(1, train_ids, test_ids, TGT),
        "naive_k5": auc(5, train_ids, test_ids, TGT, leaky=True),
        "fullpop_safe_k5": auc(5, train_ids, test_ids, TGT),
        "landmark_strict_k1": auc(1, train_ids, test_ids, TGT, drop_extra=STRICT, cohort=cohort),
        "landmark_strict_k5": auc(5, train_ids, test_ids, TGT, drop_extra=STRICT, cohort=cohort),
    }
    rows.append(r)

df = pd.DataFrame(rows)
pd.set_option("display.float_format", lambda x: f"{x:.3f}")
print(df.to_string(index=False))
m, s = df.mean(numeric_only=True), df.std(numeric_only=True)
print("\nmean +/- std across folds:")
for c in ["creation_k1", "naive_k5", "fullpop_safe_k5", "landmark_strict_k1", "landmark_strict_k5"]:
    print(f"  {c:20s} {m[c]:.3f} +/- {s[c]:.3f}")
print(f"  landmark_strict gain (k5-k1): {(df.landmark_strict_k5-df.landmark_strict_k1).mean():+.3f} "
      f"+/- {(df.landmark_strict_k5-df.landmark_strict_k1).std():.3f}")
