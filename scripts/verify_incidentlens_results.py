"""Check saved audit predictions against source log eligibility and labels."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from incidentlens.data.loader import load_event_log
from incidentlens.labels.difficulty import build_incident_facts, derive_labels
from incidentlens.evaluation.provenance import digest_file, frame_digest, json_digest

parser = argparse.ArgumentParser()
parser.add_argument("--run", default="outputs/incidentlens_20261116_v2")
OUT = Path(parser.parse_args().run)
metrics = pd.read_csv(OUT / "metrics.csv")
assert metrics.key.is_unique
assert not (OUT / "RUNNING.csv").exists()
manifest = json.loads((OUT / "manifest.json").read_text())
for name, expected in manifest["source_hashes"].items():
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == expected, name
datasets = pd.read_csv(OUT / "datasets.csv").set_index("dataset")
counts = {"rows": len(metrics), "verified_predictions": 0, "supported_fits": 0,
          "unsupported_comparisons": 0, "source_hashes_verified": len(manifest["source_hashes"]),
          "fit_provenance_verified": 0, "post_resolution_forecasts": 0}

for ds, cfg in manifest["configs"].items():
    raw = load_event_log(cfg)
    assert raw.dataset_hash == datasets.loc[ds, "hash"]
    facts = build_incident_facts(raw)
    ev = raw.events
    valid = facts.resolution_hours.gt(0) & np.isfinite(facts.resolution_hours)
    ordered = facts.sort_values("opened_at", kind="mergesort").index
    latest = ev.groupby("incident_id").sys_updated_at.max()
    maturity_cols = [latest, facts.resolved_at]
    if "closed_at" in ev:
        maturity_cols.append(ev.groupby("incident_id").closed_at.max())
    maturity = pd.concat(maturity_cols, axis=1).max(axis=1).where(facts.resolved_at.notna())

    def observed_open(k):
        actual = ev[ev.event_idx.eq(k-1)].set_index("incident_id").sys_updated_at
        terminal = ev[ev.event_idx.lt(k) & ev.incident_state.isin(cfg["analysis"]["terminal_states"])].incident_id.unique()
        elapsed = (actual-facts.opened_at.reindex(actual.index)).dt.total_seconds()/3600
        allowed = elapsed.ge(0) & actual.notna() & facts.resolved_at.reindex(actual.index).gt(actual)
        return actual.index[allowed].difference(terminal), actual, elapsed

    for r in metrics[metrics.dataset.eq(ds)].itertuples():
        if r.fold == "main":
            cut = facts.loc[ordered[int(round(.7*len(ordered)))],"opened_at"]
            start = facts.loc[ordered[int(round(.8*len(ordered)))],"opened_at"]
            stop = pd.Timestamp.max
        else:
            fraction = int(r.fold.removeprefix("roll"))/100
            cut = facts.loc[ordered[int(round(fraction*len(ordered)))],"opened_at"]
            start = cut
            endpoint = min(int(round((fraction+.2)*len(ordered))),len(ordered))
            stop = facts.loc[ordered[endpoint],"opened_at"] if endpoint<len(ordered) else pd.Timestamp.max
        train = facts.index[valid & facts.opened_at.lt(cut) & maturity.lt(cut)]
        test = facts.index[valid & facts.opened_at.ge(start) & facts.opened_at.lt(stop)]
        threshold = facts.loc[train,"resolution_hours"].quantile(r.percentile/100)
        if r.cohort == "all_capped":
            eligible = facts.index[valid]
        elif r.cohort == "fixed_open5":
            eligible, _, _ = observed_open(5)
            eligible = eligible.intersection(facts.index[valid])
        else:
            eligible, actual, age = observed_open(r.window_k)
            eligible = eligible.intersection(facts.index[valid])
            if r.cohort == "prethreshold":
                eligible = eligible.intersection(age.index[age.le(threshold)])
        tr, te = facts.index.intersection(train).intersection(eligible), facts.index.intersection(test).intersection(eligible)
        assert set(tr).isdisjoint(te)
        assert len(tr)==r.n_train and len(te)==r.n_test, r.key
        y = (facts.resolution_hours.gt(threshold).astype(int) if r.target == "long" else
             derive_labels(facts, train, cfg).labels.difficult_incident.astype(int))
        path = OUT / "predictions" / (r.key+".csv.gz")
        if r.status != "ok":
            assert min(len(tr),len(te))<10 or y.loc[tr].nunique()<2 or y.loc[te].nunique()<2
            assert not path.exists()
            counts["unsupported_comparisons"] += 1
            continue
        p = pd.read_csv(path, dtype={"incident_id":str})
        provenance = json.loads((OUT / "predictions" / (r.key+".meta.json")).read_text())
        assert digest_file(path) == provenance["prediction_sha256"], r.key
        assert json_digest(provenance["inputs"]) == provenance["input_fingerprint"], r.key
        inputs = provenance["inputs"]
        assert inputs["runtime"]["source_hashes"] == manifest["source_hashes"]
        assert inputs["runtime"]["versions"] == manifest["versions"]
        assert inputs["config"] == cfg
        assert inputs["train_labels"] == frame_digest(y.loc[tr])
        assert inputs["test_labels"] == frame_digest(y.loc[te])
        assert inputs["train_ids"] == frame_digest(pd.Series(tr.astype(str)))
        assert inputs["test_ids"] == frame_digest(pd.Series(te.astype(str)))
        assert inputs["bootstrap_samples"] == manifest["bootstrap_samples"]
        assert not any("arrival" in n or "backlog" in n for n in inputs["encoded_names"])
        assert not {"resolved_at", "closed_at", "made_sla", "closed_code", "resolved_by"}.intersection(inputs["encoded_names"])
        counts["fit_provenance_verified"] += 1
        assert p.incident_id.is_unique
        assert p.incident_id.tolist()==te.astype(str).tolist(), r.key
        assert np.array_equal(p.y.to_numpy(int),y.loc[te].to_numpy(int)), r.key
        assert np.isfinite(p.p).all() and p.p.between(0,1).all()
        assert abs(roc_auc_score(p.y,p.p)-r.auroc)<1e-12
        assert abs(average_precision_score(p.y,p.p)-r.auprc)<1e-12
        assert abs(p.y.mean()-r.positive_rate)<1e-12
        if r.cohort != "all_capped":
            actual = ev[ev.event_idx.eq(r.window_k-1)].set_index("incident_id").sys_updated_at
            assert pd.to_datetime(p.decision_at).tolist()==actual.loc[te].tolist()
            assert facts.loc[te,"resolved_at"].gt(actual.loc[te]).all()
        counts["supported_fits"] += 1
        counts["verified_predictions"] += len(p)

pairs = pd.read_csv(OUT / "paired_comparisons.csv")
indexed = metrics.set_index("key")
for r in pairs.itertuples():
    assert abs(indexed.loc[r.key1,"auroc"]-indexed.loc[r.key0,"auroc"]-r.delta)<1e-12
counts["paired_contrasts_verified"] = len(pairs)
counts["all_checks_passed"] = True
(OUT / "verification.json").write_text(json.dumps(counts,indent=2))
print(json.dumps(counts,indent=2))
