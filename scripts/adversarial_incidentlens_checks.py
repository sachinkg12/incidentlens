"""Isolated reviewer probes; never changes the existing paper evidence run."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from run_incidentlens_audit import Study, CONFIGS
from incidentlens.data.loader import load_event_log
from incidentlens.labels.difficulty import build_incident_facts
from incidentlens.evaluation.forecast_audit import (
    causal_arrivals, completion_times, eligible_before_threshold, prefix_status, purged_train_ids,
)
from incidentlens.features.builder import build_snapshot_features

OUT = ROOT / "outputs/adversarial_20261116"
OUT.mkdir(parents=True,exist_ok=True)


def cache_probe():
    ids = pd.Index([f"case{i:03d}" for i in range(80)])
    values = np.tile(np.arange(20),4).astype(float)
    f = pd.DataFrame({"elapsed_hours": values},index=ids)
    y = pd.Series(values>=10,index=ids).astype(int)
    train,test=ids[:60],ids[60:]
    status=pd.DataFrame({"decision_at":pd.Timestamp("2020-01-01")},index=ids)
    cfg={"features":{"high_cardinality_columns":[],"rare_level_min_count":1}}
    a=Study(OUT/"cache_reuse",10)
    a.fit("toy","main","long",75,"prethreshold",1,"elapsed","lr",f,y,train,test,cfg,status)
    # Same incident identities and labels; invert only the training feature.
    changed=f.copy()
    changed.loc[train,"elapsed_hours"]=-changed.loc[train,"elapsed_hours"]
    b=Study(OUT/"cache_reuse",10)
    b.fit("toy","main","long",75,"prethreshold",1,"elapsed","lr",changed,y,train,test,cfg,status)
    fresh=Study(OUT/"cache_fresh",10)
    fresh.fit("toy","main","long",75,"prethreshold",1,"elapsed","lr",changed,y,train,test,cfg,status)
    result={"initial_auc":a.rows[0]["auroc"],"changed_training_cached_auc":b.rows[0]["auroc"],
            "changed_training_fresh_auc":fresh.rows[0]["auroc"],"bug_reproduced":b.rows[0]["auroc"]!=fresh.rows[0]["auroc"]}
    (OUT/"cache_failure.json").write_text(json.dumps(result,indent=2))
    print("CACHE PROBE",result,flush=True)


def baselines():
    study=Study(OUT/"matched_baselines",100)
    for ds in ("uci","bpic2013","bpic2014"):
        cfg=yaml.safe_load((ROOT/CONFIGS[ds]).read_text())
        raw=load_event_log(cfg)
        facts=build_incident_facts(raw)
        order=facts.sort_values("opened_at",kind="mergesort").index
        cut=facts.loc[order[int(round(.7*len(order)))],"opened_at"]
        start=facts.loc[order[int(round(.8*len(order)))],"opened_at"]
        train=purged_train_ids(facts,completion_times(raw,facts),cut)
        test=facts.index[facts.resolution_hours.gt(0)&facts.opened_at.ge(start)]
        threshold=facts.loc[train,"resolution_hours"].quantile(.75)
        y=facts.resolution_hours.gt(threshold).astype(int)
        for k in (1,5):
            status=prefix_status(raw,facts,k,cfg["analysis"]["terminal_states"])
            ids=facts.index[facts.resolution_hours.gt(0)&eligible_before_threshold(status,threshold)]
            frame=build_snapshot_features(raw,k,cfg).drop(columns=["knowledge_0","notify_0"],errors="ignore")
            if ds=="bpic2014":
                frame=frame.drop(columns=["category_0","subcategory_0","cmdb_ci_0","priority_0","impact_0","urgency_0"],errors="ignore")
            frame=frame.join(causal_arrivals(facts.opened_at))
            variants={"elapsed":frame,
                "static_plus_elapsed":frame[[c for c in frame if c.endswith("_0") or c.startswith(("open_","arrivals_")) or c=="elapsed_hours"]],
                "dynamic_without_elapsed":frame.drop(columns="elapsed_hours")}
            for policy,features in variants.items():
                study.fit(ds,"main","long",75,"prethreshold",k,policy,"gb",features,y,
                          train.intersection(ids),test.intersection(ids),cfg,status)
    pd.DataFrame(study.rows).to_csv(study.out/"metrics.csv",index=False)


if __name__=="__main__":
    cache_probe()
    baselines()
