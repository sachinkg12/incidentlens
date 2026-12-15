"""Isolated sensitivity to first-record arrival availability and resolution status."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"src"),str(ROOT/"scripts")]
from run_incidentlens_audit import Study, CONFIGS
from incidentlens.data.loader import load_event_log
from incidentlens.labels.difficulty import build_incident_facts
from incidentlens.evaluation.forecast_audit import *
from incidentlens.features.builder import build_snapshot_features

OUT=ROOT/"outputs/adversarial_20261116"
study=Study(OUT/"eligibility_sensitivity",100)
restricted=[]
for ds in ("uci","bpic2014"):
    cfg=yaml.safe_load((ROOT/CONFIGS[ds]).read_text())
    raw=load_event_log(cfg);facts=build_incident_facts(raw)
    order=facts.sort_values("opened_at",kind="mergesort").index
    cut=facts.loc[order[round(.7*len(order))],"opened_at"]
    start=facts.loc[order[round(.8*len(order))],"opened_at"]
    train=purged_train_ids(facts,completion_times(raw,facts),cut)
    test=facts.index[facts.resolution_hours.gt(0)&facts.opened_at.ge(start)]
    h=facts.loc[train,"resolution_hours"].quantile(.75)
    y=facts.resolution_hours.gt(h).astype(int)
    status=prefix_status(raw,facts,5,cfg["analysis"]["terminal_states"])
    original=facts.index[facts.resolution_hours.gt(0)&eligible_before_threshold(status,h)]
    strict=original[facts.resolved_at.loc[original].gt(status.decision_at.loc[original])]
    frame=build_snapshot_features(raw,5,cfg).drop(columns=["knowledge_0","notify_0"],errors="ignore")
    if ds=="bpic2014":
        frame=frame.drop(columns=["category_0","subcategory_0","cmdb_ci_0","priority_0","impact_0","urgency_0"],errors="ignore")
    frame=frame.join(causal_arrivals(facts.opened_at))
    for mode in ("drop_arrivals","strict_unresolved","both"):
        eligible=original if mode=="drop_arrivals" else strict
        features=frame.drop(columns="arrivals_observed_at_open") if mode in ("drop_arrivals","both") else frame
        policies=[("dynamic","gb")]
        if mode=="both":policies += [("static","gb"),("static_plus_elapsed","gb"),("elapsed","lr")]
        for policy,model in policies:
            selected=features
            if policy=="static_plus_elapsed":
                selected=features[[c for c in features if c.endswith("_0") or c.startswith(("open_","arrivals_")) or c=="elapsed_hours"]]
            study.fit(ds,"main","long",75,mode,5,policy,model,selected,y,
                train.intersection(eligible),test.intersection(eligible),cfg,status)
    for policy,model in [("dynamic","gb"),("static","gb"),("elapsed","lr")]:
        path=ROOT/f"outputs/incidentlens_20261116/predictions/{ds}_main_long_q75_prethreshold_k5_{policy}_{model}_s42.csv.gz"
        saved=pd.read_csv(path,dtype={"incident_id":str}).set_index("incident_id")
        saved=saved.loc[saved.index.intersection(strict.astype(str))]
        restricted.append(dict(dataset=ds,policy=policy,n=len(saved),auroc=roc_auc_score(saved.y,saved.p),auprc=average_precision_score(saved.y,saved.p)))
    if ds=="uci":
        first=raw.events[raw.events.event_idx.eq(0)].set_index("incident_id")
        lookup=pd.DataFrame({"opened":facts.opened_at,"created":first.sys_created_at})
        hours={hour:g for hour,g in lookup.groupby(lookup.opened.dt.floor("h"))}
        availability=[]
        for k in (1,5):
            st=prefix_status(raw,facts,k,cfg["analysis"]["terminal_states"])
            ii=test.intersection(facts.index[eligible_before_threshold(st,h)])
            counts=[]
            for i in ii:
                o=facts.loc[i,"opened_at"];candidates=hours[o.floor("h")]
                counts.append(int((candidates.opened.le(o)&candidates.created.gt(st.loc[i,"decision_at"])).sum()))
            availability.append(dict(k=k,n_test=len(ii),unknown_arrivals_at_prediction=int((np.array(counts)>0).sum()),max_unknown=int(max(counts))))
        (OUT/"arrival_prediction_availability.json").write_text(json.dumps(availability,indent=2))
pd.DataFrame(study.rows).to_csv(study.out/"metrics.csv",index=False)
pd.DataFrame(restricted).to_csv(OUT/"original_models_strict_test_subset.csv",index=False)
print(pd.DataFrame(restricted).to_string(index=False))
