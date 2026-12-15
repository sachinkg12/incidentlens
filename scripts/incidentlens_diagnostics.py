"""Save diagnostic counts supporting the INCIDENTLENS claims audit (no paper prose)."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from incidentlens.data.loader import load_event_log
from incidentlens.evaluation.forecast_audit import completion_times, prefix_status, purged_train_ids, causal_arrivals
from incidentlens.labels.difficulty import build_incident_facts, derive_labels, _priority_severity

parser = argparse.ArgumentParser()
parser.add_argument("--run", default="outputs/incidentlens_20261116_v2")
OUT = Path(parser.parse_args().run)
configs = {"uci": "experiment_default", "bpic2013": "dataset_bpic2013",
           "bpic2014": "dataset_bpic2014", "helpdesk": "dataset_helpdesk"}
rows, temporal = [], []
for ds, stem in configs.items():
    cfg = yaml.safe_load(Path(f"configs/{stem}.yaml").read_text())
    raw = load_event_log(cfg)
    facts = build_incident_facts(raw)
    ordered = facts.sort_values("opened_at", kind="mergesort").index
    cutoff = facts.loc[ordered[int(round(.7 * len(ordered)))], "opened_at"]
    teststart = facts.loc[ordered[int(round(.8 * len(ordered)))], "opened_at"]
    valid = facts.resolution_hours.gt(0) & np.isfinite(facts.resolution_hours)
    train = purged_train_ids(facts, completion_times(raw, facts), cutoff)
    test = facts.index[valid & facts.opened_at.ge(teststart)]
    horizon = facts.loc[train, "resolution_hours"].quantile(.75)
    labels = derive_labels(facts, train, cfg)
    first = raw.events[raw.events.event_idx.eq(0)].set_index("incident_id")
    old = facts.opened_at.dt.floor("h").map(facts.opened_at.dt.floor("h").value_counts())
    # Historical comparator only. User opening times are NOT model arrivals.
    opening_clock_count = causal_arrivals(facts.opened_at, facts.opened_at)
    temporal.append(dict(dataset=ds, n_before_cutoff=int(facts.opened_at.lt(cutoff).sum()),
        valid_before_cutoff=int((valid & facts.opened_at.lt(cutoff)).sum()), matured_train=len(train),
        label_unavailable_among_valid_early=int((valid & facts.opened_at.lt(cutoff)).sum()) - len(train),
        n_test=len(test), first_terminal_test=int(first.loc[test, "incident_state"].isin(cfg["analysis"]["terminal_states"]).sum()),
        first_delay_median_minutes=float((first.loc[test, "sys_updated_at"]-facts.loc[test,"opened_at"]).dt.total_seconds().median()/60),
        first_delay_gt_1h_test=int((first.loc[test, "sys_updated_at"]-facts.loc[test,"opened_at"]).gt(pd.Timedelta(hours=1)).sum()),
        future_arrival_contaminated=int(old.gt(opening_clock_count).sum()),
        future_arrival_contaminated_test=int(old.loc[test].gt(opening_clock_count.loc[test]).sum()),
        max_future_arrivals=int((old-opening_clock_count).max()), long_hours=float(horizon),
        primary_uses_arrivals=False))
    for k in (1, 2, 3, 5):
        status = prefix_status(raw, facts, k, cfg["analysis"]["terminal_states"])
        ids = test.intersection(status.index[status.open_supported])
        state_only = test.intersection(status.index[
            status.record_nonterminal_supported & status.elapsed_hours.le(horizon)])
        known_long = status.elapsed_hours.gt(horizon)
        win = raw.events[raw.events.event_idx.lt(k)]
        known = pd.Series(False, index=facts.index)
        if "reassignment_count" in win and "high_reassignment" in labels.thresholds:
            known |= win.groupby("incident_id").reassignment_count.max().reindex(facts.index).gt(labels.thresholds["high_reassignment"]["value"])
        if "reopen_count" in win:
            known |= win.groupby("incident_id").reopen_count.max().reindex(facts.index).gt(0)
        if "priority" in win:
            severe = _priority_severity(win.priority).groupby(win.incident_id).min()
            known |= severe.reindex(facts.index).isin([1, 2])
        known |= known_long & status.open_supported
        rows.append(dict(dataset=ds, window_k=k, n_test=len(test),
            actual_kth_test=int(status.loc[test,"supported"].sum()), open_test=len(ids),
            already_long_open=int(known_long.loc[ids].sum()),
            already_long_fraction_open=float(known_long.loc[ids].mean()),
            known_composite_positive_open=int(known.loc[ids].sum()),
            composite_positive_open=int(labels.labels.loc[ids,"difficult_incident"].sum()),
            unresolved_nonpositive_consistency=int((known_long.loc[ids] & facts.loc[ids,"resolution_hours"].le(horizon)).sum()),
            state_only_prethreshold_test=len(state_only),
            post_resolution_state_only_test=int(status.loc[state_only,"resolved_before_decision"].sum()),
            resolution_tied_state_only_test=int(status.loc[state_only,"resolution_tied"].sum()),
            post_resolution_primary_test=int(facts.resolved_at.loc[ids].le(status.decision_at.loc[ids]).sum())))
pd.DataFrame(rows).to_csv(OUT / "observation_diagnostics.csv", index=False)
pd.DataFrame(temporal).to_csv(OUT / "availability_diagnostics.csv", index=False)
(OUT / "diagnostic_source.json").write_text(json.dumps({"script": "scripts/incidentlens_diagnostics.py"}, indent=2))
print(pd.DataFrame(temporal).to_string(index=False))
