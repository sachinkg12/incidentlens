"""Adapt BPI Challenge 2013 (Volvo IT incidents) into the canonical UCI-498 event schema.

Emits one CSV with the columns the IncidentLens pipeline expects, computing the difficulty
signals from BPIC-2013's native fields:
  - reassignment_count : running count of org:group (support-team) changes within a case
  - reopen_count       : running count of returns to an active state after Resolved/Closed
  - incident_state     : lifecycle:transition (Resolved/Closed are terminal)
  - priority/impact     : mapped from BPIC impact (Major/High/Medium/Low)
  - opened_at/resolved_at/closed_at : from the event timestamps
"""
from __future__ import annotations

import warnings; warnings.filterwarnings("ignore")
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pm4py

RAW = "data/multi/bpic2013_incidents.xes.gz"
OUT = "data/multi/bpic2013_canonical.csv"
TERMINAL = {"Resolved", "Closed"}
ACTIVE_AFTER_TERMINAL = {"In Progress", "Assigned", "Awaiting Assignment", "In Call",
                         "Wait", "Wait - User", "Wait - Implementation", "Wait - Vendor",
                         "Wait - Customer", "Queued"}
IMPACT_MAP = {"Major": "1 - Major", "High": "2 - High", "Medium": "3 - Medium", "Low": "4 - Low"}


def _running_changes(values: list) -> list:
    out, prev, n = [], None, 0
    for v in values:
        if pd.notna(prev) and pd.notna(v) and v != prev:
            n += 1
        out.append(n); prev = v
    return out


def _running_reopens(states: list) -> list:
    out, seen_terminal, n = [], False, 0
    for s in states:
        if seen_terminal and s in ACTIVE_AFTER_TERMINAL:
            n += 1; seen_terminal = False
        if s in TERMINAL:
            seen_terminal = True
        out.append(n)
    return out


def main() -> None:
    log = pm4py.read_xes(RAW)
    df = pm4py.convert_to_dataframe(log) if not isinstance(log, pd.DataFrame) else log
    df = df.rename(columns={
        "case:concept:name": "number", "time:timestamp": "ts",
        "lifecycle:transition": "state", "org:group": "assignment_group",
        "org:resource": "resource", "impact": "impact_raw", "product": "product",
        "organization country": "org_country",
    })
    df["ts"] = pd.to_datetime(df["ts"], utc=True).dt.tz_localize(None)
    df = df.sort_values(["number", "ts"], kind="mergesort").reset_index(drop=True)

    rows = []
    for num, g in df.groupby("number", sort=False):
        g = g.reset_index(drop=True)
        states = g["state"].tolist()
        reassign = _running_changes(g["assignment_group"].tolist())
        reopen = _running_reopens(states)
        opened = g["ts"].iloc[0]
        term = g["ts"][g["state"].isin(TERMINAL)]
        resolved = term.iloc[0] if len(term) else pd.NaT
        closed = g["ts"][g["state"] == "Closed"]
        closed_at = closed.iloc[0] if len(closed) else pd.NaT
        for i in range(len(g)):
            prio = IMPACT_MAP.get(g["impact_raw"].iloc[i], np.nan)
            rows.append({
                "number": num, "incident_state": states[i],
                "reassignment_count": reassign[i], "reopen_count": reopen[i],
                "sys_mod_count": i, "opened_at": opened, "sys_updated_at": g["ts"].iloc[i],
                "resolved_at": resolved, "closed_at": closed_at,
                "priority": prio, "impact": prio,
                "assignment_group": g["assignment_group"].iloc[i],
                "caller_id": g["resource"].iloc[i], "opened_by": g["resource"].iloc[0],
                "sys_updated_by": g["resource"].iloc[i],
                "category": g["product"].iloc[i], "location": g["org_country"].iloc[i],
            })
    out = pd.DataFrame(rows)
    Path(OUT).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    print(f"wrote {OUT}: {out['number'].nunique()} incidents, {len(out)} events")
    print("difficulty signals present:",
          {c: int(out[c].notna().any()) for c in ["reassignment_count", "reopen_count",
                                                  "priority", "resolved_at"]})


if __name__ == "__main__":
    main()
