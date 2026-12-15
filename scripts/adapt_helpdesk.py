"""Adapt the Italian-company Help Desk ticketing log to the canonical schema.

Difficulty from resolution time, workgroup reassignments, and reopens. Priority is dropped:
the `seriousness` field is degenerate and `seriousness_2` is anonymized with unknown severity
direction, so a high_priority component would be meaningless here (the pipeline simply omits it).
"""
from __future__ import annotations

from pathlib import Path
import pandas as pd

RAW = "data/multi/helpdesk.csv"
OUT = "data/multi/helpdesk_canonical.csv"
TERMINAL = {"Closed", "Resolve ticket"}


def _running_changes(vals):
    out, prev, n = [], None, 0
    for v in vals:
        if pd.notna(prev) and pd.notna(v) and v != prev:
            n += 1
        out.append(n); prev = v
    return out


def _running_reopens(states):
    out, seen, n = [], False, 0
    for s in states:
        if seen and s not in TERMINAL:
            n += 1; seen = False
        if s in TERMINAL:
            seen = True
        out.append(n)
    return out


def main() -> None:
    df = pd.read_csv(RAW, dtype=str).rename(columns={
        "Case ID": "number", "Activity": "incident_state", "Resource": "sys_updated_by",
        "Complete Timestamp": "ts", "workgroup": "assignment_group", "product": "category",
        "customer": "caller_id", "responsible_section": "location",
        "service_level": "subcategory", "seriousness_2": "u_symptom"})
    df["ts"] = pd.to_datetime(df["ts"], errors="coerce")
    df = df.dropna(subset=["ts"]).sort_values(["number", "ts"], kind="mergesort").reset_index(drop=True)

    rows = []
    for num, g in df.groupby("number", sort=False):
        g = g.reset_index(drop=True)
        states = g["incident_state"].tolist()
        reassign = _running_changes(g["assignment_group"].tolist())
        reopen = _running_reopens(states)
        opened = g["ts"].iloc[0]
        term = g["ts"][g["incident_state"].isin(TERMINAL)]
        resolved = term.iloc[0] if len(term) else pd.NaT
        for i in range(len(g)):
            rows.append({
                "number": num, "incident_state": states[i],
                "reassignment_count": reassign[i], "reopen_count": reopen[i], "sys_mod_count": i,
                "opened_at": opened, "sys_updated_at": g["ts"].iloc[i],
                "resolved_at": resolved, "closed_at": resolved,
                "assignment_group": g["assignment_group"].iloc[i],
                "caller_id": g["caller_id"].iloc[i], "category": g["category"].iloc[i],
                "subcategory": g["subcategory"].iloc[i], "location": g["location"].iloc[i],
                "u_symptom": g["u_symptom"].iloc[i], "sys_updated_by": g["sys_updated_by"].iloc[i],
            })
    out = pd.DataFrame(rows)
    Path(OUT).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    g = out.groupby("number")
    res = (pd.to_datetime(g.resolved_at.first()) - pd.to_datetime(g.opened_at.first())).dt.total_seconds() / 3600
    print(f"wrote {OUT}: {out['number'].nunique()} incidents, {len(out)} events")
    print("events/incident median=%.0f; resolution hrs median=%.1f p75=%.1f unresolved=%d" % (
        g.size().median(), res.median(), res.quantile(.75), res.isna().sum()))
    print("reassignment p75=%.0f max=%.0f; reopened share=%.3f" % (
        g.reassignment_count.max().quantile(.75), g.reassignment_count.max().max(),
        (g.reopen_count.max() > 0).mean()))


if __name__ == "__main__":
    main()
