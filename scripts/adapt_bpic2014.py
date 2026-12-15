"""Adapt BPI Challenge 2014 (Rabobank ICT incidents, HP Service Manager) to the canonical schema.

Joins the activity log (event sequence) with incident details (case-level Priority/Impact/times).
Difficulty signals: running Reassignment/Reopen activity counts; terminal Closed/Resolved activities
for the at-risk logic; Priority (1=highest) for high_priority; Open/Resolved times for resolution.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

ACT = "data/multi/bpic2014_activity.csv"
DET = "data/multi/bpic2014_detail.csv"
OUT = "data/multi/bpic2014_canonical.csv"
REASSIGN = {"Reassignment", "External Vendor Reassignment"}
REOPEN = {"Reopen"}


def main() -> None:
    act = pd.read_csv(ACT, sep=";", dtype=str).rename(columns={
        "Incident ID": "number", "DateStamp": "ts",
        "IncidentActivity_Type": "incident_state", "Assignment Group": "assignment_group"})
    act["ts"] = pd.to_datetime(act["ts"], dayfirst=True, errors="coerce")
    act = act.dropna(subset=["ts"]).sort_values(["number", "ts"], kind="mergesort").reset_index(drop=True)
    act["sys_mod_count"] = act.groupby("number").cumcount()
    act["reassignment_count"] = act.groupby("number")["incident_state"].transform(
        lambda s: s.isin(REASSIGN).cumsum())
    act["reopen_count"] = act.groupby("number")["incident_state"].transform(
        lambda s: s.isin(REOPEN).cumsum())

    det = pd.read_csv(DET, sep=";", dtype=str)
    det = det.loc[:, ~det.columns.str.startswith("Unnamed")].rename(columns={
        "Incident ID": "number", "Priority": "priority", "Impact": "impact", "Urgency": "urgency",
        "Category": "category", "CI Name (aff)": "cmdb_ci", "CI Subtype (aff)": "subcategory",
        "Open Time": "opened_at", "Resolved Time": "resolved_at", "Close Time": "closed_at",
        "Closure Code": "closed_code"})
    for c in ["opened_at", "resolved_at", "closed_at"]:
        det[c] = pd.to_datetime(det[c], dayfirst=True, errors="coerce")
    keep = ["number", "priority", "impact", "urgency", "category", "cmdb_ci", "subcategory",
            "opened_at", "resolved_at", "closed_at", "closed_code"]
    det = det[keep].drop_duplicates("number")

    df = act.merge(det, on="number", how="inner")
    df["sys_updated_at"] = df["ts"]
    # opened_at from detail is authoritative; fall back to first event if missing
    first_ev = df.groupby("number")["ts"].transform("min")
    df["opened_at"] = df["opened_at"].fillna(first_ev)

    cols = ["number", "incident_state", "reassignment_count", "reopen_count", "sys_mod_count",
            "opened_at", "sys_updated_at", "resolved_at", "closed_at", "priority", "impact",
            "urgency", "category", "subcategory", "cmdb_ci", "assignment_group", "closed_code"]
    out = df[cols]
    Path(OUT).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    print(f"wrote {OUT}: {out['number'].nunique()} incidents, {len(out)} events")
    g = out.groupby("number")
    res = (pd.to_datetime(g.resolved_at.first()) - pd.to_datetime(g.opened_at.first())).dt.total_seconds() / 3600
    print("resolution hrs median=%.1f p75=%.1f; unresolved=%d" % (res.median(), res.quantile(.75), res.isna().sum()))
    print("terminal reassignment p75=%.0f max=%.0f" % (g.reassignment_count.max().quantile(.75), g.reassignment_count.max().max()))
    print("high_priority(1,2) share=%.3f  reopened share=%.3f" % (
        g.priority.apply(lambda s: s.astype(str).str.startswith(("1", "2")).any()).mean(),
        (g.reopen_count.max() > 0).mean()))


if __name__ == "__main__":
    main()
