"""Real-data future/outcome perturbations, separate from model fitting."""
from __future__ import annotations

from dataclasses import replace
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import incidentlens_extension as ext

import numpy as np
import pandas as pd
import yaml


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',default='outputs/incidentlens_extension_20261116')
    args=parser.parse_args()
    results={}
    for ds in ['uci','bpic2014']:
        cfg=yaml.safe_load((ext.ROOT/ext.CONFIGS[ds]).read_text())
        raw=ext.load_event_log(cfg)
        # Deterministic source sample, not selected for favorable model scores.
        ids=raw.events.incident_id.drop_duplicates().iloc[:200]
        raw=replace(raw,events=raw.events[raw.events.incident_id.isin(ids)].copy())
        facts=ext.build_incident_facts(raw)
        checked=0
        for task in ['event5','clock1','clock4','clock8']:
            getter=(lambda r:ext.event_five(r,facts,cfg,ds)) if task=='event5' else (lambda r:ext.scheduled_snapshot(r,facts,cfg,ds,int(task.removeprefix('clock'))))
            _,before,status=getter(raw)
            mutated=raw.events.copy()
            future=(mutated.event_idx.ge(5) if task=='event5' else mutated.sys_updated_at.gt(mutated.incident_id.map(status.decision_at)))
            for col in ['assignment_group','incident_state','priority','category','location','sys_updated_by']:
                if col in mutated:mutated.loc[future,col]='FUTURE_SECRET'
            for col in ['reassignment_count','reopen_count','sys_mod_count']:
                if col in mutated:mutated.loc[future,col]=999999
            # Outcomes can alter retrospective eligibility, never features.
            for col in ['resolved_at','closed_at']:
                if col in mutated:mutated[col]=pd.Timestamp('2099-01-01')
            for col in ['made_sla','closed_code','resolved_by']:
                if col in mutated:mutated[col]='OUTCOME_SECRET'
            _,after,_=getter(replace(raw,events=mutated))
            pd.testing.assert_frame_equal(before,after)
            assert not any(before.astype(str).apply(lambda col:col.str.contains('SECRET')).any())
            timing=[c for c in before if c.endswith('_hours')]
            assert (before[timing].drop(columns=['elapsed_hours'],errors='ignore').fillna(0)>=0).all().all()
            checked+=1
        results[ds]=dict(source_incidents=len(ids),future_and_outcome_perturbations=checked,all_checks_passed=True)
    destination=Path(args.run)/'adversarial_feature_checks.json'
    destination.write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps(results,indent=2))


if __name__=='__main__':main()
