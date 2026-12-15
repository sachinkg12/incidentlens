"""Adapter check against frozen ServiceNow scores; no training or new evidence.

Only cases with previously saved scores are passed to the portable interface.
Its coverage denominator is that scored subset, not all original arrivals.
"""
from pathlib import Path
import argparse
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import numpy as np
import pandas as pd
from incidentlens import audit
from incidentlens.data.loader import load_event_log


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base',type=Path,default=ROOT/'outputs/incidentlens_horizon_20261117')
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args(); base=args.base.resolve(); out=args.out.resolve()
    if out.exists():
        raise ValueError('Use a new adapter output directory')
    manifest=json.loads((base/'manifest.json').read_text())
    key='uci_f70_h24_horizon_witness_dynamic'
    meta=json.loads((base/'predictions'/f'{key}.meta.json').read_text())
    pred=pd.read_csv(base/'predictions'/f'{key}.csv.gz',dtype={'incident_id':str}).set_index('incident_id')
    cal=pd.read_csv(base/'predictions'/f'{key}_calibration.csv.gz',dtype={'incident_id':str})
    assert cal.groupby('incident_id').p.nunique().eq(1).all()
    cal=cal.drop_duplicates('incident_id').set_index('incident_id')
    cases=pd.read_csv(base/'uci_h24_cases.csv.gz',dtype={'incident_id':str}).set_index('incident_id')
    raw=load_event_log(manifest['configs']['uci'])
    assert raw.dataset_hash==manifest['data_hashes']['uci']
    scores=[]
    for phase,frame in [('calibration',cal),('test',pred)]:
        for case,row in frame.iterrows():
            decision=pd.Timestamp(cases.loc[case,'decision_at']).tz_localize('UTC')
            scores.append(dict(case_id=case,decision_at=decision.isoformat(),score_available_at=decision.isoformat(),
                               score=float(row.p),model_id=key))
    ev=raw.events[raw.events.incident_id.isin([r['case_id'] for r in scores])].copy()
    records=pd.DataFrame(dict(case_id=ev.incident_id,event_id=ev.event_idx.astype(str),
        event_time=pd.to_datetime(ev.sys_updated_at).dt.tz_localize('UTC').astype(str),
        available_at=pd.to_datetime(ev.sys_updated_at).dt.tz_localize('UTC').astype(str),
        is_terminal=ev.incident_state.isin(manifest['protocol']['terminal_states']['uci']).astype(int)))
    start=pd.Timestamp(meta['train_cut']).tz_localize('UTC')
    test_start=pd.Timestamp(meta['calibration_end']).tz_localize('UTC')
    test_end=pd.to_datetime(pred.decision_at,utc=True).max()+pd.Timedelta(seconds=1)
    evaluation=max(pd.to_datetime(records.available_at,utc=True).max(),
                   pd.to_datetime(pred.deadline_at,utc=True).max())+pd.Timedelta(hours=1)
    protocol=dict(schema_version=1,horizon_hours=24,calibration_start=start.isoformat(),
        test_start=test_start.isoformat(),test_end=test_end.isoformat(),evaluation_at=evaluation.isoformat(),
        availability_provenance='historical_timestamp_assumption',model_id=key,
        model_trained_until=(start-pd.Timedelta(nanoseconds=1)).isoformat(),
        training_prevalence=float(pred.prior.iloc[0]))
    out.mkdir(parents=True); inputs=out/'adapter_inputs'; inputs.mkdir()
    records.to_csv(inputs/'events.csv',index=False); pd.DataFrame(scores).to_csv(inputs/'scores.csv',index=False)
    (inputs/'protocol.json').write_text(audit.json_text(protocol))
    report=audit.write_audit(inputs/'events.csv',inputs/'scores.csv',inputs/'protocol.json',out/'audit')
    actual=pd.read_csv(out/'audit/predictions.csv',dtype={'case_id':str}).set_index('case_id')
    assert set(actual.index)==set(pred.index)
    assert np.array_equal(actual.loc[pred.index,'y'],pred.y)
    differences={}
    for rule in audit.RULES:
        assert set(report['maps'][rule]['case_ids'])==set(meta['calibration'][rule]['ids'])
        delta=float(np.max(np.abs(actual.loc[pred.index,'sigmoid_'+rule]-pred['p_cal_'+rule])))
        assert delta<1e-10,(rule,delta)
        differences[rule]=delta
    check=dict(all_checks_passed=True,known_test_cases=len(actual),saved_calibration_cases=len(cal),
        max_absolute_probability_difference=differences,
        limitations=['No new classifier fits or independent scientific replication.',
            'Input coverage is the frozen scored subset; excluded unscored arrivals are not recoverable from saved scores.',
            'UTC is an explicit formatting convention for naive historical clocks, not verified source timezone or ingestion time.',
            'Score availability and model cutoff are reconstructed attestations from the frozen protocol, not receipt telemetry.'],
        source_sha256=audit.digest(Path(__file__)),
        source_inputs_sha256={str(p):audit.digest(p) for p in [base/'manifest.json',
            base/'uci_h24_cases.csv.gz',base/'predictions'/f'{key}.meta.json',
            base/'predictions'/f'{key}.csv.gz',base/'predictions'/f'{key}_calibration.csv.gz']},
        audit_verification=audit.verify(out/'audit'))
    (out/'comparison.json').write_text(audit.json_text(check)); print(audit.json_text(check))


if __name__=='__main__':
    main()
