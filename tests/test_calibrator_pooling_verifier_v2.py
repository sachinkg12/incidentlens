"""Regression for empty historical calibration CSVs in external auditor v2."""
import importlib.util
from pathlib import Path
import pandas as pd

spec=importlib.util.spec_from_file_location('independent_calibrator_verifier_v2',Path(__file__).resolve().parents[1]/'scripts/verify_incidentlens_calibrator_pooling_v2.py')
v=importlib.util.module_from_spec(spec)
spec.loader.exec_module(v)


def test_empty_object_calibration_scores_validate_as_numeric(tmp_path,monkeypatch):
    # Real BPIC contexts can have no calibration rows. Their empty CSV score
    # column is inferred as object by pandas and must be converted explicitly.
    dataset='example';horizon=4;fold='f50';base=tmp_path/'outputs/incidentlens_horizon_20261117'
    directory=base/'predictions';directory.mkdir(parents=True)
    stem=f'{dataset}_{fold}_h{horizon}_horizon_witness_dynamic'
    pred=pd.DataFrame(dict(incident_id=['t1'],y=[1],p=[.6]))
    cal=pd.DataFrame(columns=['incident_id','rule','y','p'])
    pp=directory/(stem+'.csv.gz');cp=directory/(stem+'_calibration.csv.gz')
    pred.to_csv(pp,index=False);cal.to_csv(cp,index=False)
    cases=pd.DataFrame(dict(incident_id=['t1'],eligible=[True],y=[1],first_observed_at=['2026-03-01'],
        decision_at=['2026-03-01'],deadline_at=['2026-03-02'],first_terminal_at=[None],
        last_record_at=['2026-03-03'],label_available_at=['2026-03-02']))
    cases.to_csv(base/f'{dataset}_h{horizon}_cases.csv.gz',index=False)
    meta=dict(prediction_sha256=v.digest(pp),calibration_sha256=v.digest(cp),train_cut='2026-01-01',
        calibration_end='2026-02-01',test_stop='2026-04-01',calibration={r:dict(ids=[]) for r in v.RULES})
    meta['fingerprint']=v.json_digest(meta)
    import json
    (directory/(stem+'.meta.json')).write_text(json.dumps(meta))
    monkeypatch.setattr(v,'ROOT',tmp_path)
    _,_,_,pools,_,_,_=v.original_context(dataset,horizon,fold,'original',0)
    assert all(pool.empty for pool in pools.values())
