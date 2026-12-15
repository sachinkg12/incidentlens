"""Refit final witness-prefix classifiers and external metadata controls exactly."""
import argparse,json,sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import incidentlens_horizon as h
from incidentlens.data.loader import load_event_log
from incidentlens.features.builder import make_encoder
from incidentlens.evaluation.provenance import digest_file,write_json_atomic
p=argparse.ArgumentParser();p.add_argument('--run',default='outputs/incidentlens_horizon_20261117');r=Path(p.parse_args().run).resolve()
manifest=json.loads((r/'manifest.json').read_text());checked=[]
for ds,cfg in manifest['configs'].items():
 raw=load_event_log(cfg)
 for horizon in [4,24]:
  cases=h.observed_cases(raw,manifest['protocol']['terminal_states'][ds],horizon);frame=h.snapshot(raw,cases,cfg,ds)
  for policy in (['dynamic','static_plus_elapsed'] if ds=='bpic2012' else ['dynamic']):
   key=f'{ds}_f70_h{horizon}_horizon_witness_{policy}';meta=json.loads((r/'predictions'/f'{key}.meta.json').read_text())
   pred=pd.read_csv(r/'predictions'/f'{key}.csv.gz',dtype={'incident_id':str}).set_index('incident_id')
   features=h.selected_frame(frame,policy);tr=meta['train_ids'];enc=make_encoder(cfg).fit(features.loc[tr]);x,names=enc.transform(features.loc[tr]);xt,_=enc.transform(features.loc[pred.index])
   assert names==meta['encoded_names']
   with threadpool_limits(limits=1):
    model=HistGradientBoostingClassifier(**meta['model_params']).fit(np.nan_to_num(x),cases.loc[tr,'y'].to_numpy(int));pnew=model.predict_proba(np.nan_to_num(xt))[:,1]
   assert np.allclose(pnew,pred.p,rtol=0,atol=1e-12),key
   checked.append({'key':key,'n':len(pred),'max_absolute_difference':float(np.max(abs(pnew-pred.p)))})
   print(key,'PASS',flush=True)
write_json_atomic(r/'refit_verification.json',{'all_checks_passed':True,'classifiers':len(checked),'checks':checked,'verifier_sha256':digest_file(__file__)})
