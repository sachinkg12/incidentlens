"""Reconstruct every deterministic matched sample; verify post-hoc reports."""
from pathlib import Path
import argparse,json,sys
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'src')]
from incidentlens_horizon import sigmoid
from incidentlens.evaluation.provenance import digest_file,write_json_atomic
parser=argparse.ArgumentParser();parser.add_argument('--run',default='outputs/incidentlens_horizon_20261117')
r=Path(parser.parse_args().run).resolve();a=r/'analysis';manifest=json.loads((a/'manifest.json').read_text())
assert digest_file(ROOT/'scripts/analyze_incidentlens_horizon.py')==manifest['source_sha256']
assert digest_file(r/'manifest.json')==manifest['core_manifest_sha256']
saved=pd.read_csv(a/'matched_controls.csv');checked=0
for (ds,h),rows in saved.groupby(['dataset','horizon'],sort=True):
 key=f'{ds}_f70_h{h}_horizon_witness_dynamic'
 pred=pd.read_csv(r/'predictions'/f'{key}.csv.gz');cal=pd.read_csv(r/'predictions'/f'{key}_calibration.csv.gz',dtype={'incident_id':str})
 w=cal[cal.rule.eq('horizon_witness')].set_index('incident_id');rng=np.random.default_rng(71233)
 for ref in ['trace_complete','terminal_observed']:
  c=cal[cal.rule.eq(ref)];n=len(c);pos=int(c.y.sum());neg=n-pos
  if n<30 or min(pos,neg)==0:continue
  wp=w.index[w.y.eq(1)].to_numpy();wn=w.index[w.y.eq(0)].to_numpy()
  for repeat in range(100):
   samples={'size_only':rng.choice(w.index.to_numpy(),n,replace=False),'size_and_class':np.r_[rng.choice(wp,pos,replace=False),rng.choice(wn,neg,replace=False)]}
   for name,ids in samples.items():
    assert len(set(ids))==n and set(ids).issubset(set(w.index))
    sub=w.loc[ids]
    if name=='size_and_class':assert int(sub.y.sum())==pos
    p,meta=sigmoid(sub.y.to_numpy(int),sub.p.to_numpy(float),pred.p.to_numpy(float))
    row=rows[rows.reference.eq(ref)&rows.control.eq(name)&rows.repeat.eq(repeat)].iloc[0]
    assert row.n==n and row.positives==int(sub.y.sum()) and row.status==meta['status']
    if p is not None:assert abs(row.brier-brier_score_loss(pred.y,p))<1e-12
    checked+=1
assert checked==len(saved)==3200
pm=pd.read_csv(a/'probability_metrics.csv');nb=0
for (ds,h,f),rows in pm.groupby(['dataset','horizon','fold']):
 p=pd.read_csv(r/'predictions'/f'{ds}_{f}_h{h}_horizon_witness_dynamic.csv.gz')
 for row in rows.itertuples():
  score=p.p if row.variant=='raw' else p['p_'+row.variant]
  assert abs(row.brier-((score-p.y)**2).mean())<1e-12
  assert abs(row.mean_probability-score.mean())<1e-12
  assert abs(row.prevalence-p.y.mean())<1e-12;nb+=1
pairs=pd.read_csv(a/'paired_brier.csv');npairs=0
for (ds,h,f),rows in pairs.groupby(['dataset','horizon','fold']):
 pred=pd.read_csv(r/'predictions'/f'{ds}_{f}_h{h}_horizon_witness_dynamic.csv.gz',dtype={'incident_id':str}).set_index('incident_id')
 cases=pd.read_csv(r/f'{ds}_h{h}_cases.csv.gz',dtype={'incident_id':str}).set_index('incident_id')
 weeks=pd.to_datetime(cases.loc[pred.index,'first_observed_at']).dt.to_period('W').astype(str)
 for row in rows.itertuples():
  def score(v):return pred.p if v=='raw' else pred['p_'+v]
  differences=(score(row.variant1)-pred.y)**2-(score(row.variant0)-pred.y)**2
  assert abs(row.delta_brier-differences.mean())<1e-12
  totals=pd.DataFrame({'week':weeks,'delta':differences,'n':1}).groupby('week')[['delta','n']].sum().to_numpy()
  assert row.groups==len(totals)
  rng=np.random.default_rng(8401);values=[]
  for _ in range(1000):
   ix=rng.integers(0,len(totals),len(totals));values.append(float(totals[ix,0].sum()/totals[ix,1].sum()))
  low,high=np.quantile(values,[.025,.975]);assert abs(row.low-low)<1e-12 and abs(row.high-high)<1e-12;npairs+=1
summary=saved[saved.status.eq('ok')].groupby(['dataset','horizon','reference','control']).brier.agg(['count','median','min','max']).reset_index()
pd.testing.assert_frame_equal(summary,pd.read_csv(a/'matched_control_summary.csv'),check_exact=False,rtol=1e-12,atol=1e-12)
out={'all_checks_passed':True,'matched_resamples':checked,'probability_rows':nb,'paired_contrasts_and_intervals':npairs,'verifier_sha256':digest_file(__file__)}
write_json_atomic(a/'verification.json',out);print(json.dumps(out,indent=2))
