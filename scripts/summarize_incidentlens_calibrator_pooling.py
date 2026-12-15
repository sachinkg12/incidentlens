"""Summarize verified calibrator/pooling evidence; never writes manuscript files."""
from pathlib import Path
import argparse,json,sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from incidentlens.evaluation.provenance import digest_file,write_json_atomic
LABELS={'sigmoid_c1_saved':'Saved sigmoid C1','sigmoid_mle_monotone':'Monotone sigmoid MLE','beta_mle_monotone':'Full monotone beta','isotonic':'Isotonic'}


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();run=a.run.resolve();out=a.out.resolve();assert not out.exists() and out.is_relative_to(ROOT/'outputs')
 v=json.loads((run/'verification.json').read_text());assert v['all_checks_passed'] and v['current_sources_checked'] and v['current_protocol_checked']
 assert v['contexts']==144 and not json.loads((run/'manifest.json').read_text())['pilot']
 assert v.get('auditor_version',0)>=3 and v.get('every_saved_isotonic_knot_checked') is True
 assert digest_file(run/'manifest.json')==v['manifest_sha256'] and digest_file(run/'result_hashes.json')==v['result_hashes_sha256']
 for n,h in json.loads((run/'result_hashes.json').read_text()).items():assert digest_file(run/n)==h
 config=json.loads((run/'manifest.json').read_text())['protocol'];tol=config['comparison_tie_tolerance'];m=pd.read_csv(run/'metrics.csv',float_precision='round_trip');pool=pd.read_csv(run/'pooled.csv',float_precision='round_trip');loo=pd.read_csv(run/'leave_one_dataset_out.csv',float_precision='round_trip')
 out.mkdir();rows=[];directions=[]
 keys=['context','dataset','horizon','fold','cohort','window_days']
 for values,g in m.groupby(keys,sort=False):
  info=dict(zip(keys,values));raw=float(g[g.calibrator.eq('raw')].iloc[0].brier)
  for method in LABELS:
   h=g[g.calibrator.eq(method)].set_index('rule');t=h.loc['terminal_observed'];f=h.loc['horizon_witness']
   rows.append(dict(**info,calibrator=method,terminal_status=t.status,followup_status=f.status,terminal_brier=t.brier,followup_brier=f.brier,raw_brier=raw,delta_brier=f.brier-t.brier if t.status==f.status=='ok' else np.nan,terminal_n=int(t.n_cal),followup_n=int(f.n_cal)))
 contrasts=pd.DataFrame(rows);contrasts.to_csv(out/'context_contrasts.csv',index=False)
 for values,g in contrasts.groupby(['cohort','window_days','calibrator','horizon'],sort=False):
  info=dict(zip(['cohort','window_days','calibrator','horizon'],values));paired=g[g.terminal_status.eq('ok')&g.followup_status.eq('ok')];f=g[g.followup_status.eq('ok')];t=g[g.terminal_status.eq('ok')]
  def counts(delta):return dict(better=int((delta<-tol).sum()),worse=int((delta>tol).sum()),tied=int((delta.abs()<=tol).sum()),paired=len(delta))
  directions.append(dict(**info,comparison='followup_vs_terminal',**counts(paired.delta_brier)))
  directions.append(dict(**info,comparison='followup_vs_raw',**counts(f.followup_brier-f.raw_brier)))
  directions.append(dict(**info,comparison='terminal_vs_raw',**counts(t.terminal_brier-t.raw_brier)))
 pd.DataFrame(directions).to_csv(out/'directions.csv',index=False)
 status=m[m.calibrator.ne('raw')].groupby(['cohort','calibrator','status']).size().rename('attempts').reset_index();status.to_csv(out/'fit_status_counts.csv',index=False)
 final=contrasts[contrasts.cohort.eq('original')&contrasts.fold.eq('f70')];final.to_csv(out/'final_original_scores.csv',index=False)
 headline=contrasts[contrasts.cohort.eq('calendar')&contrasts.dataset.eq('uci')&contrasts.fold.eq('f70')];headline.to_csv(out/'servicenow_calendar.csv',index=False)
 primary=pool[pool.cohort.eq('original')&pool.weighting.eq('equal_dataset')&pool.clustering.eq('dataset')];primary.to_csv(out/'primary_pooled.csv',index=False)
 source=pd.read_csv(run/'pooled_source_effects.csv',float_precision='round_trip');source[source.cohort.eq('original')].to_csv(out/'original_source_effects.csv',index=False)
 mainloo=loo[loo.cohort.eq('original')&loo.weighting.eq('equal_dataset')&loo.clustering.eq('dataset')];mainloo.to_csv(out/'original_leave_one_source_out.csv',index=False)
 # Direct independent summary of original source-cluster means/variance.
 for r in primary.itertuples():
  s=source[source.cohort.eq('original')&source.calibrator.eq(r.calibrator)&source.horizon.eq(r.horizon)&source.support_panel.eq(r.support_panel)]
  np.testing.assert_allclose(s.delta_brier.mean(),r.estimate,rtol=0,atol=2e-14)
  if len(s)>1:np.testing.assert_allclose(s.delta_brier.var(ddof=1)/len(s),r.variance,rtol=0,atol=2e-14)
 summary=dict(all_checks_passed=True,contexts=144,new_calibration_attempts=1296,classifier_fits=0,comparison_tie_tolerance=tol,verification=v,fit_status_counts=status.to_dict('records'),paper_edits=False,summarizer_sha256=digest_file(Path(__file__)),inputs={str(f.relative_to(ROOT)):digest_file(f) for f in [run/'manifest.json',run/'result_hashes.json',run/'verification.json',run/'metrics.csv',run/'pooled.csv',run/'pooled_source_effects.csv',run/'leave_one_dataset_out.csv']})
 write_json_atomic(out/'summary.json',summary)
 print('VERIFIED summary',out)
 print(primary[['calibrator','support_panel','horizon','n_datasets','n_cases','estimate','low','high']].to_string(index=False))
 print('FINAL24',final[final.horizon.eq(24)][['dataset','calibrator','terminal_brier','followup_brier','raw_brier']].to_string(index=False))


if __name__=='__main__':main()
