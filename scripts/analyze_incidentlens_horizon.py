"""Conditional probability contrasts and explicitly post-hoc size/class controls."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'src')]
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss
from incidentlens_horizon import sigmoid
from incidentlens.evaluation.provenance import digest_file,ensure_manifest,write_json_atomic


def paired_brier(y,p0,p1,first,samples=1000):
    delta=(np.asarray(p1)-y)**2-(np.asarray(p0)-y)**2
    weeks=pd.to_datetime(first).dt.to_period('W').astype(str).to_numpy()
    grouped=pd.DataFrame({'week':weeks,'delta':delta,'n':1}).groupby('week')[['delta','n']].sum().to_numpy()
    rng=np.random.default_rng(8401);values=[]
    for _ in range(samples):
        ix=rng.integers(0,len(grouped),len(grouped));values.append(grouped[ix,0].sum()/grouped[ix,1].sum())
    return dict(groups=len(grouped),delta_brier=float(delta.mean()),low=float(np.quantile(values,.025)),high=float(np.quantile(values,.975)))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',default='outputs/incidentlens_horizon_20261117')
    run=Path(parser.parse_args().run);assert json.loads((run/'verification.json').read_text())['all_checks_passed']
    out=run/'analysis'
    manifest=dict(status='Post-hoc explanatory analysis after core external results were inspected; not an independent external test',
        core_manifest_sha256=digest_file(run/'manifest.json'),source_sha256=digest_file(__file__),
        model='f70 horizon_witness-trained dynamic classifier, fixed',controls=['uniform witness sample with terminal/trace sample size','witness sample with identical size AND positive/negative counts'],
        repeats=100,seed=71233,calibrator='same sigmoid C1, same support and slope checks; no test-dependent resampling')
    ensure_manifest(out,manifest)
    if (out/'COMPLETE.json').exists():raise ValueError('Preserve completed analysis')
    m=pd.read_csv(run/'metrics.csv');pairs=[];controls=[];bins=[];rows=[]
    for (ds,horizon),group in m.groupby(['dataset','horizon']):
        cases=pd.read_csv(run/f'{ds}_h{horizon}_cases.csv.gz',dtype={'incident_id':str}).set_index('incident_id')
        for fold in ['f50','f60','f70']:
            key=f'{ds}_{fold}_h{horizon}_horizon_witness_dynamic'
            file=run/'predictions'/f'{key}.csv.gz'
            if not file.exists():continue
            pred=pd.read_csv(file,dtype={'incident_id':str}).set_index('incident_id');y=pred.y.to_numpy(int)
            options={'raw':'p','cal_trace_complete':'p_cal_trace_complete','cal_terminal_observed':'p_cal_terminal_observed','cal_horizon_witness':'p_cal_horizon_witness'}
            for name,column in options.items():
                if column not in pred:continue
                p=pred[column].to_numpy();ece=0.
                for i in range(10):
                    mask=(p>=i/10)&((p<(i+1)/10) if i<9 else p<=1)
                    if mask.any():
                        mean=float(p[mask].mean());rate=float(y[mask].mean());ece+=mask.mean()*abs(mean-rate)
                        bins.append(dict(dataset=ds,horizon=horizon,fold=fold,variant=name,bin=i,n=int(mask.sum()),predicted=mean,observed=rate))
                rows.append(dict(dataset=ds,horizon=horizon,fold=fold,variant=name,n=len(y),brier=float(brier_score_loss(y,p)),ece=float(ece),mean_probability=float(p.mean()),prevalence=float(y.mean())))
            for first,second in [('raw','cal_trace_complete'),('raw','cal_terminal_observed'),('raw','cal_horizon_witness'),('cal_trace_complete','cal_horizon_witness'),('cal_terminal_observed','cal_horizon_witness')]:
                if options[first] not in pred or options[second] not in pred:continue
                pairs.append(dict(dataset=ds,horizon=horizon,fold=fold,variant0=first,variant1=second,
                    **paired_brier(y,pred[options[first]].to_numpy(),pred[options[second]].to_numpy(),cases.loc[pred.index,'first_observed_at'])))
            if fold!='f70':continue
            cal=pd.read_csv(run/'predictions'/f'{key}_calibration.csv.gz',dtype={'incident_id':str})
            witness=cal[cal.rule.eq('horizon_witness')].set_index('incident_id')
            rng=np.random.default_rng(71233)
            for reference in ['trace_complete','terminal_observed']:
                ref=cal[cal.rule.eq(reference)].set_index('incident_id')
                n=len(ref);pos=int(ref.y.sum());neg=n-pos
                if n<30 or min(pos,neg)==0:continue
                wp=witness.index[witness.y.eq(1)].to_numpy();wn=witness.index[witness.y.eq(0)].to_numpy()
                for repeat in range(100):
                    subsets={'size_only':rng.choice(witness.index.to_numpy(),n,replace=False),
                        'size_and_class':np.r_[rng.choice(wp,pos,replace=False),rng.choice(wn,neg,replace=False)]}
                    for control,ids in subsets.items():
                        sub=witness.loc[ids]
                        score,meta=sigmoid(sub.y.to_numpy(int),sub.p.to_numpy(float),pred.p.to_numpy(float))
                        controls.append(dict(dataset=ds,horizon=horizon,reference=reference,control=control,repeat=repeat,
                            n=n,positives=int(sub.y.sum()),status=meta['status'],brier=float(brier_score_loss(y,score)) if score is not None else None))
    for name,data in [('paired_brier',pairs),('matched_controls',controls),('reliability_bins',bins),('probability_metrics',rows)]:
        pd.DataFrame(data).to_csv(out/f'{name}.csv',index=False)
    c=pd.DataFrame(controls)
    if len(c):c[c.status.eq('ok')].groupby(['dataset','horizon','reference','control']).brier.agg(['count','median','min','max']).to_csv(out/'matched_control_summary.csv')
    write_json_atomic(out/'COMPLETE.json',dict(contrasts=len(pairs),matched_controls=len(controls),probability_rows=len(rows)))
    print(json.dumps(dict(contrasts=len(pairs),matched_controls=len(controls)),indent=2))


if __name__=='__main__':main()
