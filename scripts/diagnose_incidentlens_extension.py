"""Calibration transport and negative-control diagnostics; no model selection."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss,log_loss


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',default='outputs/incidentlens_extension_20261116')
    out=Path(parser.parse_args().run)
    assert json.loads((out/'verification.json').read_text())['all_checks_passed']
    metric=pd.read_csv(out/'metrics.csv');rows=[];bins=[];support=[];controls=[]
    for (ds,task),group in metric.groupby(['dataset','task']):
        prefix=f'{ds}_{task}';population=json.loads((out/f'{prefix}_population.json').read_text())
        train=pd.read_csv(out/f'{prefix}_train_cohort.csv.gz');prior=float(train.y.mean())
        test=pd.read_csv(out/f'{prefix}_test_cohort.csv.gz')
        reference_brier=float(brier_score_loss(test.y,np.full(len(test),prior)))
        reference_logloss=float(log_loss(test.y,np.full(len(test),prior),labels=[0,1]))
        ca=population['partitions']['calibration']
        support.append(dict(dataset=ds,task=task,calibration_n=ca['n'],calibration_positive=ca['positives'],
            calibration_prevalence=ca['positives']/ca['n'] if ca['n'] else None,test_prevalence=float(test.y.mean()),
            train_prevalence=prior,supports_calibration=ca['n']>=30 and 0<ca['positives']<ca['n']))
        controls.append(dict(dataset=ds,task=task,**json.loads((out/f'{prefix}_negative_control.json').read_text())))
        for row in group.itertuples():
            p=pd.read_csv(out/'predictions'/f'{row.key}.csv.gz')
            score=p.p if row.variant=='raw' else p.p_calibrated
            ece=0.
            for i in range(10):
                mask=score.ge(i/10)&(score.lt((i+1)/10) if i<9 else score.le(1))
                if mask.any():
                    pred=float(score[mask].mean());obs=float(p.loc[mask,'y'].mean());n=int(mask.sum())
                    ece+=n/len(p)*abs(pred-obs)
                    bins.append(dict(key=row.key,variant=row.variant,bin=i,n=n,mean_probability=pred,observed_rate=obs))
            rows.append(dict(key=row.key,dataset=ds,task=task,variant=row.variant,brier=row.brier,logloss=row.logloss,
                ece=ece,mean_probability=float(score.mean()),observed_prevalence=float(p.y.mean()),
                training_prior=prior,training_prior_brier=reference_brier,training_prior_logloss=reference_logloss,
                brier_minus_training_prior=float(row.brier-reference_brier)))
    for name,data in [('calibration_diagnostics',rows),('reliability_bins',bins),('calibration_support',support),('negative_controls',controls)]:
        pd.DataFrame(data).to_csv(out/f'{name}.csv',index=False)
    print(pd.DataFrame(support).to_string(index=False))


if __name__=='__main__':main()
