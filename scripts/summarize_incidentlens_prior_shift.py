"""Export every prior-correction context outside its immutable verified run."""
from pathlib import Path
import argparse
import hashlib
import json

import pandas as pd


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True,type=Path);parser.add_argument('--out',required=True,type=Path)
    args=parser.parse_args();run,out=args.run.resolve(),args.out.resolve()
    assert not out.exists() and not out.is_relative_to(run)
    v=json.loads((run/'verification.json').read_text());assert v['all_checks_passed']
    assert v['manifest_sha256']==sha(run/'manifest.json')
    assert v['result_hashes_sha256']==sha(run/'result_hashes.json')
    for name,digest in json.loads((run/'result_hashes.json').read_text()).items():assert sha(run/name)==digest,name
    contexts=pd.read_csv(run/'contexts.csv');metrics=pd.read_csv(run/'metrics.csv')
    contrasts=pd.read_csv(run/'contrasts.csv');checks=pd.read_csv(run/'conditional_score_checks.csv')
    identifiers=['dataset','horizon','fold','key']
    values=metrics.pivot(index=identifiers,columns='variant',values='brier').reset_index()
    statuses=metrics.pivot(index=identifiers,columns='variant',values='status').add_prefix('status__').reset_index()
    table=values.merge(statuses,on=identifiers,validate='one_to_one').merge(contexts,on=identifiers,validate='one_to_one')
    table['em_minus_terminal']=table.terminal_corrected_em-table.terminal
    table['em_minus_witness']=table.terminal_corrected_em-table.witness
    table['known_reference_correction_minus_witness']=table.terminal_corrected_known_reference_prior-table.witness
    table['estimated_reference_prior_error']=table.em_estimated_prior-table.known_reference_prior
    ks=checks.pivot(index=identifiers,columns='label',values='ks_distance').rename(columns={0:'class0_raw_score_ks',1:'class1_raw_score_ks'}).reset_index()
    table=table.merge(ks,on=identifiers,validate='one_to_one');assert len(table)==v['contexts']
    out.mkdir(parents=True)
    table.to_csv(out/'all_contexts.csv',index=False)
    final=table[table.fold.eq('f70')].copy();final.to_csv(out/'final_contexts.csv',index=False)
    counts=[]
    for (variant,reference),g in contrasts.groupby(['variant','reference']):
        good=g[g.status.eq('ok')]
        counts.append(dict(variant=variant,reference=reference,attempted=len(g),supported=len(good),
                           lower_error=int(good.delta_brier.lt(0).sum()),higher_error=int(good.delta_brier.gt(0).sum()),
                           equal_error=int(good.delta_brier.eq(0).sum()),minimum_delta=float(good.delta_brier.min()),
                           maximum_delta=float(good.delta_brier.max())))
    pd.DataFrame(counts).to_csv(out/'direction_counts.csv',index=False)
    failures=contexts[~contexts.em_status.isin(['ok','ok_boundary'])];failures.to_csv(out/'failures.csv',index=False)
    ks_summary=checks.groupby('label').ks_distance.agg(['count','min','median','max']).reset_index()
    ks_summary.to_csv(out/'conditional_score_summary.csv',index=False)
    prior_error=table.loc[table.em_status.isin(['ok','ok_boundary']),'estimated_reference_prior_error']
    summary=dict(all_checks_passed=True,contexts=len(contexts),metric_rows=len(metrics),contrasts=len(contrasts),
                  classifier_fits=0,estimated_statuses={str(k):int(n) for k,n in contexts.em_status.value_counts().items()},
                  comparison_directions=counts,scope='Past witnessed calibration-score reference, overlapping terminal source; no future test labels in EM',
                  prior_estimation_errors=dict(successful=len(prior_error),minimum=float(prior_error.min()),
                      maximum=float(prior_error.max()),mean_absolute=float(prior_error.abs().mean()),
                      median_absolute=float(prior_error.abs().median())),
                  conditional_score_checks=ks_summary.to_dict(orient='records'),
                  interpretation='Established prior adjustment largely closes some headline gaps, with wins and harms elsewhere. Residual gaps are not automatically novel.',
                  cautions=['Better test Brier does not establish accurate recovery of the reference prior.',
                            'Estimated historical reference prior is not an estimate promised accurate for the future test population.',
                            'Known-reference-prior correction uses reference labels only in a separate diagnostic.',
                            'Oracle-test-prior correction is nondeployable and excluded from estimated-arm conclusions.',
                            'Source posterior calibration, class-conditional score stability and independent reference sampling are not established.',
                            'Direction counts are descriptive across inspected dependent contexts, not significance tests or independent replications.'],
                  source_sha256=sha(__file__),inputs={n:sha(run/n) for n in ['manifest.json','verification.json','result_hashes.json',
                        'contexts.csv','metrics.csv','contrasts.csv','conditional_score_checks.csv']})
    (out/'summary.json').write_text(json.dumps(summary,indent=2,sort_keys=True,allow_nan=False)+'\n')
    columns=['dataset','horizon','raw','terminal','terminal_corrected_em','witness',
             'terminal_corrected_known_reference_prior','terminal_corrected_oracle_test_prior']
    explanation=('EM uses only terminal-calibrated probabilities on the cutoff-available witnessed calibration reference; '
        'it does not use reference labels or future test predictions/labels. The reference overlaps the source sample '
        'used to fit the terminal calibrator and remains observation-selected. It is not an independent target sample.\n\n'
        'Headline final24h ServiceNow: terminal Brier .241865, EM-corrected .209280, witness .212801, raw .207802. '
        'The established correction largely closes this gap. However, the EM reference prior estimate .602966 differs '
        'from its observed reference prevalence .539735; being nearer the future known-test prevalence .617860 does '
        'not validate reference-prior recovery. The true-reference-prior diagnostic gives .213547.\n\n'
        'Final24h BPIC2012: terminal .169992, EM .133715, witness .132275, raw .132145. '
        'The correction removes much of the terminal error here too, without a general superiority result. '
        'Across29 supported estimated contexts, EM improves19/worsens10 against terminal and improves14/worsens15 '
        'against witness. One BPIC2014 f50 four-hour EM fit reaches10000 iterations without convergence; '
        'its estimated prior/predictions remain absent while the two separately labeled known-prior diagnostics remain. '
        'Six other estimated arms inherit unsupported/nonpositive source maps.\n\n'
        'Within-class score KS distances are descriptive because samples overlap. The negative-class distances are all0 '
        'by the nested admission design; this is not empirical proof of a label-shift model. Positive-class distances '
        'vary. A nearzero mean source calibration residual is not proof of calibrated source posterior probabilities. '
        'Known-reference and oracle-test prior diagnostics are not interchangeable with estimated correction.\n\n')
    (out/'REPORT.txt').write_text('PRIOR-CORRECTED TERMINAL COMPARATOR - ALL ARMS RETAINED\n\n'+explanation+
        final[columns].to_string(index=False)+'\n\n'+json.dumps(summary,indent=2,sort_keys=True)+'\n')
    print(final[columns].to_string(index=False))


if __name__=='__main__':main()
