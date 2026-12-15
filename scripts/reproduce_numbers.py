"""Reconstruct main numerical table data from hash-checked saved CSVs.

This uses saved derived results. It does not fit base classifiers, validate raw
provider histories, or produce publication layout files.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import zipfile

HERE = Path(__file__).resolve().parents[1]
DATASETS = ['uci','bpic2013','bpic2014','helpdesk','bpic2012','external_helpdesk']


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=HERE)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--item', default='all', choices=['all', *[f'Table{i}' for i in range(1,8)], *[f'Figure{i}' for i in range(1,4)]])
    a = p.parse_args()
    assert not a.out.exists(), 'Choose an absent numerical output directory'
    root = a.root.resolve()
    locks = json.loads((root/'saved_inputs/numerical_inputs.json').read_text())
    consumed = {}
    def data(part, relative):
        key = part+'!/'+relative
        record = locks[key]
        path = root/record['path']
        assert path.is_relative_to(root)
        content = path.read_bytes()
        digest = hashlib.sha256(content).hexdigest()
        assert digest == record['sha256'], key
        consumed[record['path']] = digest
        return gzip.decompress(content) if path.suffix == '.gz' else content

    def rows(part, relative):
        return list(csv.DictReader(io.StringIO(data(part,relative).decode())))

    def output(name, values):
        assert values, name
        keys = list(dict.fromkeys(k for row in values for k in row))
        with (a.out/(name+'.csv')).open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=keys)
            writer.writeheader();writer.writerows(values)

    def requested(name):
        return a.item == 'all' or a.item == name

    a.out.mkdir(parents=True)
    if requested('Table1'):
        output('Table1',[
            {'rule':'full_trace','requirement':'known outcome; deadline/evidence/first terminal/last exported event before cutoff','scope':'retrospective last-event completion requirement'},
            {'rule':'terminal','requirement':'known outcome; deadline/evidence/first terminal before cutoff','scope':'calibration sample selection'},
            {'rule':'followup','requirement':'known outcome; deadline and evidence before cutoff','scope':'calibration sample selection'},
            {'rule':'raw; training constant','requirement':'original probabilities; constant training positive fraction','scope':'comparison forecasts'},
            {'rule':'known-prior','requirement':'terminal-calibrated odds use known historical follow-up fraction','scope':'prior correction'},
            {'rule':'EM correction','requirement':'historical reference fraction estimated with labels hidden','scope':'prior correction'},
            {'rule':'deadline rule','requirement':'no terminal by deadline; assumes complete recording','scope':'sensitivity analysis; test outcomes unchanged'},
            {'rule':'supplied coverage','requirement':'positive labels require independent coverage to deadline','scope':'additional information assumption'},
            {'rule':'censoring weights','requirement':'upweight cases less likely to be observed','scope':'requires censoring independence and support'},
            {'rule':'test-prior oracle','requirement':'future test fraction','scope':'diagnostic unavailable at fitting'}])
    if requested('Table2'):
        values=[]
        for dataset in DATASETS:
            base='outputs/'+('incidentlens_external_helpdesk_20261117' if dataset=='external_helpdesk' else 'incidentlens_horizon_20261117')
            cases=rows('historical_final',f'{base}/{dataset}_h4_cases.csv.gz')
            cohort=rows('historical_final',f'{base}/cohorts.csv')
            selected={r['rule']:r for r in cohort if r['dataset']==dataset and r['fold']=='f70' and r['horizon']=='4'}
            terminal,followup=selected['terminal_observed'],selected['horizon_witness']
            value={'dataset':dataset,'cases':len(cases),'terminal_n':terminal['calibration_n'],
                'terminal_positive_fraction':int(terminal['calibration_positive'])/int(terminal['calibration_n']),
                'followup_n':followup['calibration_n'],'followup_positive_fraction':int(followup['calibration_positive'])/int(followup['calibration_n']),
                'test_known_n':followup['test_n'],'test_eligible_n':followup['candidate_test'],
                'test_positive_fraction':int(followup['test_positive'])/int(followup['test_n'])}
            values.append(value)
        output('Table2',values)
    if requested('Table3'):
        e='experiments/calibration_checks/'
        output('Table3_displayed_losses',rows('saved_scores',e+'outputs_publication_v1/displayed_scores.csv'))
        output('Table3_full_precision_losses',rows('saved_scores',e+'outputs_saved_v2/final_logloss_long.csv'))
    if requested('Table4'):
        values=rows('review_refits','outputs/incidentlens_calibration_bootstrap_20261118_v2/summary.csv')
        output('Table4',[r for r in values if r['fold']=='f70' and r['horizon']=='24'])
    if requested('Table5'):
        recovery=rows('review_refits','outputs/incidentlens_review_extension_20261118_v2/metrics.csv')
        prior=rows('drift_ipcw','outputs/incidentlens_prior_shift_20261118_v1/metrics.csv')
        contexts=rows('review_refits','outputs/incidentlens_review_extension_20261118_v2/contexts.csv')
        ipcw=rows('drift_ipcw','outputs/incidentlens_drift_ipcw_publication_20261119/ipcw_final24h.csv')
        values=[]
        for ds in DATASETS:
            metrics={r['variant']:r['brier'] for r in recovery if r['dataset']==ds and r['fold']=='f70' and r['horizon']=='24'}
            prior_metrics={r['variant']:r['brier'] for r in prior if r['dataset']==ds and r['fold']=='f70' and r['horizon']=='24'}
            context=next(r for r in contexts if r['dataset']==ds and r['fold']=='f70' and r['horizon']=='24')
            weighted=next(r for r in ipcw if r['dataset']==ds)
            values.append({'dataset':ds,'known_prior':prior_metrics.get('terminal_corrected_known_reference_prior',''),
                'em_all':metrics.get('em_all_arrivals',''),'deadline':metrics.get('timer_assuming_complete_records',''),
                'terminal_ipcw':weighted['terminal_ipcw'],'all_eligible_arrivals':context['reference_n'],
                'awaiting_evidence_at_cutoff':context['reference_without_cutoff_evidence']})
        output('Table5',values)
    if requested('Table6'):
        output('Table6',rows('calibrator_pooling','outputs/incidentlens_calibrator_pooling_publication_20261119/main_pooled_table.csv'))
    if requested('Table7'):
        explanation=json.loads(data('selection','records/servicenow_explanation_20261213.json'))
        output('Table7',[{'outcomes':r['group'],'n':r['n'],'positive_fraction':r['positive_fraction'],
                         'raw_brier':r['methods']['raw']['brier'],
                         'terminal_brier':r['methods']['terminal_observed']['brier']}
                        for r in explanation['rows'] if r['horizon']==24])
    if requested('Figure1'):
        output('Figure1',[{'case':'A','first_record_h':0,'prediction_h':1,'deadline_h':5,'cutoff_h':12,'first_followup_after_deadline_h':6,'terminal_h':48,'known_outcome':1,'terminal_selected_at_cutoff':False,'followup_selected_at_cutoff':True},
                          {'case':'B','first_record_h':0,'prediction_h':1,'deadline_h':5,'cutoff_h':12,'first_followup_after_deadline_h':'unspecified','terminal_h':3,'known_outcome':0,'terminal_selected_at_cutoff':True,'followup_selected_at_cutoff':True}])
    if requested('Figure2'):
        output('Figure2',rows('saved_scores','experiments/calibration_checks/outputs_publication_v1/plotted_reliability.csv'))
    if requested('Figure3'):
        base='experiments/figure_export/frozen/inputs/'
        output('Figure3_A_final_calendar',rows('figure_data',base+'final_calendar_scores.csv'))
        output('Figure3_B_simulation',rows('figure_data',base+'simulation_figure_points.csv'))
    hashes={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(a.out.glob('*.csv'))}
    for name, value in hashes.items():
        assert hashlib.sha256((root/'reference_results'/name).read_bytes()).hexdigest() == value, name
    report={'all_checks_passed':True,'requested_item':a.item,'input_sha256':consumed,'outputs':hashes,
        'scope':'Numerical table/figure data from saved derived results; conceptual Table1/Figure1 reconstructed from stated definitions. No manuscript assets or model/provider reruns.'}
    (a.out/'reproduction_report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'all_checks_passed':True,'outputs':hashes},indent=2))


if __name__=='__main__':
    main()
