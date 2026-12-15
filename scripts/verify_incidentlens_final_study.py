"""Bind final calendar/simulation evidence without changing historical runs."""
from pathlib import Path
import argparse
import json
import re
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from incidentlens.evaluation.provenance import digest_file,write_json_atomic,json_digest


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',default='outputs/incidentlens_strengthening_final_20261117')
    args=parser.parse_args();out=ROOT/args.out
    calendar=ROOT/'outputs/incidentlens_calendar_windows_20261117_v3'
    simulation=ROOT/'outputs/incidentlens_controlled_stream_20261117_v3'
    figures=ROOT/'outputs/incidentlens_final_check_figures_20261117'
    cv=json.loads((calendar/'verification.json').read_text())
    sv=json.loads((simulation/'verification.json').read_text())
    assert cv['all_checks_passed'] and cv['independently_refitted_classifiers']==36
    assert cv['all_grid_rows']==dict(contexts=36,metrics=396,contrasts=216,cohorts=324,week_concentration=396)
    assert cv['verifier_sha256']==digest_file(ROOT/'scripts/verify_incidentlens_calendar_windows.py')
    assert sv['all_checks_passed'] and sv['contexts']==640 and sv['supported_map_refits']==2560
    assert sv['metric_rows']==7680 and sv['contrast_rows']==3840 and sv['exact_grid_coverage']
    assert sv['verifier_sha256']==digest_file(ROOT/'scripts/verify_incidentlens_controlled_stream.py')
    files=[]
    for run,config in [(calendar,'configs/incidentlens_calendar_windows_20261117.json'),
                       (simulation,'configs/incidentlens_controlled_stream_20261117.json')]:
        manifest=json.loads((run/'manifest.json').read_text())
        assert manifest['protocol']==json.loads((ROOT/config).read_text())
        assert json.loads((run/'STARTED.json').read_text())['manifest_sha256']==digest_file(run/'manifest.json')
        for name,sha in manifest.get('sources',manifest.get('source_hashes',{})).items():assert digest_file(ROOT/name)==sha,name
        if run==simulation:
            hashes=json.loads((run/'result_hashes.json').read_text())
            for name,sha in hashes.items():assert digest_file(run/name)==sha,name
        else:
            for item in manifest['data'].values():assert digest_file(ROOT/item['path'])==item['sha256']
            summary=json.loads((run/'summary.json').read_text())
            for name,sha in summary['inputs_sha256'].items():assert digest_file(run/name)==sha,name
            for path in (run/'predictions').glob('*.meta.json'):
                meta=json.loads(path.read_text());fingerprint=meta.pop('fingerprint')
                assert json_digest(meta)==fingerprint
                key=path.name.removesuffix('.meta.json')
                assert digest_file(run/'predictions'/(key+'.csv.gz'))==meta['prediction_sha256']
                assert digest_file(run/'predictions'/(key+'_calibration.csv.gz'))==meta['calibration_sha256']
        files += [f for f in run.rglob('*') if f.is_file()]
    prior=json.loads((calendar/'manifest.json').read_text())['immutable_input_tree']
    roots=json.loads((ROOT/'configs/incidentlens_calendar_windows_20261117.json').read_text())['preservation_roots']
    assert set(prior)=={str(f.relative_to(ROOT)) for name in roots for f in (ROOT/name).rglob('*') if f.is_file()}
    for name,sha in prior.items():assert digest_file(ROOT/name)==sha,name
    proof=json.loads((out/'reviewer_project_test_verification.json').read_text())
    assert proof['passed']==152 and proof['failed']==0 and proof['numerical_and_test_sources_unchanged']
    assert re.search(r'152 passed in [\d.]+s',(out/'project_test_suite.txt').read_text())
    for name,sha in json.loads((out/'reviewer_project_test_sources.json').read_text()).items():
        assert digest_file(ROOT/name)==sha,name
    for name in ['reviewer_calendar_artifact_audit.json','reviewer_controlled_artifact_audit.json']:
        record=json.loads((out/name).read_text())
        assert record['all_checks_passed'],name
        if name=='reviewer_controlled_artifact_audit.json':
            assert record['source_manifest_sha256']==digest_file(simulation/'manifest.json')
        files.append(out/name)
    attack=json.loads((out/'reviewer_controlled_tampering.json').read_text())
    assert attack['all_attacks_rejected'] and attack['attacks']==19
    assert attack['source_manifest_sha256']==digest_file(simulation/'manifest.json')
    files.append(out/'reviewer_controlled_tampering.json')
    graph=json.loads((figures/'provenance.json').read_text())
    assert graph['script_sha256']==digest_file(ROOT/'scripts/plot_incidentlens_final_checks.py')
    render=json.loads((figures/'render_checks.json').read_text())
    assert render['pdf_sha256']==graph['outputs']['final_experiment_checks.pdf']
    assert render['source_folders']==[calendar.name,simulation.name]
    for name,sha in graph['inputs'].items():assert digest_file(ROOT/name)==sha,name
    files += [f for f in figures.iterdir() if f.is_file() and f.suffix not in ['.pdf','.png']]
    # Historical checks stay bound to their numerical drivers, not new docs.
    old=ROOT/'outputs/incidentlens_review_fixes_20261117'
    for name in ['horizon_final_strict_verification.json','external_horizon_final_strict_verification.json',
                 'robustness_final_strict_verification.json','external_robustness_final_strict_verification.json']:
        record=json.loads((old/name).read_text());assert record['all_checks_passed'] and record['exact_grid_coverage']
        source='verify_incidentlens_horizon_v3.py' if 'horizon' in name else 'verify_incidentlens_robustness_v2.py'
        assert record['verifier_sha256']==digest_file(ROOT/'scripts'/source)
        files.append(old/name)
    files += list((ROOT/'src').rglob('*.py'))+list((ROOT/'tests').glob('*.py'))
    files += list((ROOT/'scripts').glob('*incidentlens*.py'))+list((ROOT/'scripts').glob('adapt_*.py'))
    files += [ROOT/'REPRODUCE_INCIDENTLENS.txt',ROOT/'configs/incidentlens_calendar_windows_20261117.json',
              ROOT/'configs/incidentlens_controlled_stream_20261117.json',out/'project_test_suite.txt',
              out/'reviewer_project_test_verification.json',out/'reviewer_project_test_sources.json',
              out/'TRUSTED_STREAM_SEARCH.txt']
    hashes={str(f.relative_to(ROOT)):digest_file(f) for f in sorted(set(files))}
    result_runs=[calendar.name,simulation.name,figures.name,'incidentlens_review_figures_20261117',old.name,out.name]
    write_json_atomic(out/'verification.json',dict(all_checks_passed=True,project_tests_passed=152,
        calendar_run=calendar.name,simulation_run=simulation.name,figure_run=figures.name,
        calibration_run='incidentlens_calibration_controls_20261117_v3',result_runs=result_runs,
        calendar_classifier_fits=36,total_empirical_classifier_fits=324,controlled_classifier_fits=0,
        controlled_contexts=640,new_calendar_attacks_rejected=17,new_controlled_attacks_rejected=19,
        prior_files_unchanged=len(prior),evidence_hashes=hashes,
        scope='Post-hoc empirical sensitivity and controlled mechanism illustration; no audited seventh source or operational-benefit claim'))
    print('Final study verified:',len(hashes),'bound files;',len(prior),'unchanged prior files')


if __name__=='__main__':main()
