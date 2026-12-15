"""Bind final source checks, frozen inputs, control results and release evidence."""
from pathlib import Path
import argparse
import json
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from incidentlens.evaluation.provenance import digest_file, write_json_atomic


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--evidence', type=Path, default=ROOT / 'outputs/incidentlens_review_fixes_20261117')
    parser.add_argument('--controls', type=Path, default=ROOT / 'outputs/incidentlens_calibration_controls_20261117_v3')
    args = parser.parse_args()
    out, controls = args.evidence.resolve(), args.controls.resolve()
    records = ['horizon_final_strict_verification.json', 'external_horizon_final_strict_verification.json',
               'robustness_final_strict_verification.json', 'external_robustness_final_strict_verification.json']
    files = []
    reports = {}
    expected_counts = [(180, 900), (36, 180), (60, 300), (12, 60)]
    for name, (classifiers, metric_rows) in zip(records, expected_counts):
        path = out / name
        report = json.loads(path.read_text())
        assert report['all_checks_passed'] and report['exact_grid_coverage']
        assert (report['classifiers'], report['metric_rows']) == (classifiers, metric_rows)
        verifier = 'verify_incidentlens_horizon_v3.py' if 'horizon' in name else 'verify_incidentlens_robustness_v2.py'
        assert report['verifier_sha256'] == digest_file(ROOT / 'scripts' / verifier)
        assert report['coverage_contract_sha256'] == digest_file(ROOT / 'scripts/incidentlens_validation_v2.py')
        reports[name] = report
        files.append(path)
    testlog = out / 'project_test_suite.txt'
    testtext = testlog.read_text()
    assert re.search(r'127 passed in [\d.]+s', testtext) and 'failed' not in testtext.lower()
    tested = json.loads((out / 'project_test_verification.json').read_text())
    assert tested['passed'] == 127 and not tested['source_changes_during_project_tests']
    for name, sha in tested['engineering_source_hashes'].items():
        assert digest_file(ROOT / name) == sha, name
    files += [testlog, out / 'project_test_verification.json', out / 'tampering_probes.json']
    attacks = json.loads(files[-1].read_text())
    assert attacks['all_attacks_rejected'] and attacks['attacks'] == 40
    manifest = json.loads((controls / 'manifest.json').read_text())
    cv = json.loads((controls / 'verification.json').read_text())
    assert cv['all_checks_passed'] and cv['settings'] == 108 and cv['metric_grid_rows'] == 1512
    assert cv['verifier_sha256'] == digest_file(ROOT / 'scripts/verify_incidentlens_calibration_controls.py')
    original = manifest['immutable_input_tree']
    current = {str(f.relative_to(ROOT)) for name in manifest['protocol']['preservation_roots']
               for f in (ROOT / name).rglob('*') if f.is_file()}
    assert set(original) == current
    for name, sha in original.items():
        assert digest_file(ROOT / name) == sha, name
    summary = json.loads((controls / 'summary.json').read_text())
    assert summary['complete_grid_independently_verified'] and summary['final_sign_agreement'] == summary['final_supported'] == 30
    for name, sha in summary['input_hashes'].items():
        assert digest_file(controls / name) == sha, name
    figroot = ROOT / 'outputs/incidentlens_review_figures_20261117'
    figures = json.loads((figroot / 'provenance.json').read_text())
    assert figures['checks']['supported'] == 30 and figures['checks']['unsupported'] == 6
    for name, sha in figures['inputs'].items():
        assert digest_file(ROOT / name) == sha, name
    files += [f for folder in [controls, figroot] for f in folder.rglob('*')
              if f.is_file() and f.suffix not in ['.pdf', '.png']]
    # Match the source inventory distributed by package_incidentlens_review.py.
    files += list((ROOT / 'src').rglob('*.py')) + list((ROOT / 'tests').glob('*.py'))
    files += list((ROOT / 'scripts').glob('*incidentlens*.py')) + list((ROOT / 'scripts').glob('adapt_*.py'))
    files += [ROOT / 'REPRODUCE_INCIDENTLENS.txt', ROOT / 'configs/incidentlens_calibration_controls_20261117.json']
    evidence_hashes = {str(f.relative_to(ROOT)): digest_file(f) for f in sorted(set(files))}
    write_json_atomic(out / 'verification.json', dict(
        all_checks_passed=True, project_tests_passed=127, tampering_attacks_rejected=40,
        immutable_prior_files=len(original), prior_runs_exact_file_tree_unchanged=True,
        calibration_run=controls.name, calibration_settings=108, calibration_metric_rows=1512,
        original_classifier_results_unchanged=True, evidence_hashes=evidence_hashes,
        source_reports=reports, scope='Consistency and falsification checks; does not validate historical ingestion or population missingness'))
    print('Release evidence verified:', len(evidence_hashes), 'hash-bound files;', len(original), 'immutable prior files')


if __name__ == '__main__':
    main()
