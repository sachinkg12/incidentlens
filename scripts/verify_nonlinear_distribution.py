"""Independently reconstruct the distributed known-truth simulation results.

New locks describe this verification, not the original generation chronology.
"""
from pathlib import Path
import argparse
import importlib.util
import json
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]
STUDY=ROOT/'studies/calibration_checks'
sys.path[:0]=[str(STUDY),str(ROOT/'scripts'),str(ROOT/'src')]
import nonlinear_stream as driver
import verify_nonlinear as verifier
from incidentlens.evaluation.provenance import digest_file,write_json_atomic


def main():
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--out',type=Path,default=ROOT/'validation_runs/nonlinear')
 args=parser.parse_args();out=args.out.resolve()
 assert not out.exists(),'Choose an absent verification output directory'
 source=STUDY/'outputs_nonlinear'
 shutil.copytree(source,out)
 protocol=json.loads(driver.CONFIG.read_text())
 manifest=dict(protocol=protocol,sources={str(p.relative_to(ROOT)):digest_file(p) for p in driver.source_paths()},
  runtime=driver.h.runtime_signature(),oracle_scope=protocol['oracle_scope'],
  context='Distribution verification of unchanged saved numerical streams; not an original execution lock')
 write_json_atomic(out/'manifest.json',manifest)
 write_json_atomic(out/'STARTED.json',dict(manifest_sha256=digest_file(out/'manifest.json')))
 files=[*sorted((out/'streams').glob('*')),*[out/(n+'.csv') for n in ['contexts','metrics','contrasts','cohorts']]]
 write_json_atomic(out/'result_hashes.json',{str(f.relative_to(out)):digest_file(f) for f in files})
 import pandas as pd
 write_json_atomic(out/'COMPLETE.json',dict(contexts=protocol['expected_contexts'],
  metric_rows=len(pd.read_csv(out/'metrics.csv')),contrast_rows=len(pd.read_csv(out/'contrasts.csv')),
  cohort_rows=len(pd.read_csv(out/'cohorts.csv')),classifier_fits=0))
 verifier.verify(out)
 driver.summarize(out,protocol)
 verifier.verify_summary(out)
 print(json.dumps(dict(all_checks_passed=True,contexts=protocol['expected_contexts'],
  scope='Independent reconstruction from saved synthetic streams; no external validation'),indent=2))

if __name__=='__main__':main()
