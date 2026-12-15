"""Reconstruct the exploratory forecast-selection experiment from saved inputs."""
from pathlib import Path
import argparse
import gzip
import hashlib
import json
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
SPACE=ROOT/'studies/forecast_selection'
WORK=SPACE/'work'


def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--out',type=Path,required=True)
 a=p.parse_args();out=a.out.resolve()
 assert not out.exists(),'Choose an absent reproduction output directory'
 def run(*args):subprocess.run([sys.executable,'-B',*map(str,args)],cwd=ROOT,check=True)
 driver=WORK/'scripts/incidentlens_selection.py';verifier=WORK/'scripts/verify_incidentlens_selection.py'
 run(driver,'plan','--out',out)
 run(driver,'prepare','--out',out)
 run(verifier,'--out',out,'--phase','prepared','--report',out/'prepared_verification.json')
 run(driver,'evaluate','--out',out)
 run(verifier,'--out',out,'--phase','complete','--report',out/'complete_verification.json')
 compared={}
 for ref in sorted((SPACE/'reference').rglob('*')):
  if not ref.is_file():continue
  rel=ref.relative_to(SPACE/'reference');actual=out/rel
  assert actual.is_file(),str(rel)
  original=gzip.decompress(ref.read_bytes()) if ref.suffix=='.gz' else ref.read_bytes()
  reproduced=gzip.decompress(actual.read_bytes()) if actual.suffix=='.gz' else actual.read_bytes()
  assert original==reproduced,f'Numerical reference differs: {rel}'
  compared[str(rel)]=hashlib.sha256(reproduced).hexdigest()
 report=dict(all_checks_passed=True,numerical_files_compared=len(compared),outputs=compared,
  scope='Saved-score retrospective reconstruction; no base-classifier retraining')
 (out/'reference_comparison.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
 print(json.dumps(report,indent=2))

if __name__=='__main__':main()
