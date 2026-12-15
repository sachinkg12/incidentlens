"""Verify the distributed file inventory and SHA-256 hashes."""
from pathlib import Path
import hashlib
import json

ROOT=Path(__file__).resolve().parents[1]


def main():
 manifest=json.loads((ROOT/'CHECKSUMS.json').read_text())
 for rel,expected in manifest['files'].items():
  path=ROOT/rel
  assert path.is_relative_to(ROOT) and path.is_file(),rel
  actual=hashlib.sha256(path.read_bytes()).hexdigest()
  assert actual==expected,f'Changed distribution file: {rel}'
 print(json.dumps(dict(all_checks_passed=True,files=len(manifest['files']),
  scope='Distribution integrity; not authentication of historical clocks'),indent=2))

if __name__=='__main__':main()
