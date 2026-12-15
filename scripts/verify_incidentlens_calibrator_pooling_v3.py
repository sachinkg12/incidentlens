"""Strict saved-score audit, including every isotonic knot and unused region.

The original scientific outputs and frozen source inventory remain unchanged.
This wrapper adds complete-map checking to the independently reconstructed
cohorts, fits, predictions, metrics and pooled comparisons in checker v2.
"""
from pathlib import Path
import argparse
import importlib.util
import json
import shutil
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
CORE_PATH=ROOT/'scripts/verify_incidentlens_calibrator_pooling_v2.py'
spec=importlib.util.spec_from_file_location('calibrator_pooling_core_auditor_v2',CORE_PATH)
core=importlib.util.module_from_spec(spec);spec.loader.exec_module(core)


def canonical_knots(y,p):
    """Independent weighted PAVA with exact duplicate-score aggregation."""
    x,inverse,counts=np.unique(np.asarray(p,float),return_inverse=True,return_counts=True)
    positives=np.bincount(inverse,weights=np.asarray(y,float),minlength=len(x))
    blocks=[]
    for i in range(len(x)):
        blocks.append([i,i,positives[i],counts[i]])
        while len(blocks)>1 and blocks[-2][2]*blocks[-1][3]>blocks[-1][2]*blocks[-2][3]:
            right=blocks.pop();left=blocks.pop()
            blocks.append([left[0],right[1],left[2]+right[2],left[3]+right[3]])
    fitted=np.empty(len(x))
    for start,stop,s,n in blocks:fitted[start:stop+1]=s/n
    keep=np.ones(len(x),dtype=bool)
    if len(x)>2:keep[1:-1]=(fitted[:-2]!=fitted[1:-1])|(fitted[1:-1]!=fitted[2:])
    return x[keep],fitted[keep]


def check_isotonic_map(model,y,p):
    """Check all saved knots and the complete linear map, not only test scores."""
    x,z=canonical_knots(y,p)
    raw=np.unique(np.asarray(p,float))
    saved_x=np.asarray(model['x_knots'],float);saved_y=np.asarray(model['y_knots'],float)
    assert len(saved_x)==len(saved_y)>0 and np.isfinite(saved_x).all() and np.isfinite(saved_y).all()
    assert np.all(np.diff(saved_x)>0) and np.all(np.diff(saved_y)>=-1e-14)
    assert saved_x[0]==raw[0] and saved_x[-1]==raw[-1]
    positions=np.searchsorted(raw,saved_x)
    assert np.all(positions<len(raw)) and np.array_equal(raw[positions],saved_x)
    # Repeated floating means can leave extra plateau knots one ulp apart in
    # sklearn. Check every ordinate and both curves rather than identical counts.
    assert np.allclose(saved_y,np.interp(saved_x,x,z),rtol=0,atol=1e-12)
    assert np.allclose(np.interp(raw,saved_x,saved_y),np.interp(raw,x,z),rtol=0,atol=1e-12)
    # Both curves interpolate between subsets of raw scores. Their maximum
    # difference occurs at their combined knots, all included in raw above.


def verify(out,write_report=False,check_sources=True,check_protocol=True):
    assert check_sources and check_protocol, 'V3 requires strict current source/protocol checks'
    out=Path(out).resolve()
    report=core.verify(out,write_report=False,check_sources=True,check_protocol=True)
    manifest=json.loads((out/'manifest.json').read_text())
    result_locks=json.loads((out/'result_hashes.json').read_text())
    checked=0;map_hashes={}
    for d,h,f,c,w in core.expected_contexts(manifest['protocol'],manifest['pilot']):
        _,_,_,pools,_,_,_=core.original_context(d,h,f,c,w)
        key=f'{c}_{d}_{f}_h{h}_w{w}';path=out/'maps'/f'{key}.json'
        name=str(path.relative_to(out));sha=core.digest(path)
        assert result_locks[name]==sha
        map_hashes[name]=sha
        models=json.loads(path.read_text())['maps']
        for rule,pool in pools.items():
            model=models['isotonic__'+rule]
            if model['status']=='ok':check_isotonic_map(model,pool.y,pool.p);checked+=1
    report.update(core_auditor_file=str(CORE_PATH.relative_to(ROOT)),core_auditor_sha256=core.digest(CORE_PATH),
                  auditor_file=str(Path(__file__).resolve().relative_to(ROOT)),auditor_sha256=core.digest(Path(__file__)),
                  auditor_version=3,every_saved_isotonic_knot_checked=True,isotonic_full_maps_checked=checked,
                  isotonic_y_absolute_tolerance=1e-12,map_file_hashes=map_hashes,
                  auditor_dependencies={str(CORE_PATH.relative_to(ROOT)):core.digest(CORE_PATH)},
                  coverage_repair='V2 could accept an altered isotonic knot unused by test forecasts. V3 checks every saved x/y knot and complete linear curve against independent weighted PAVA at all unique raw calibration scores. Harmless redundant one-ulp plateau knots are allowed within the stated tolerance.')
    if write_report:
        previous=out/'verification.json'
        archive=ROOT/'outputs/incidentlens_calibrator_pooling_adversarial_20261119/core_v2_verification.json'
        if previous.exists() and json.loads(previous.read_text()).get('auditor_version')!=3:
            archive.parent.mkdir(parents=True,exist_ok=True)
            if archive.exists():assert archive.read_bytes()==previous.read_bytes()
            else:shutil.copyfile(previous,archive)
        previous.write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+'\n')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',required=True,type=Path)
    parser.add_argument('--write-report',action='store_true')
    args=parser.parse_args();print(json.dumps(verify(args.run,args.write_report),indent=2))
