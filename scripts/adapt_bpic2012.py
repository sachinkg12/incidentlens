"""Fresh BPI2012 procedure check: event attributes only, no case enrichment.

Terminal means the first complete A_ACTIVATED/A_DECLINED/A_CANCELLED record,
not completion of every subsequent work item or proof of real-world resolution.
"""
from __future__ import annotations
import gzip
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import pandas as pd

RAW=Path('data/multi/bpic2012.xes.gz')
OUT=Path('data/multi/bpic2012_canonical.csv')
TERMINAL={'A_ACTIVATED','A_DECLINED','A_CANCELLED'}


def main():
    assert not OUT.exists(),'Preserve canonical data; explicitly choose a new version before overwriting'
    rows=[]
    with gzip.open(RAW,'rb') as stream:
        for _,trace in ET.iterparse(stream,events=['end']):
            if trace.tag.rsplit('}',1)[-1]!='trace':continue
            attrs={};events=[]
            for child in trace:
                tag=child.tag.rsplit('}',1)[-1]
                if tag=='event':
                    events.append({a.attrib.get('key'):a.attrib.get('value') for a in child})
                else:attrs[child.attrib.get('key')]=child.attrib.get('value')
            iid=attrs['concept:name']
            for i,event in enumerate(events):
                activity=event.get('concept:name');life=event.get('lifecycle:transition','complete')
                state=activity if activity in TERMINAL and life.lower()=='complete' else f'{activity}:{life}'
                rows.append(dict(number=iid,incident_state=state,sys_updated_at=event.get('time:timestamp'),
                    assignment_group=event.get('org:resource'),sys_updated_by=event.get('org:resource'),_source_order=i))
            trace.clear()
    frame=pd.DataFrame(rows)
    frame['sys_updated_at']=pd.to_datetime(frame.sys_updated_at,utc=True).dt.tz_localize(None)
    frame=frame.sort_values(['number','sys_updated_at','_source_order'],kind='mergesort')
    group=frame.groupby('number',sort=False)
    frame['opened_at']=group.sys_updated_at.transform('min')
    frame['sys_mod_count']=group.cumcount()
    # Keep recorded resource, not a future case-level actor or financial amount.
    frame=frame.drop(columns=['_source_order'])
    frame.to_csv(OUT,index=False)
    provenance=dict(source_url='https://data.4tu.nl/file/533f66a4-8911-4ac7-8612-1235d65d1f37/3276db7f-8bee-4f2b-88ee-92dbffb5a893',
        doi='10.4121/uuid:3926db30-f712-4394-aebc-75976070e91f',license='4TU General Terms of Use; DataCite metadata retained',
        raw_sha256=hashlib.sha256(RAW.read_bytes()).hexdigest(),canonical_sha256=hashlib.sha256(OUT.read_bytes()).hexdigest(),
        n_cases=int(frame.number.nunique()),n_events=len(frame),terminal_states=sorted(TERMINAL),
        protocol_sha256=hashlib.sha256(Path('configs/incidentlens_horizon_20261117_v2.json').read_bytes()).hexdigest(),
        endpoint='first recorded complete application terminal event; resource mapped to the canonical group field; case attributes omitted')
    Path('data/multi/bpic2012_provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    print(json.dumps(provenance,indent=2))


if __name__=='__main__':main()
