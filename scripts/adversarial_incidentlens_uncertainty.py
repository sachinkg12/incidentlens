import sys,json
from pathlib import Path
import numpy as np,pandas as pd,yaml
from sklearn.metrics import roc_auc_score
sys.path.insert(0,'src')
from incidentlens.data.loader import load_event_log
from incidentlens.labels.difficulty import build_incident_facts
cfg=yaml.safe_load(Path('configs/experiment_default.yaml').read_text());raw=load_event_log(cfg);f=build_incident_facts(raw)
base=Path('outputs/incidentlens_20261116/predictions')
a=pd.read_csv(base/'uci_main_long_q75_prethreshold_k5_dynamic_gb_s42.csv.gz').set_index('incident_id');b=pd.read_csv(base/'uci_main_long_q75_prethreshold_k5_static_gb_s42.csv.gz').set_index('incident_id');assert a.index.equals(b.index)
rows=[]
for freq in ['D','W']:
 groups=f.loc[a.index,'opened_at'].dt.to_period(freq).astype(str).to_numpy();levels=np.unique(groups);indices=[np.flatnonzero(groups==g) for g in levels];rng=np.random.default_rng(6527);values=[]
 for rep in range(2000):
  i=np.concatenate([indices[g] for g in rng.integers(0,len(levels),len(levels))]);y=a.y.to_numpy()[i]
  if len(np.unique(y))<2:continue
  values.append(roc_auc_score(y,a.p.to_numpy()[i])-roc_auc_score(y,b.p.to_numpy()[i]))
 lo,hi=np.quantile(values,[.025,.975]);rows.append(dict(group=freq,n_groups=len(levels),valid_resamples=len(values),delta=roc_auc_score(a.y,a.p)-roc_auc_score(b.y,b.p),low=lo,high=hi))
print(json.dumps(rows,indent=2));Path('outputs/adversarial_20261116/time_cluster_bootstrap.json').write_text(json.dumps(rows,indent=2))
