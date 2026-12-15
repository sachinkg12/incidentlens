"""Summary equality is by named columns, not JSON insertion order."""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import pandas as pd
import pytest
from verify_incidentlens_review_extension_v3 import check_context_summary


def test_sorted_json_columns_preserve_all_values(tmp_path):
    record={'z':7,'a':'source','em':{'prior':.4,'iterations':19}}
    pd.json_normalize([record]).to_csv(tmp_path/'contexts.csv',index=False)
    parsed=json.loads(json.dumps(record,sort_keys=True))
    check_context_summary(tmp_path,[parsed])
    table=pd.read_csv(tmp_path/'contexts.csv');table.loc[0,'em.iterations']=20;table.to_csv(tmp_path/'contexts.csv',index=False)
    with pytest.raises(AssertionError):check_context_summary(tmp_path,[parsed])


@pytest.mark.parametrize('extra',[True,False])
def test_missing_or_extra_summary_column_is_rejected(tmp_path,extra):
    table=pd.DataFrame({'key':['source'],'n':[7]})
    if extra:table['unexpected']=1
    else:table=table.drop(columns='n')
    table.to_csv(tmp_path/'contexts.csv',index=False)
    with pytest.raises(AssertionError):check_context_summary(tmp_path,[{'key':'source','n':7}])
