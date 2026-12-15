"""Scientific isolation and paired-week recovery/refit invariants."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
import incidentlens_review_extension as ext
import incidentlens_calibration_bootstrap as boot
from incidentlens_calibration_controls import input_z


def opportunities():
    f=pd.to_datetime(['2020-01-02','2020-01-03','2020-01-05','2020-01-09'])
    return pd.DataFrame(dict(eligible=[True,True,True,False],first_observed_at=f,
        decision_at=f+pd.Timedelta(hours=1),deadline_at=pd.to_datetime(['2020-01-04','2020-01-04','2020-01-10','2020-01-10']),
        first_terminal_at=pd.to_datetime(['2020-01-04','2020-02-01',None,None]),y=[0,1,None,None]),index=list('abcd'))


def test_reference_ignores_outcomes_and_followup_evidence():
    a=opportunities();ids=ext.all_arrival_ids(a,'2020-01-01','2020-01-10');assert ids.tolist()==['a','b']
    a['y']=[1,0,1,1];a['label_available_at']=pd.Timestamp('2099-01-01')
    assert ext.all_arrival_ids(a,'2020-01-01','2020-01-10').equals(ids)
    assert ext.all_arrival_ids(a.drop(columns=['y','label_available_at']),'2020-01-01','2020-01-10').equals(ids)


def test_hypothetical_timer_tie_and_future_terminal_are_separate_from_truth():
    a=opportunities();ids=pd.Index(['a','b']);before=a.copy()
    assert ext.hypothetical_labels(a,ids,'2020-01-10').tolist()==[0,1]
    a.loc['b','first_terminal_at']=pd.Timestamp('2100-01-01')
    assert ext.hypothetical_labels(a,ids,'2020-01-10').tolist()==[0,1]
    assert before.y.tolist()[:2]==a.y.tolist()[:2]
    with pytest.raises(ValueError):ext.hypothetical_labels(a,pd.Index(['c']),'2020-01-10')


@pytest.mark.parametrize('a,b',[(np.array([.1]),np.array([.1,.1])),(np.array([np.nan]),np.array([np.nan])),(np.array([.1]),np.array([.1001]))])
def test_recovery_rejects_shape_nonfinite_and_small_prediction_changes(a,b):
    with pytest.raises(AssertionError):ext.require_match(a,b,{'recovery_rtol':2e-13,'recovery_atol':2e-14})


def test_bootstrap_zero_weight_rows_do_not_supply_a_class():
    y=np.r_[np.zeros(30),np.ones(30)];p=np.r_[np.full(30,.2),np.full(30,.8)]
    result=boot.expanded_fit(y,p,np.r_[np.ones(30),np.zeros(30)])
    assert result['status']=='insufficient_calibration_support' and result['positives']==0


@pytest.mark.parametrize('bad',[-1,.5,np.nan])
def test_invalid_multiplicities_are_not_silently_cast(bad):
    with pytest.raises(ValueError):boot.expanded_fit([0,1],[.2,.8],[1,bad])


def test_refit_uses_exact_integer_multiplicities_and_c1_regularization():
    y=np.tile([0,1],30);p=np.tile([.25,.75],30);weights=np.tile([2,1,0],20)
    fit=boot.expanded_fit(y,p,weights);ids=np.repeat(np.arange(len(y)),weights)
    direct=LogisticRegression(C=1,max_iter=2000).fit(input_z(p[ids])[:,None],y[ids])
    np.testing.assert_allclose([fit['slope'],fit['intercept']],[direct.coef_[0,0],direct.intercept_[0]],atol=1e-14)
    assert fit['n']==len(ids)


def test_identical_pools_share_week_draws_and_give_zero_paired_differences():
    ids=[f'c{i}' for i in range(40)];test=[f't{i}' for i in range(8)]
    pool=pd.DataFrame(dict(incident_id=ids,y=np.tile([0,1],20),p=np.tile([.2,.8],20)))
    cal=pd.concat([pool.assign(rule=r) for r in boot.RULES],ignore_index=True)
    cases=pd.DataFrame(dict(first_observed_at=pd.to_datetime(['2020-01-02']*20+['2020-01-09']*20+['2020-02-02']*4+['2020-02-09']*4)),index=ids+test)
    pred=pd.DataFrame(dict(y=[0,1]*4,p=[.2,.8]*4),index=test)
    frame,summary,draw=boot.bootstrap_context(pred,cal,cases,dict(bootstrap_seed=7,bootstrap_replicates=12),0)
    assert frame.status.eq('ok').all()
    np.testing.assert_allclose(frame.delta_fixed_test,0,atol=1e-14);np.testing.assert_allclose(frame.delta_joint,0,atol=1e-14)
    assert np.all(draw['calibration'].sum(axis=1)==2) and summary['test']['occupied_weeks']==2


def test_changed_calibrated_column_is_rejected_even_with_rehashed_file(tmp_path):
    from incidentlens.evaluation.provenance import digest_file,json_digest
    from scipy.special import expit
    key='toy';(tmp_path/'predictions').mkdir()
    pred=pd.DataFrame({'p':[.2,.8]})
    meta={'calibration':{r:dict(status='ok',slope=1.,intercept=0.) for r in ext.h.RULES}}
    for r in ext.h.RULES:pred['p_cal_'+r]=pred.p
    path=tmp_path/'predictions'/f'{key}.csv.gz';cp=tmp_path/'predictions'/f'{key}_calibration.csv.gz'
    pred.to_csv(path,index=False,compression='gzip');pd.DataFrame({'p':[.2,.8]}).to_csv(cp,index=False,compression='gzip')
    meta.update(prediction_sha256=digest_file(path),calibration_sha256=digest_file(cp));meta['fingerprint']=json_digest(meta)
    protocol={'recovery_rtol':2e-13,'recovery_atol':2e-14}
    ext.validate_saved(tmp_path,key,pred,meta,protocol)
    pred.loc[0,'p_cal_terminal_observed']=.22;pred.to_csv(path,index=False,compression='gzip')
    meta['prediction_sha256']=digest_file(path);meta['fingerprint']=json_digest({k:v for k,v in meta.items() if k!='fingerprint'})
    with pytest.raises(AssertionError):ext.validate_saved(tmp_path,key,pred,meta,protocol)


@pytest.mark.parametrize('attack',['nesting','duplicate','label','score'])
def test_bootstrap_rejects_invalid_shared_cohorts(attack):
    a=pd.DataFrame({'incident_id':['a','b','a','b'],'rule':['terminal_observed']*2+['horizon_witness']*2,'y':[0,1,0,1],'p':[.2,.8,.2,.8]})
    if attack=='nesting':a.loc[1,'incident_id']='outside'
    elif attack=='duplicate':a.loc[1,'incident_id']='a'
    elif attack=='label':a.loc[2,'y']=1
    else:a.loc[2,'p']=.3
    with pytest.raises(AssertionError):boot.validate_pairing(a)


def test_context_summary_tampering_is_rejected(tmp_path):
    from verify_incidentlens_review_extension import check_context_summary
    records=[dict(key='a',reference_n=17,em={'estimated_prior':.4})]
    table=pd.json_normalize(records);table.to_csv(tmp_path/'contexts.csv',index=False)
    check_context_summary(tmp_path,records)
    table.loc[0,'reference_n']=18;table.to_csv(tmp_path/'contexts.csv',index=False)
    with pytest.raises(AssertionError):check_context_summary(tmp_path,records)


def test_all_arrival_em_predictions_ignore_reference_and_test_outcomes():
    import json
    from scipy.special import expit
    y=np.tile([0,1],15);raw=np.tile([.2,.8],15)
    cal=pd.DataFrame(dict(rule='terminal_observed',y=y,p=raw))
    pred=pd.DataFrame(dict(y=[0,1]*4,p=[.2,.8]*4,p_cal_terminal_observed=[.2,.8]*4,p_cal_horizon_witness=[.2,.8]*4))
    scores=pd.DataFrame(dict(raw=[.25,.75]*20,assumed_complete_label=[0,1]*20,y=[0]*40))
    meta={'calibration':{r:dict(status='ok',slope=1.,intercept=0.) for r in ['terminal_observed','horizon_witness']}}
    settings=json.loads(ext.prior.CONFIG.read_text())['em']
    a=ext.compare(scores,pred,cal,meta,settings)
    scores['y']=1;pred['y']=1
    b=ext.compare(scores,pred,cal,meta,settings)
    assert a[2]['em']['estimated_prior']==b[2]['em']['estimated_prior']
    np.testing.assert_array_equal(a[0].em_all_arrivals,b[0].em_all_arrivals)


def test_verification_accepts_empty_score_arrays_without_imputing_any_values():
    from verify_incidentlens_review_extension import close
    close(pd.Series([],dtype=object),np.array([],dtype=float))
