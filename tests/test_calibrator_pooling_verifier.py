"""Adversarial numerical controls for the independent saved-score verifier."""
import sys
import copy
import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import calibration_families as cf
import pooled_calibration as pc

spec = importlib.util.spec_from_file_location('independent_calibrator_verifier', Path(__file__).resolve().parents[1]/'scripts/verify_incidentlens_calibrator_pooling.py')
v = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v)


def data():
    p = np.repeat([0., .1, .3, .5, .8, 1.], 100)
    y = np.concatenate([np.r_[np.ones(k), np.zeros(100-k)] for k in [10, 20, 25, 55, 70, 90]])
    return y, p


@pytest.mark.parametrize('method', cf.METHODS)
def test_untampered_map_passes_then_changed_coefficient_or_knots_fails(method):
    y, p = data(); target = np.linspace(0, 1, 51)
    model = cf.fit(y, p, method); prediction = cf.predict(model, target)
    v.verify_map(model, y, p, target, prediction)
    altered = copy.deepcopy(model)
    if method == 'isotonic': altered['y_knots'][0] += .01
    else: altered['c'] += .1
    with pytest.raises(AssertionError): v.verify_map(altered, y, p, target, prediction)


@pytest.mark.parametrize('method', cf.METHODS)
def test_constant_map_has_prior_and_explicit_support(method):
    y = np.r_[np.zeros(40),np.ones(20)];p=np.full(60,.2);target=np.array([0,.2,.6,1])
    model=cf.fit(y,p,method)
    v.verify_map(model,y,p,target,cf.predict(model,target))
    model['positive_cal'] += 1
    with pytest.raises(AssertionError):v.verify_map(model,y,p,target)


def test_independent_pava_uses_tie_weights_and_raw_interpolation():
    y = np.r_[np.zeros(30),np.ones(10),np.ones(30),np.zeros(10)]
    p = np.repeat([.2,.8],40)
    assert v.independent_pava(y,p,[0,.2,.5,.8,1]).tolist()==[.25,.25,.5,.75,.75]
    order=np.random.default_rng(5).permutation(len(y))
    np.testing.assert_array_equal(v.independent_pava(y,p,p),v.independent_pava(y[order],p[order],p))
    # Violating blocks have unequal multiplicity; unweighted unique-bin PAVA is wrong.
    assert v.independent_pava([1,1,1,0],[.1,.1,.1,.9],[.1,.5,.9]).tolist()==[.75,.75,.75]


def frame():
    return pd.DataFrame(dict(dataset=['a','a','b','c','c','c'],horizon=[4]*6,
        incident_id=['1','2','1','1','2','3'],fold=['f50']*6,
        first_observed_at=['2026-01-01']*6,delta=[-.2,0,.3,-.1,-.2,0]))


@pytest.mark.parametrize('weighting',['equal_dataset','case'])
@pytest.mark.parametrize('clustering',['dataset','dataset_week'])
def test_independent_cluster_algebra_matches_implementation(weighting,clustering):
    source=frame();a=v.independent_pool(source,weighting,clustering);b=pc.pooled_estimate(source,weighting=weighting,clustering=clustering)
    for name in ['estimate','variance','standard_error','low','high','effective_cluster_count','largest_cluster_weight']:
        assert a[name]==pytest.approx(b[name],abs=1e-14)
    assert a['cluster_summaries']==b['cluster_summaries'] or all(x['score']==pytest.approx(y['score']) for x,y in zip(a['cluster_summaries'],b['cluster_summaries']))


def test_equal_dataset_differs_from_case_and_duplicate_ids_fail():
    source=frame()
    assert v.independent_pool(source)['estimate']!=pytest.approx(v.independent_pool(source,'case')['estimate'])
    with pytest.raises(AssertionError):v.independent_pool(pd.concat([source,source.iloc[:1]]))


def test_same_source_week_across_blocks_is_one_cluster():
    source=frame();source.loc[1,'fold']='f60'
    assert v.independent_pool(source,clustering='dataset_week')['n_clusters']==3
    one=source[source.dataset.eq('a')]
    assert v.independent_pool(one)['status']=='insufficient_clusters'


@pytest.mark.parametrize('method', cf.METHODS)
def test_test_labels_cannot_enter_fit_or_change_saved_map(method):
    import inspect
    import json
    y,p=data();test_p=np.array([.2,.4,.7]);test_y=np.array([0,1,0])
    assert list(inspect.signature(cf.fit).parameters)==['y','p','method']
    before=cf.fit(y,p,method);prediction=cf.predict(before,test_p)
    _before_metric=np.mean((prediction-test_y)**2)
    test_y=1-test_y
    after=cf.fit(y,p,method)
    assert json.dumps(before,sort_keys=True)==json.dumps(after,sort_keys=True)
    assert np.array_equal(prediction,cf.predict(after,test_p))
    assert np.mean((prediction-test_y)**2)!=pytest.approx(_before_metric)


def test_rehashed_numerical_fixture_passes_before_coefficient_corruption_fails(tmp_path):
    import json
    y,p=data();target=np.array([.05,.3,.9]);model=cf.fit(y,p,'beta_mle_monotone')
    saved=cf.predict(model,target)
    source=tmp_path/'source.json';result=tmp_path/'result.json';lock=tmp_path/'result_hashes.json'
    source.write_text(json.dumps(dict(y=y.tolist(),p=p.tolist(),target=target.tolist())))
    result.write_text(json.dumps(dict(model=model,prediction=saved.tolist())))
    source_sha=v.digest(source)
    def rehash():lock.write_text(json.dumps({result.name:v.digest(result)}))
    def validate():
        assert v.digest(source)==source_sha
        assert json.loads(lock.read_text())[result.name]==v.digest(result)
        original=json.loads(source.read_text());output=json.loads(result.read_text())
        v.verify_map(output['model'],original['y'],original['p'],original['target'],output['prediction'])
    rehash();validate()
    bad=json.loads(result.read_text());bad['model']['c']+=.1
    result.write_text(json.dumps(bad));rehash()
    assert json.loads(lock.read_text())[result.name]==v.digest(result)
    with pytest.raises(AssertionError):validate()


def test_fabricated_nonconvergence_cannot_hide_certified_optimum():
    y,p=data();model=cf.fit(y,p,'beta_mle_monotone')
    v.verify_map(model,y,p,[.1,.8],cf.predict(model,[.1,.8]))
    model['status']='calibration_nonconverged'
    with pytest.raises(AssertionError,match='Fabricated nonconvergence'):v.verify_map(model,y,p,[.1,.8])


def test_full_input_lock_allows_exact_declared_pilot_subset_only():
    locked={'source/a':'aaa','source/b':'bbb'}
    v.verify_saved_input_lock({'source/a':'aaa'},locked,pilot=True)
    v.verify_saved_input_lock(locked,locked,pilot=False)
    with pytest.raises(AssertionError):v.verify_saved_input_lock({'source/a':'aaa'},locked,pilot=False)
    with pytest.raises(AssertionError):v.verify_saved_input_lock({'source/a':'tampered'},locked,pilot=True)
    with pytest.raises(AssertionError):v.verify_saved_input_lock({'source/other':'aaa'},locked,pilot=True)
