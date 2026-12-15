"""Independent reconstruction audit for the corrected IPCW support-boundary experiment.

Deliberately imports no experiment-driver or cohort-helper functions.  It derives
the censor histories, event-first reverse KM, labels, weights, fits and losses
again from locked upstream inputs.  This checks reproducibility, not whether an
unverified historical observation contract or censor-independence assumption holds.
"""
from pathlib import Path
import argparse
import hashlib
import itertools
import json
import sys
import warnings

import numpy as np
import pandas as pd
import scipy
from scipy.special import expit, logit
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'configs/incidentlens_ipcw_20261119_v2.json'
VARIANTS = ['raw', 'terminal', 'followup', 'coverage_unweighted',
            'terminal_ipcw', 'terminal_ipcw_normalized', 'horizon_ipcw', 'oracle_complete']


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path, indexed=False):
    d = pd.read_csv(path, float_precision='round_trip', dtype={'incident_id': str})
    if indexed:
        assert 'incident_id' in d and not d.incident_id.duplicated().any(), str(path)
        d = d.set_index('incident_id')
    return d


def close(actual, expected, name='number'):
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=2e-12,
                               equal_nan=True, err_msg=str(name))


def same(a, b, name='value'):
    if a is None or b is None:
        assert a is None and b is None, (name, a, b)
    elif isinstance(b, (float, np.floating)):
        close(a, b, name)
    else:
        assert a == b, (name, a, b)


def frame_equal(actual, expected, name):
    assert list(actual.columns) == list(expected.columns), (name, 'columns')
    assert actual.index.equals(expected.index), (name, 'index')
    if expected.empty:
        return  # CSV has no observations from which to infer column dtypes.
    for col in expected:
        a, e = actual[col], expected[col]
        if pd.api.types.is_numeric_dtype(e.dtype):
            close(a.to_numpy(), e.to_numpy(), (name, col))
        else:
            assert np.array_equal(a.to_numpy(), e.to_numpy()), (name, col)


def reverse_km(time, event):
    """An independently grouped product-limit censoring estimator.

    Original events leave the risk set before same-time censoring.  We retain
    both limits so an event at u uses the product strictly before u.
    """
    time = np.asarray(time)
    event = np.asarray(event, dtype=bool)
    assert time.ndim == 1 and time.shape == event.shape
    assert np.isfinite(time).all() and (time >= 0).all()
    remaining, survival, rows = len(time), 1.0, []
    for t in sorted(set(time.tolist())):
        mask = time == t
        deaths = int(np.count_nonzero(event & mask))
        censored = int(np.count_nonzero(~event & mask))
        before = survival
        if censored:
            assert remaining - deaths >= censored
            survival *= (remaining - deaths - censored) / (remaining - deaths)
        rows.append(dict(time=t, at_risk=remaining, events=deaths,
                         censored=censored, g_before=before, g_after=survival))
        remaining -= deaths + censored
    return pd.DataFrame(rows, columns=['time', 'at_risk', 'events', 'censored', 'g_before', 'g_after'])


def g_left(km, queries):
    queries = np.asarray(queries)
    if km.empty:
        return np.ones(queries.shape, dtype=float)
    # right-continuous step curve, queried at its strict left limit.
    indices = np.searchsorted(km.time.to_numpy(), queries, side='left')
    values = np.r_[1.0, km.g_after.to_numpy()]
    return values[indices]


def reconstruct_weights(frame, horizon, oracle):
    n = len(frame)
    observed = frame.terminal_observed.to_numpy(dtype=bool)
    time = frame.time_observed.to_numpy()
    km = reverse_km(time, observed)
    early = observed & (time <= horizon)
    survives = (time >= horizon) & ~early
    ty = np.full(n, -1, dtype=int)
    ty[observed] = (time[observed] > horizon).astype(int)
    hy = np.full(n, -1, dtype=int)
    hy[early], hy[survives] = 0, 1
    gt = g_left(km, time)
    gh = float(g_left(km, horizon)) if n else 0.0
    tw, hw = np.zeros(n), np.zeros(n)
    assert (gt[observed] > 0).all()
    tw[observed] = 1.0 / gt[observed]
    hstatus = ('insufficient_censoring_sample' if not n else
               'ok' if gh > 0 else 'censoring_horizon_no_support')
    if hstatus == 'ok':
        hw[early], hw[survives] = 1.0 / gt[early], 1.0 / gh
    norm = tw * np.count_nonzero(tw) / tw.sum() if tw.sum() else tw.copy()
    labels = dict(terminal=ty, followup=frame.followup_y.to_numpy(dtype=int),
                  coverage_unweighted=hy, terminal_ipcw=ty,
                  terminal_ipcw_normalized=ty, horizon_ipcw=hy)
    weights = dict(terminal=(ty >= 0).astype(float),
                   followup=(labels['followup'] >= 0).astype(float),
                   coverage_unweighted=(hy >= 0).astype(float), terminal_ipcw=tw,
                   terminal_ipcw_normalized=norm, horizon_ipcw=hw)
    if oracle:
        labels['oracle_complete'] = frame.y_true.to_numpy(dtype=int)
        weights['oracle_complete'] = np.ones(n)
    diagnostics = dict(g_horizon=gh, n_eligible=n, observed_terminals=int(observed.sum()),
        censor_event_tie_times=int(((km.events > 0) & (km.censored > 0)).sum()),
        min_g_observed_terminal=float(gt[observed].min()) if observed.any() else None,
        terminal_weight_sum_over_eligible=float(tw.sum()/n) if n else None,
        km_terminal_tail_mass=float(np.prod(1-km.events/km.at_risk)) if n else None,
        terminal_tail_support='not_certified_by_finite_observed_weights')
    return km, labels, weights, hstatus, diagnostics


def refit(labels, raw, weights, test_raw, blocked=None):
    weights = np.asarray(weights, dtype=float)
    labels = np.asarray(labels)
    mask = weights > 0
    y, w = labels[mask], weights[mask]
    assert np.isfinite(weights).all() and (weights >= 0).all()
    n = len(y)
    meta = dict(n=n, weight_sum=float(w.sum()),
        effective_n=float(w.sum()**2 / np.dot(w, w)) if n else 0.0,
        max_weight=float(w.max()) if n else 0.0,
        max_weight_share=float(w.max()/w.sum()) if n else 0.0,
        weighted_positive_mass=float(np.sum(w*(y == 1))),
        weighted_negative_mass=float(np.sum(w*(y == 0))),
        weighted_positive_fraction=float(np.dot(w, y)/w.sum()) if n else None)
    if blocked:
        return None, dict(status=blocked, **meta)
    if n < 30 or len(set(y.tolist())) < 2:
        return None, dict(status='insufficient_calibration_support', **meta)
    assert np.isin(y, [0, 1]).all()
    z = logit(np.clip(np.asarray(raw)[mask], 1e-6, 1-1e-6)).reshape(-1, 1)
    with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=1):
        warnings.simplefilter('always', ConvergenceWarning)
        fit = LogisticRegression(C=1, max_iter=2000).fit(z, y.astype(int), sample_weight=w)
    slope, intercept = float(fit.coef_.item()), float(fit.intercept_.item())
    status = ('calibration_nonconverged' if any(issubclass(x.category, ConvergenceWarning) for x in caught)
              else 'nonpositive_calibration_slope' if slope <= 0 else 'ok')
    meta.update(status=status, slope=slope, intercept=intercept, n_iter=int(fit.n_iter_[0]))
    prediction = expit(slope*logit(np.clip(test_raw, 1e-6, 1-1e-6))+intercept) if status == 'ok' else None
    return prediction, meta


def simulation_frame(cases, events, spec, scenario, p):
    cal = cases[cases.split == 'calibration']
    random = np.random.default_rng(int(spec['seed']) + p['seed_offset']).random((len(cal), 2))
    h = int((cal.deadline_sec-cal.decision_sec).iloc[0])
    admin = -cal.decision_sec.to_numpy()-1
    multiplier = np.ones(len(cal))
    if scenario == 'risk_dependent_dropout':
        multiplier = np.exp(p['covariate_beta']*cal.x.to_numpy())
    elif scenario == 'outcome_dependent_dropout':
        multiplier = np.exp(p['outcome_beta']*(2*cal.y_true.to_numpy()-1))
    expo = np.maximum(1, np.floor(-np.log1p(-random[:, 1]) *
                      p['dropout_exponential_mean_hours']*3600*multiplier)).astype(np.int64)
    duration = np.where(random[:, 0] < p['dropout_long_probability'],
                        int(p['dropout_long_days']*86400), expo)
    if scenario == 'administrative_only':
        duration = np.full(len(cal), int(p['dropout_long_days']*86400))
    elif scenario == 'late_support_gap':
        lo, hi = p['late_support_range_horizons']
        start = lo*h + p['late_support_min_extra_seconds']
        duration = (start + np.floor(random[:, 1]*(hi*h-start))).astype(np.int64)
    elif scenario == 'horizon_support_gap':
        lo, hi = p['horizon_support_range_horizons']
        duration = np.maximum(1, np.floor((lo+(hi-lo)*random[:, 1])*h)).astype(np.int64)
    eligible = cal.deadline_sec.to_numpy() < 0
    cal = cal.loc[eligible]
    duration, admin = duration[eligible], admin[eligible]
    censor = np.minimum(duration, admin)
    terminal = (cal.terminal_sec-cal.decision_sec).to_numpy()
    observed = terminal <= censor
    end = pd.Series(cal.decision_sec.to_numpy()+censor, index=cal.index)
    ev = events[events.incident_id.isin(cal.index)]
    ev = ev[ev.time_sec <= ev.incident_id.map(end)]
    after_h = ev[ev.time_sec >= ev.incident_id.map(cal.deadline_sec)]
    witnessed = cal.index.isin(after_h.incident_id)
    follow = np.where(observed & (terminal <= h), 0, np.where(witnessed, 1, -1))
    frame = pd.DataFrame(dict(x=cal.x, y_true=cal.y_true, p_raw=cal.p_raw,
        decision_sec=cal.decision_sec, deadline_sec=cal.deadline_sec,
        terminal_duration_true=terminal, potential_censor_duration=duration,
        censor_duration=censor, time_observed=np.minimum(terminal, censor),
        terminal_observed=observed, followup_y=follow), index=cal.index)
    assert np.array_equal(follow[follow >= 0], cal.y_true.to_numpy()[follow >= 0])
    return frame, h


def historical_frame(scores, cutoff, horizon):
    dates = {x: pd.to_datetime(scores[x], format='mixed') for x in
             ['decision_at', 'deadline_at', 'label_available_at', 'first_terminal_at']}
    b = pd.Timestamp(cutoff)
    assert dates['deadline_at'].lt(b).all()
    d = dates['decision_at'].to_numpy(dtype='datetime64[ns]').astype(np.int64)
    t = dates['first_terminal_at'].to_numpy(dtype='datetime64[ns]').astype(np.int64)
    censor = b.value-d-1
    event = dates['first_terminal_at'].notna().to_numpy() & (t < b.value)
    known = scores.y.notna() & dates['label_available_at'].lt(b)
    frame = pd.DataFrame(dict(p_raw=scores.raw.to_numpy(), censor_duration=censor,
        time_observed=np.where(event, t-d, censor), terminal_observed=event,
        followup_y=np.where(known, scores.y.fillna(-1).to_numpy(dtype=int), -1)), index=scores.index)
    assert (frame.time_observed > 0).all()
    return frame, int(horizon*3600*10**9)


def unsupported_terminal_mask(durations, upper_support, *, exclusive_upper):
    """Flag terminal times no attainable inclusive censor duration can reach.

    A floored uniform draw with U<1 excludes its upper endpoint. The
    administrative bound is already an inclusive maximum and retains strict >.
    """
    durations = np.asarray(durations)
    return durations >= upper_support if exclusive_upper else durations > upper_support


def runtime_signature():
    paths = sorted((ROOT/'src').rglob('*.py')) + [ROOT/'scripts/run_incidentlens_audit.py']
    return dict(source_hashes={str(x.relative_to(ROOT)): digest(x) for x in paths},
                versions=dict(python=sys.version, numpy=np.__version__, pandas=pd.__version__,
                              sklearn=sklearn.__version__, scipy=scipy.__version__))


def verify(out):
    out = Path(out).resolve()
    manifest = json.loads((out/'manifest.json').read_text())
    p = manifest['protocol']
    assert json.loads(CONFIG.read_text()) == p
    assert p['version'] == 'ipcw-calibration-20261119-v2-support-boundary'
    assert p['variants'] == VARIANTS
    expected_sources = {'configs/incidentlens_ipcw_20261119_v2.json', 'tests/test_incidentlens_ipcw_boundaries.py',
        'src/incidentlens/evaluation/provenance.py'} | {'scripts/'+x for x in
        ['incidentlens_ipcw_v2.py', 'verify_incidentlens_ipcw_v3.py', 'incidentlens_controlled_stream.py',
         'incidentlens_horizon_v3.py', 'run_incidentlens_audit.py']}
    assert set(manifest['sources']) == expected_sources, 'Source inventory'
    for name, sha in manifest['sources'].items():
        assert digest(ROOT/name) == sha, name
        assert digest(out/'frozen_sources'/Path(name).name) == sha, name
    assert runtime_signature() == manifest['runtime'], 'Runtime/source binding'
    assert json.loads((out/'STARTED.json').read_text()) == {'manifest_sha256': digest(out/'manifest.json')}
    pilot = manifest['pilot']
    assert isinstance(pilot, bool)
    bp = json.loads((ROOT/p['base_protocol']).read_text())
    original, historical = ROOT/p['base_run'], ROOT/p['real_run']
    source_hashes = json.loads((original/'result_hashes.json').read_text())
    real_hashes = json.loads((historical/'result_hashes.json').read_text())
    expected_inputs = {p['base_protocol']} | {str((folder/n).relative_to(ROOT))
        for folder in [original, historical] for n in
        ['manifest.json', 'STARTED.json', 'COMPLETE.json', 'verification.json', 'result_hashes.json']}
    for folder in [original, historical]:
        assert json.loads((folder/'STARTED.json').read_text()) == {'manifest_sha256': digest(folder/'manifest.json')}
        upstream_verification = json.loads((folder/'verification.json').read_text())
        assert upstream_verification['all_checks_passed'] is True
        assert upstream_verification['result_hashes_sha256'] == digest(folder/'result_hashes.json')
    expected_inputs.add(str((historical/'contexts.csv').relative_to(ROOT)))
    assert digest(historical/'contexts.csv') == real_hashes['contexts.csv']
    real_contexts = read(historical/'contexts.csv')
    assert not real_contexts.key.duplicated().any()
    expected_real = {f'{ds}_{fold}_h{h}' for ds, fold, h in itertools.product(
        ['uci', 'bpic2012', 'bpic2013', 'bpic2014', 'helpdesk', 'external_helpdesk'],
        ['f50', 'f60', 'f70'], [4, 24])}
    assert set(real_contexts.key) == expected_real
    for r in real_contexts.itertuples():
        assert r.key == f'{r.dataset}_{r.fold}_h{r.horizon}'
    if pilot:
        real_contexts = real_contexts[real_contexts.key == 'uci_f70_h24']
    specs = []
    for reg, delay, wait, drop, seed in itertools.product(bp['regimes'], bp['positive_delay_days'],
            bp['followup_mean_hours'], bp['nonterminal_drop'], bp['seeds']):
        if reg != p['regime']:
            continue
        key = f'{reg}_d{delay}_w{wait}_m{int(drop*100)}_s{seed}'
        specs.append(dict(key=key, regime=reg, delay_days=delay, wait_hours=wait, drop=drop, seed=seed))
    if pilot:
        specs = specs[:1]
    sim = {s['key']+'__'+scenario: (s, scenario) for s in specs for scenario in p['censor_scenarios']}
    real = {r.key: r for r in real_contexts.itertuples()}
    keys = set(sim) | set(real)
    assert len(sim) == (6 if pilot else p['n_simulation_contexts'])
    assert len(real) == (1 if pilot else p['n_real_contexts'])
    contexts, metrics = read(out/'contexts.csv'), read(out/'metrics.csv')
    assert not contexts.context_key.duplicated().any() and set(contexts.context_key) == keys
    assert not metrics.duplicated(['context_key', 'variant']).any()
    assert set(zip(metrics.context_key, metrics.variant)) == {(k, v) for k in keys
        for v in (VARIANTS if k in sim else VARIANTS[:-1])}
    expected_files = {'contexts.csv', 'metrics.csv'} | {f'contexts/{k}/{n}' for k in keys
        for n in ['calibration.csv.gz', 'censor_km.csv', 'maps.json', 'predictions.csv.gz']}
    hashes = json.loads((out/'result_hashes.json').read_text())
    assert set(hashes) == expected_files
    for name, sha in hashes.items():
        assert digest(out/name) == sha, name
    counts = dict(contexts=0, simulation_contexts=len(sim), historical_contexts=len(real),
                  classifier_fits=0, calibration_map_attempts=0, failed_maps=0)
    records = contexts.set_index('context_key')

    def check_context(k, frame, h, test, record):
        path = out/'contexts'/k
        km, labels, weights, hstatus, diag = reconstruct_weights(frame, h, k in sim)
        expected_cal = frame.copy()
        for v in labels:
            expected_cal['label_'+v], expected_cal['weight_'+v] = labels[v], weights[v]
        frame_equal(read(path/'calibration.csv.gz', True), expected_cal, (k, 'calibration'))
        frame_equal(read(path/'censor_km.csv'), km, (k, 'KM'))
        maps = json.loads((path/'maps.json').read_text())
        assert set(maps) == set(labels), (k, 'map grid')
        pred = test.copy()
        for v in labels:
            block = hstatus if v == 'horizon_ipcw' and hstatus != 'ok' else None
            prediction, meta = refit(labels[v], frame.p_raw.to_numpy(), weights[v], test.raw.to_numpy(), block)
            meta['ids'] = frame.index[weights[v] > 0].tolist()
            assert set(maps[v]) == set(meta), (k, v, 'map metadata fields')
            for name, value in meta.items():
                same(maps[v][name], value, (k, v, name))
            counts['calibration_map_attempts'] += 1
            if prediction is not None:
                pred[v] = prediction
            else:
                counts['failed_maps'] += 1
        frame_equal(read(path/'predictions.csv.gz', True), pred, (k, 'predictions'))
        expected_record = dict(**record, **diag)
        row = records.loc[k]
        for name, value in expected_record.items():
            a = row[name]
            if value is None:
                assert pd.isna(a), (k, name, a)
            else:
                same(a, value, (k, name))
        for name in set(row.index)-set(expected_record):
            assert pd.isna(row[name]), (k, 'unexpected populated metadata', name)
        for v in (VARIANTS if k in sim else VARIANTS[:-1]):
            r = metrics[(metrics.context_key == k) & (metrics.variant == v)].iloc[0]
            metadata = dict(scope=record['scope'], dataset=record.get('dataset', 'simulation'),
                            scenario=record['scenario'], n_test=len(test),
                            status='ok' if v in pred else maps[v]['status'])
            for name, value in metadata.items():
                same(r[name], value, (k, v, name))
            if v in pred:
                pp = pred[v].to_numpy()
                close(r.brier, np.mean((pp-pred.y.to_numpy())**2), (k, v, 'Brier'))
                close(r.mean_probability, pp.mean(), (k, v, 'mean probability'))
                if 'p_true' in pred:
                    q = pred.p_true.to_numpy()
                    close(r.expected_brier, np.mean(q*(1-pp)**2+(1-q)*pp**2), (k, v, 'expected Brier'))
                else:
                    assert pd.isna(r.expected_brier), (k, v, 'historical expected Brier')
            else:
                for name in ['brier', 'mean_probability', 'expected_brier']:
                    assert pd.isna(r[name]), (k, v, 'failed metric', name)
        counts['contexts'] += 1

    for spec in specs:
        for suffix in ['cases.csv.gz', 'events.csv.gz', 'predictions.csv.gz']:
            rel = f'streams/{spec["key"]}.{suffix}'
            assert digest(original/rel) == source_hashes[rel], rel
            expected_inputs.add(str((original/rel).relative_to(ROOT)))
        cases = read(original/f'streams/{spec["key"]}.cases.csv.gz', True)
        events = read(original/f'streams/{spec["key"]}.events.csv.gz')
        old = read(original/f'streams/{spec["key"]}.predictions.csv.gz', True)
        t = cases[cases.split == 'test']
        assert old.index.equals(t.index)
        close(old.p_raw, t.p_raw); close(old.y_true, t.y_true); close(old.p_true, t.p_true)
        test = pd.DataFrame(dict(y=t.y_true, p_true=t.p_true, raw=t.p_raw), index=t.index)
        for scenario in p['censor_scenarios']:
            k = spec['key']+'__'+scenario
            frame, h = simulation_frame(cases, events, spec, scenario, p)
            support_limit = (p['late_support_range_horizons'][1]*h if scenario == 'late_support_gap'
                else p['horizon_support_range_horizons'][1]*h if scenario == 'horizon_support_gap'
                else 30*86400-3600-1)
            rec = dict(scope='simulation', scenario=scenario, **spec,
                censoring_independence=('violated_for_marginal_KM' if scenario in
                    ['risk_dependent_dropout', 'outcome_dependent_dropout'] else 'independent'),
                terminal_population_positivity=('violated_by_design' if scenario in
                    ['late_support_gap', 'horizon_support_gap'] else 'positive_by_bounded_generator_design'),
                horizon_population_positivity=('violated_by_design' if scenario == 'horizon_support_gap' else 'positive_by_design'),
                true_terminal_fraction_beyond_censor_support=float(np.mean(unsupported_terminal_mask(
                    frame.terminal_duration_true, support_limit,
                    exclusive_upper=scenario in ['late_support_gap', 'horizon_support_gap']))),
                true_terminal_fraction_beyond_sample_max_censor=float(np.mean(frame.terminal_duration_true > frame.censor_duration.max())),
                g_at_max_true_terminal=float(g_left(reverse_km(frame.time_observed, frame.terminal_observed), frame.terminal_duration_true.max())))
            check_context(k, frame, h, test, rec)
        if counts['contexts'] % 60 == 0 or pilot:
            print('Verified IPCW simulation contexts:', counts['contexts'], flush=True)
    for k, r in real.items():
        for rel in [f'scores/{k}.csv.gz', f'predictions/{k}.csv.gz']:
            assert digest(historical/rel) == real_hashes[rel], rel
            expected_inputs.add(str((historical/rel).relative_to(ROOT)))
        scores, old = read(historical/f'scores/{k}.csv.gz', True), read(historical/f'predictions/{k}.csv.gz', True)
        frame, h = historical_frame(scores, r.calibration_end, r.horizon)
        test = pd.DataFrame(dict(y=old.y, raw=old.raw), index=old.index)
        rec = dict(scope='historical_assumption_sensitivity', scenario='assumed_complete_recording',
            dataset=r.dataset, horizon=r.horizon, fold=r.fold, cutoff=r.calibration_end,
            censoring_independence='not_verified', terminal_population_positivity='not_verified',
            horizon_population_positivity='complete_recording_assumption_only')
        check_context(k, frame, h, test, rec)
        print('Verified IPCW historical context:', k, flush=True)
    inputs = json.loads((out/'input_hashes.json').read_text())
    assert set(inputs) == expected_inputs, 'Input inventory'
    for name, sha in inputs.items():
        assert digest(ROOT/name) == sha, name
    complete = dict(contexts=len(keys), simulation_contexts=len(sim), historical_contexts=len(real),
                    classifier_fits=0, calibration_map_attempts=len(sim)*7+len(real)*6)
    assert json.loads((out/'COMPLETE.json').read_text()) == complete
    assert counts['calibration_map_attempts'] == complete['calibration_map_attempts']
    allowed = expected_files | {'manifest.json', 'STARTED.json', 'COMPLETE.json', 'input_hashes.json',
        'result_hashes.json', 'verification.json'} | {'frozen_sources/'+Path(x).name for x in expected_sources}
    allowed.add('frozen_sources/'+Path(__file__).name)
    repaired_copy = out/'frozen_sources'/Path(__file__).name
    if repaired_copy.exists():
        assert digest(repaired_copy) == digest(__file__), 'Repaired auditor source changed'
    assert {str(x.relative_to(out)) for x in out.rglob('*') if x.is_file()} <= allowed, 'Unexpected output file'
    return dict(all_checks_passed=True, **counts, exact_grid_coverage=True,
                source_and_input_locks_verified=True, manifest_sha256=digest(out/'manifest.json'),
                result_hashes_sha256=digest(out/'result_hashes.json'),
                auditor_file=str(Path(__file__).relative_to(ROOT)), auditor_sha256=digest(__file__),
                frozen_scientific_sources_unchanged=True,
                scope='Independent saved-output reconstruction; historical censoring assumptions remain unverified')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.out)
    (args.out/'frozen_sources'/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    target = args.out/'verification.json'
    temporary = target.with_suffix('.tmp')
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True)+'\n')
    temporary.replace(target)
    print(json.dumps(report, indent=2), flush=True)
