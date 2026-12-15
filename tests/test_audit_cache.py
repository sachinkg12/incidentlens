"""Regression counterexamples from the adversarial review."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_incidentlens_audit import Study
from incidentlens.evaluation.provenance import ensure_manifest


def example():
    ids = pd.Index([f"i{x:02d}" for x in range(40)])
    x = np.tile(np.arange(10), 4).astype(float)
    feats = pd.DataFrame({"elapsed_hours": x}, index=ids)
    y = pd.Series(x >= 5, index=ids).astype(int)
    status = pd.DataFrame({"decision_at": pd.Timestamp("2020-01-01")}, index=ids)
    cfg = {"features": {"high_cardinality_columns": [], "rare_level_min_count": 1}}
    return feats, y, ids[:30], ids[30:], cfg, status


def fit(out, data, bootstrap=5):
    study = Study(out, bootstrap)
    study.fit("toy", "main", "long", 75, "prethreshold", 1, "elapsed", "lr", *data)
    return study


def test_changed_training_feature_rejects_cache_and_preserves_predictions(tmp_path):
    data = example()
    first = fit(tmp_path / "run", data)
    prediction = next(first.pred.glob("*.csv.gz"))
    before = prediction.read_bytes()
    changed = data[0].copy()
    changed.loc[data[2], "elapsed_hours"] *= -1
    with pytest.raises(ValueError, match="Incompatible cached inputs"):
        fit(tmp_path / "run", (changed, *data[1:]))
    assert prediction.read_bytes() == before


@pytest.mark.parametrize("change", ["train_labels", "test_labels", "partition", "config", "bootstrap"])
def test_other_experiment_changes_reject_cached_predictions(tmp_path, change):
    feats, y, train, test, cfg, status = example()
    fit(tmp_path, (feats, y, train, test, cfg, status))
    bootstrap = 5
    if change == "train_labels":
        y = y.copy(); y.loc[train] = 1 - y.loc[train]
    if change == "test_labels":
        y = y.copy(); y.loc[test] = 1 - y.loc[test]
    if change == "partition":
        train = train[:-1]
    if change == "config":
        cfg = {"features": {"high_cardinality_columns": [], "rare_level_min_count": 2}}
    if change == "bootstrap":
        bootstrap = 7
    with pytest.raises(ValueError, match="Incompatible cached inputs"):
        fit(tmp_path, (feats, y, train, test, cfg, status), bootstrap)


def test_compatible_resume_agrees_and_does_not_refit(tmp_path, monkeypatch):
    data = example()
    a = fit(tmp_path, data)
    import sklearn.pipeline
    monkeypatch.setattr(sklearn.pipeline.Pipeline, "fit", lambda *a, **kw: pytest.fail("Cache should not refit"))
    b = fit(tmp_path, data)
    assert a.rows == b.rows


def test_tampered_prediction_is_rejected(tmp_path):
    first = fit(tmp_path, example())
    prediction = next(first.pred.glob("*.csv.gz"))
    prediction.write_bytes(prediction.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="integrity failure"):
        fit(tmp_path, example())


def test_changed_model_hyperparameter_rejects_cache(tmp_path, monkeypatch):
    import run_incidentlens_audit as runner
    fit(tmp_path, example())
    factory = runner.make_model
    def changed(name, seed):
        return factory(name, seed).set_params(logisticregression__C=.2)
    monkeypatch.setattr(runner, "make_model", changed)
    with pytest.raises(ValueError, match="Incompatible cached inputs"):
        fit(tmp_path, example())


def test_changed_runtime_version_rejects_cache(tmp_path, monkeypatch):
    import run_incidentlens_audit as runner
    fit(tmp_path, example())
    signature = runner.runtime_signature()
    signature["versions"] = {**signature["versions"], "sklearn": "different"}
    monkeypatch.setattr(runner, "runtime_signature", lambda: signature)
    with pytest.raises(ValueError, match="Incompatible cached inputs"):
        fit(tmp_path, example())


def test_incompatible_run_does_not_rewrite_manifest(tmp_path):
    original = {"protocol": "v2", "bootstrap_samples": 5}
    ensure_manifest(tmp_path, original)
    content = (tmp_path / "manifest.json").read_bytes()
    ensure_manifest(tmp_path, original)
    with pytest.raises(ValueError, match="Incompatible run manifest"):
        ensure_manifest(tmp_path, {**original, "bootstrap_samples": 10})
    assert (tmp_path / "manifest.json").read_bytes() == content
    assert not (tmp_path / "RUNNING.csv").exists()


def test_unversioned_outputs_are_not_adopted(tmp_path):
    (tmp_path / "metrics.csv").write_text("old results")
    with pytest.raises(ValueError, match="without a compatible manifest"):
        ensure_manifest(tmp_path, {"protocol": "v2"})
    assert not (tmp_path / "manifest.json").exists()
