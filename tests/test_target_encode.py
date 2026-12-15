"""OOF target encoding must not leak a row's own label and must fall back safely."""
from __future__ import annotations

import numpy as np
import pandas as pd

from incidentlens.features.target_encode import OOFTargetEncoder


def _data(n=200, seed=0):
    rng = np.random.default_rng(seed)
    # 'g' is predictive: group A ~ 80% positive, B ~ 20%.
    g = rng.choice(["A", "B"], size=n)
    y = np.where(g == "A", rng.random(n) < 0.8, rng.random(n) < 0.2).astype(int)
    return pd.DataFrame({"g": g}), y


def test_oof_does_not_perfectly_recover_a_leaky_column():
    # A column equal to the label would give AUC=1 under naive encoding; OOF must not.
    n = 200
    rng = np.random.default_rng(1)
    y = (rng.random(n) < 0.5).astype(int)
    df = pd.DataFrame({"leak": [f"lvl_{i}" for i in range(n)]})  # unique level per row
    enc = OOFTargetEncoder(["leak"], smoothing=0.0)
    tr = enc.fit_transform_train(df, y)
    # Each level appears once; OOF means that row's own label is excluded -> encoding is the
    # global mean, carrying no per-row label info.
    assert np.allclose(tr[:, 0], y.mean())


def test_transform_uses_train_mapping_and_unseen_fallback():
    df, y = _data()
    enc = OOFTargetEncoder(["g"], smoothing=5.0, seed=0)
    enc.fit_transform_train(df, y)
    out = enc.transform(pd.DataFrame({"g": ["A", "B", "Z"]}))  # Z unseen
    assert out[0, 0] > out[1, 0]                       # A encodes higher than B
    assert np.isclose(out[2, 0], enc.global_mean_)     # unseen -> global mean


def test_deterministic_with_seed():
    df, y = _data()
    a = OOFTargetEncoder(["g"], seed=42).fit_transform_train(df, y)
    b = OOFTargetEncoder(["g"], seed=42).fit_transform_train(df, y)
    assert np.array_equal(a, b)


def test_encoding_is_predictive_out_of_sample():
    df, y = _data(n=400)
    enc = OOFTargetEncoder(["g"], smoothing=5.0)
    enc.fit_transform_train(df, y)
    enc_vals = enc.transform(df)[:, 0]
    # higher encoding should align with higher label rate (two groups -> two distinct values)
    vals = np.unique(enc_vals)
    hi = y[enc_vals == vals.max()].mean()
    lo = y[enc_vals == vals.min()].mean()
    assert hi > lo
