"""Out-of-fold (OOF) smoothed target encoding for high-cardinality categoricals.

Encodes each level with the historical positive-rate of the target for that level:
  encoded = (n*level_mean + m*global_mean) / (n + m)      # m = smoothing

Leakage control:
  - TRAIN rows get OOF values (fold i encoded from the OTHER folds) so a row never
    sees its own label -> no target leakage / over-fit.
  - VAL/TEST use the mapping fit on ALL of train.
  - Unseen levels fall back to the train global mean.
This is target-specific, so it is fit inside the per-target loop.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

NAN = "__nan__"


def _smoothed_map(cat: pd.Series, y: np.ndarray, m: float, global_mean: float) -> dict:
    df = pd.DataFrame({"c": cat.to_numpy(), "y": y})
    agg = df.groupby("c")["y"].agg(["mean", "count"])
    enc = (agg["count"] * agg["mean"] + m * global_mean) / (agg["count"] + m)
    return enc.to_dict()


class OOFTargetEncoder:
    def __init__(self, columns, n_folds: int = 5, smoothing: float = 20.0, seed: int = 42):
        self.columns = list(columns)
        self.n_folds = n_folds
        self.m = smoothing
        self.seed = seed
        self.maps_: dict[str, dict] = {}
        self.global_mean_: float = 0.5
        self.names_ = [f"{c}__te" for c in self.columns]

    def _col(self, df: pd.DataFrame, c: str) -> pd.Series:
        s = df[c] if c in df.columns else pd.Series(index=df.index, dtype="object")
        return s.fillna(NAN).astype(str)

    def fit_transform_train(self, df: pd.DataFrame, y) -> np.ndarray:
        y = np.asarray(y, dtype=float)
        self.global_mean_ = float(y.mean())
        out = np.empty((len(df), len(self.columns)), dtype=float)

        can_stratify = len(np.unique(y)) > 1
        skf = StratifiedKFold(self.n_folds, shuffle=True, random_state=self.seed)
        splits = list(skf.split(df, y)) if can_stratify else [(np.arange(len(df)), np.arange(len(df)))]

        for j, c in enumerate(self.columns):
            col = self._col(df, c).to_numpy()
            filled = np.full(len(df), self.global_mean_)
            for tr_idx, oof_idx in splits:
                m = _smoothed_map(pd.Series(col[tr_idx]), y[tr_idx], self.m, self.global_mean_)
                filled[oof_idx] = [m.get(v, self.global_mean_) for v in col[oof_idx]]
            out[:, j] = filled
            # full-train mapping for val/test
            self.maps_[c] = _smoothed_map(self._col(df, c), y, self.m, self.global_mean_)
        return out

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        out = np.empty((len(df), len(self.columns)), dtype=float)
        for j, c in enumerate(self.columns):
            col = self._col(df, c)
            out[:, j] = col.map(self.maps_.get(c, {})).fillna(self.global_mean_).to_numpy()
        return out
