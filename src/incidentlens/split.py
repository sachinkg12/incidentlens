"""Incident-level train/val/test split. No incident may appear in two splits.

- temporal (primary): order incidents by opened_at; earliest -> train, latest -> test.
  Mimics deployment and removes look-ahead leakage.
- stratified (sensitivity): random split stratified by a provided label key.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


@dataclass
class Split:
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray
    strategy: str
    meta: dict


def _sizes(config: dict) -> tuple[float, float, float]:
    s = config["split"]
    return s["train_size"], s["validation_size"], s["test_size"]


def temporal_split(facts: pd.DataFrame, config: dict) -> Split:
    tr, va, te = _sizes(config)
    ordered = facts.sort_values("opened_at", kind="mergesort").index.to_numpy()
    n = len(ordered)
    i_tr = int(round(n * tr))
    i_va = int(round(n * (tr + va)))
    train, val, test = ordered[:i_tr], ordered[i_tr:i_va], ordered[i_va:]
    opened = facts["opened_at"]
    meta = {
        "train_end": str(opened.loc[train].max()) if len(train) else None,
        "val_end": str(opened.loc[val].max()) if len(val) else None,
        "test_start": str(opened.loc[test].min()) if len(test) else None,
    }
    return Split(train, val, test, "temporal", meta)


def stratified_split(facts: pd.DataFrame, strat: pd.Series, config: dict) -> Split:
    tr, va, te = _sizes(config)
    seed = config["split"]["seed"]
    ids = facts.index.to_numpy()
    y = strat.reindex(facts.index).fillna(False).to_numpy()
    train, rest = train_test_split(ids, train_size=tr, random_state=seed, stratify=y)
    rest_mask = pd.Index(rest)
    y_rest = strat.reindex(rest_mask).fillna(False).to_numpy()
    val_frac = va / (va + te)
    val, test = train_test_split(rest, train_size=val_frac, random_state=seed, stratify=y_rest)
    return Split(train, val, test, "stratified", {"seed": seed})


def split_incidents(facts: pd.DataFrame, config: dict, strat: pd.Series | None = None) -> Split:
    strategy = config["split"].get("strategy", "temporal")
    if strategy == "temporal":
        return temporal_split(facts, config)
    if strategy == "stratified":
        if strat is None:
            raise ValueError("stratified split requires a stratification label series")
        return stratified_split(facts, strat, config)
    raise ValueError(f"unknown split strategy: {strategy}")
