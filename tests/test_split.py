"""Incident-level split: disjoint partitions; temporal ordering has no look-ahead."""
from __future__ import annotations

import pandas as pd

from incidentlens.labels.difficulty import build_incident_facts, derive_labels
from incidentlens.split import split_incidents


def test_partitions_are_disjoint_and_cover_all(synthetic_raw, base_config):
    facts = build_incident_facts(synthetic_raw)
    sp = split_incidents(facts, base_config)
    tr, va, te = set(sp.train), set(sp.val), set(sp.test)
    assert tr & va == set() and tr & te == set() and va & te == set()
    assert tr | va | te == set(facts.index)


def test_temporal_split_has_no_lookahead(synthetic_raw, base_config):
    facts = build_incident_facts(synthetic_raw)
    sp = split_incidents(facts, base_config)
    assert sp.strategy == "temporal"
    train_max = facts.loc[sp.train, "opened_at"].max()
    test_min = facts.loc[sp.test, "opened_at"].min()
    assert train_max <= test_min  # every test incident opened at/after all training ones


def test_temporal_split_sizes_are_approximately_configured(synthetic_raw, base_config):
    facts = build_incident_facts(synthetic_raw)
    n = len(facts)
    sp = split_incidents(facts, base_config)
    assert len(sp.train) == round(n * 0.70)
    assert len(sp.train) + len(sp.val) + len(sp.test) == n


def test_stratified_split_is_disjoint(synthetic_raw, base_config):
    cfg = {**base_config, "split": {**base_config["split"], "strategy": "stratified"}}
    facts = build_incident_facts(synthetic_raw)
    strat = derive_labels(facts, facts.index, cfg).labels["difficult_incident"]
    sp = split_incidents(facts, cfg, strat=strat)
    tr, va, te = set(sp.train), set(sp.val), set(sp.test)
    assert tr & va == set() and tr & te == set() and va & te == set()
    assert tr | va | te == set(facts.index)
