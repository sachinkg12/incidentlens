"""Adversarial tests for an hourly budget without future arrivals."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from evaluate_incidentlens_hourly import replay


def batch():
    times=pd.date_range('2020-01-01 01:00',periods=12,freq='h').repeat(3)
    return pd.DataFrame(dict(incident_id=[f'i{i:03}' for i in range(36)],review_at=times,
        decision_at=times-pd.Timedelta(minutes=30),target_at=times+pd.Timedelta(hours=3.5),
        score=np.linspace(0,1,36),y=np.tile([0,1,1],12)))


def test_future_arrivals_cannot_change_past_choices():
    data=batch();past=replay(data.iloc[:18],.2)
    attacked=data.copy();attacked.loc[18:,'score']=999
    full=replay(attacked,.2)
    assert past.selected.tolist()==full.selected.iloc[:18].tolist()


def test_outcome_labels_cannot_change_review_choices():
    data=batch();before=replay(data,.2)
    data.y=1-data.y;after=replay(data,.2)
    assert before.selected.equals(after.selected)


def test_fraction_cannot_spend_future_budget():
    data=replay(batch(),.1)
    seen=0;selected=0
    for _,group in data.groupby('review_at'):
        seen+=len(group);selected+=group.selected.sum()
        assert selected<=np.floor(.1*seen+1e-9)
    assert selected==3


def test_future_score_rejected():
    data=batch();data.loc[0,'decision_at']=data.loc[0,'review_at']+pd.Timedelta(minutes=1)
    with pytest.raises(AssertionError):replay(data,.1)


def test_same_inventory_equal_budget_and_input_order_invariance():
    data=batch();a=replay(data,.2)
    data.score=1-data.score;b=replay(data,.2)
    assert a.selected.sum()==b.selected.sum()
    shuffled=replay(data.sample(frac=1,random_state=1),.2)
    assert b.set_index('incident_id').selected.sort_index().equals(shuffled.set_index('incident_id').selected.sort_index())


def test_fixed_capacity_and_pending_target():
    data=batch();out=replay(data,1,'slots')
    assert out.groupby('review_at').selected.sum().eq(1).all()
    data.loc[0,'target_at']=data.loc[0,'review_at']
    with pytest.raises(AssertionError):replay(data,1,'slots')
