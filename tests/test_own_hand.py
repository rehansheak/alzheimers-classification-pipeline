"""The own-hand model must not react to a person's habits, and its results file must match the pages."""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import handwriting as hw  # noqa: E402
import lookalikes as lk  # noqa: E402
import own_hand as oh  # noqa: E402


def test_size_speed_and_pressure_habits_cannot_change_the_answer():
    X, y = hw.load()
    r, a, b = next(lk.folds(y, 1))
    m = oh.OwnHand(force=True).fit(X.iloc[a], y[a])
    test = X.iloc[b][(X.iloc[b] > 0).all(axis=1)]
    before = m.predict_proba(test)[:, 1]
    for how in (dict(slower=1.5), dict(larger=1.6), dict(pressure=0.7), dict(larger=1.3, slower=1.5, pressure=0.7)):
        assert np.allclose(before, m.predict_proba(lk.change(test, **how))[:, 1], atol=1e-6), how


def test_same_size_pairs_are_close_and_used_once():
    X, y = hw.load()
    pairs = oh.same_size_pairs(X, y)
    s = np.log(X[oh.SIZE].where(X[oh.SIZE] > 0)).mean(axis=1).to_numpy()
    people = [i for p in pairs for i in p]
    assert len(pairs) == 63 and len(people) == len(set(people))
    assert all(y[i] == 1 and y[j] == 0 and abs(s[i] - s[j]) < 0.05 for i, j in pairs)


def test_results_file_matches_the_pages():
    r = json.loads((ROOT / "results" / "own_hand.json").read_text())
    vote, old = r["models"]["equal votes"], r["models"]["speed-free (before)"]
    assert vote["auc"] > old["auc"] and round(vote["accuracy"], 2) == 0.90
    assert r["healthy_people_wrongly_flagged"]["equal votes"]["writes 30% larger"] < 0.08
    assert 0.95 < r["not_sure"]["right_when_answered"] < 0.96 and r["not_sure"]["low"] < 0.95
