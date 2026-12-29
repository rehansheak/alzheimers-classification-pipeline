import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import handwriting as hw
import lookalikes as lk


def test_speed_free_numbers_do_not_move_when_someone_slows_down():
    X, _ = hw.load()
    X = X.loc[(X[[c for c in X if lk.kind(c) != "disp_index"]] > 0).all(axis=1)]
    floor = X.min()
    a, b = (lk.speed_free(lk.logs(v, floor)) for v in (X, lk.change(X, slower=1.7)))
    assert np.abs(a - b).to_numpy().max() < 1e-9


def test_tempo_powers():
    assert [lk.tempo_power(c) for c in ("total_time1", "mean_speed_on_paper2", "mean_acc_in_air3", "mean_jerk_on_paper4", "pressure_mean5", "max_x_extension6", "num_of_pendown7")] == [1, -1, -2, -3, 0, 0, 0]


def test_families_cover_every_column_once():
    X, _ = hw.load()
    hits = [sum(lk.kind(c).startswith(w) for w in lk.FAMILIES.values()) for c in X]
    assert hits == [1] * 450


def test_matched_pairs_write_at_the_same_speed_and_are_used_once():
    X, y = hw.load()
    pairs = lk.matched_pairs(X, y)
    people = [i for p in pairs for i in p]
    t = np.exp(hw.stopwatch(X)["mean_log_time"].to_numpy())
    assert len(pairs) >= 25 and len(people) == len(set(people))
    assert all(y[i] == 1 and y[j] == 0 and abs(t[i] / t[j] - 1) < 0.06 for i, j in pairs)


def test_speed_free_model_beats_the_stopwatch_and_ignores_slow_healthy_writers():
    X, y = hw.load()
    r, a, b = next(lk.folds(y, 1))
    m = lk.Blend(True).fit(X.iloc[a], y[a])
    p, slow = (m.predict_proba(v)[:, 1] for v in (X.iloc[b], lk.change(X.iloc[b], slower=1.5)))
    filled = (X.iloc[b] > 0).all(axis=1).to_numpy()
    assert np.allclose(p[filled], slow[filled]) and roc_auc_score(y[b], p) > 0.85


def test_proof_numbers():
    r = lk.proof_needed()
    assert r["1000"]["correct_needed"] == 964 and r["174"]["correct_needed"] == 171
