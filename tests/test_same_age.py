import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import same_age as sa


def loops(shake=0.0, squash=0.0, turns=4):
    """Four loops that drift apart slowly, with an optional fast shake (% of the radius) and an oval shape."""
    t = np.linspace(0, 2 * np.pi * turns, 6000)
    r = 130 * (1 + 0.04 * np.sin(t / turns) + squash * np.cos(2 * t) + shake / 100 * np.sqrt(2) * np.sin(27 * t))
    return sa.draw(149 + r * np.cos(t), 149 + r * np.sin(t))


def test_everyone_healthy_is_listed_once():
    rows = sa.healthy_rows()
    assert sorted(rows) == list(range(1, sa.HEALTHY + 1))
    assert list(rows[-2:]) == [1, 53]


def test_smooth_loops_do_not_count_as_shaky():
    assert sa.fine_wobble(loops()) < 0.12


def test_more_shake_gives_a_higher_score():
    scores = [sa.fine_wobble(loops(s)) for s in (0, 0.5, 1.0)]
    assert scores[0] < scores[1] < scores[2]


def test_an_oval_strays_but_does_not_shake():
    assert sa.broad_wobble(loops(squash=0.05)) > sa.broad_wobble(loops()) + 1
    assert sa.fine_wobble(loops(squash=0.05)) < 0.2


def test_pairs_are_close_in_age_and_use_nobody_twice():
    rng = np.random.default_rng(0)
    y, age = np.r_[np.ones(40, int), np.zeros(40, int)], rng.integers(50, 85, 80).astype(float)
    pairs = sa.pair_up(y, [age], [2])
    assert len(pairs) > 10
    assert np.all(abs(age[pairs[:, 0]] - age[pairs[:, 1]]) <= 2)
    assert len(set(pairs.ravel())) == pairs.size
    assert np.all(y[pairs[:, 0]] == 1) and np.all(y[pairs[:, 1]] == 0)
