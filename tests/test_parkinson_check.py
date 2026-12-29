import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import parkinson_check as pk


@pytest.fixture(scope="module")
def spirals():
    return pk.read_spirals()


def ideal(noise=0.0, ms=7, stretch=1.0, slower=1.0):
    """A perfect three-turn spiral in the file's own format."""
    t = np.arange(0, 20 * slower, ms / 1000)
    a = np.linspace(0.3, 6 * np.pi, len(t))
    r = 57 * a / (2 * np.pi) + noise * np.sin(40 * a)
    return np.c_[stretch * r * np.cos(a) + 300, r * np.sin(a) + 300, 0 * t, 500 + 0 * t, 0 * t, 1000 * t, 0 * t]


def test_file_is_the_one_described_and_has_the_right_people(spirals):
    digest = hashlib.sha256(pk.SPIRALS.read_bytes()).hexdigest()
    assert digest in (pk.hw.ROOT / "data" / "PARKINSON_SOURCE.md").read_text()
    groups = [g for _, g, _ in spirals]
    assert [groups.count(g) for g in pk.FOLDERS.values()] == [15, 25, 36]


def test_tablet_clock_almost_gives_the_answer_away(spirals):
    clock = {n: np.median(np.diff(q[:, 5])) for n, g, q in spirals if g != "Parkinson's, folder 2"}
    assert sum((ms == 9) == n.startswith("P_") for n, ms in clock.items()) == 39


def test_measurements_ignore_clock_rate_and_screen_stretch():
    a, b, c = (pk.measure(ideal(2, **k)) for k in ({}, {"ms": 9}, {"stretch": 1.8}))
    for k in ("time", "speed", "uneven speed", "wobble"):
        assert b[k] == pytest.approx(a[k], rel=0.03) and c[k] == pytest.approx(a[k], rel=0.03)


def test_wobble_sees_shaky_lines_and_not_slow_ones():
    clean, shaky, slow = (pk.measure(ideal(*v))["wobble"] for v in ((0,), (4,), (0, 7, 1.0, 2.0)))
    assert clean < 0.03 < shaky and slow == pytest.approx(clean, abs=0.01)
