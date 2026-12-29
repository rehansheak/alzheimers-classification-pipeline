"""
Does Parkinson's disease leave the same marks as Alzheimer's?

Uses real recordings of people with Parkinson's tracing a spiral (UCI dataset 395) next to
DARWIN's circle-tracing tasks (4 and 5). The two studies used different tablets and
different shapes, so raw numbers cannot be compared. Instead every patient group is
compared with the healthy people from its own study, and then the two differences are
compared with each other.

1. Was the data recorded the same way for patients and healthy people? (No.)
2. Which measurements shift in Alzheimer's, and do they shift the same way in Parkinson's?
3. If a model learns Alzheimer's from circle tracing, how many Parkinson's patients does it flag?
4. What does the full 25-task speed-free model lose if it may not use pressure either?

Run:  python src/parkinson_check.py     (about 2 minutes)
"""

import io
import json
import zipfile

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import butter, filtfilt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

import handwriting as hw
import lookalikes as lk

SPIRALS = hw.ROOT / "data" / "uci_parkinson_spirals.zip"
FOLDERS = {"hw_dataset/control/": "healthy", "hw_dataset/parkinson/": "Parkinson's, folder 1", "new_dataset/parkinson/": "Parkinson's, folder 2"}
HZ = 50                    # everyone is resampled to this rate
TEMPLATE_HEIGHT = 337.0    # pixels, the height healthy people drew
TEMPLATE_SHAPE = 1.1       # width over height of a three-turn spiral: (3 + 2.5) / (2.75 + 2.25)
TURN = 57.0                # pixels between neighbouring turns of the spiral


def read_spirals():
    """The static spiral test (test 0): one table of x, y, pressure and time per person."""
    out = []
    with zipfile.ZipFile(SPIRALS) as z:
        for name in sorted(z.namelist()):
            group = next((g for f, g in FOLDERS.items() if name.startswith(f) and name.endswith(".txt")), None)
            if group:
                q = np.loadtxt(io.BytesIO(z.read(name)), delimiter=";")
                q = q[q[:, 6] == 0]
                if len(q) > 50:            # one person has no static spiral
                    out.append((name.split("/")[-1][:-4], group, q))
    return out


def even_out(q):
    """Same sampling rate, same page shape and same size for everyone, then a 10 Hz smoothing filter."""
    t = (q[:, 5] - q[0, 5]) / 1000
    keep = np.r_[True, np.diff(t) > 0] & (np.maximum.accumulate(t) == t)
    q, t = q[keep], t[keep]
    clock = np.arange(0, t[-1], 1 / HZ)
    x, y, p = (np.interp(clock, t, q[:, i]) for i in (0, 1, 3))
    x = x * TEMPLATE_SHAPE * np.ptp(y) / np.ptp(x)      # some screens stretched the spiral sideways
    scale = TEMPLATE_HEIGHT / np.ptp(y)
    b, a = butter(3, 10 / (HZ / 2))
    return clock, filtfilt(b, a, x * scale), filtfilt(b, a, y * scale), p


def wobble(x, y):
    """Typical distance from the best-fitting smooth spiral, as a share of the gap between turns."""

    def misfit(centre):
        r, angle = np.hypot(x - centre[0], y - centre[1]), np.unwrap(np.arctan2(y - centre[1], x - centre[0]))
        m = r > 15
        A = np.c_[np.ones(m.sum()), angle[m]]
        return np.sqrt(np.mean((r[m] - A @ np.linalg.lstsq(A, r[m], rcond=None)[0]) ** 2))

    grid = [(cx, cy) for cx in np.linspace(x[0] - 25, x[0] + 25, 11) for cy in np.linspace(y[0] - 25, y[0] + 25, 11)]
    return minimize(misfit, min(grid, key=misfit), method="Nelder-Mead", options={"xatol": 0.05, "fatol": 0.01}).fun / TURN


def measure(q):
    clock, x, y, p = even_out(q)
    v = np.hypot(np.gradient(x), np.gradient(y)) * HZ
    return {"time": clock[-1], "speed": v.mean(), "pressure": p.mean(), "pressure swings": p.var(),
            "uneven speed": v.std() / v.mean(), "pauses": np.mean(v < 0.2 * np.median(v)), "wobble": wobble(x, y)}


def spiral_table():
    return pd.DataFrame([dict(person=n, group=g, ms_between_points=float(np.median(np.diff(q[:, 5]))),
                              width_over_height=float(np.ptp(q[:, 0]) / np.ptp(q[:, 1])), **measure(q)) for n, g, q in read_spirals()])


SHARED = {"time": "paper_time", "speed": "mean_speed_on_paper", "pressure": "pressure_mean", "pressure swings": "pressure_var"}


def circle_table():
    """The four measurements both studies have, averaged (in logs) over DARWIN's two circle-tracing tasks."""
    X, y = hw.load()
    return pd.DataFrame({k: np.exp(np.log(X[[f"{c}4", f"{c}5"]].clip(lower=1e-6)).mean(axis=1)) for k, c in SHARED.items()}), y


def higher_in_patients(patients, healthy, n=2000):
    """Chance that a random patient has the higher value. 0.5 means no difference."""
    f = lambda a, b: roc_auc_score(np.r_[np.ones(len(a)), np.zeros(len(b))], np.r_[a, b])
    rng, a, b = np.random.default_rng(0), np.asarray(patients), np.asarray(healthy)
    lo, hi = np.percentile([f(rng.choice(a, len(a)), rng.choice(b, len(b))) for _ in range(n)], [2.5, 97.5])
    return {"value": float(f(a, b)), "low": float(lo), "high": float(hi)}


def compare(S, C, y):
    healthy = S[S.group == "healthy"]
    out = {}
    for k in list(SHARED) + ["uneven speed", "pauses", "wobble"]:
        out[k] = {g: higher_in_patients(S.loc[S.group == g, k], healthy[k]) for g in list(FOLDERS.values())[1:]}
        if k in SHARED:
            out[k]["Alzheimer's"] = higher_in_patients(C.loc[y == 1, k], C.loc[y == 0, k])
    return out


def against(values, healthy):
    """How many healthy standard deviations away, on a log scale."""
    h = np.log(healthy)
    return (np.log(values) - h.mean()) / h.std(ddof=1)


def flagged(S, C, y, columns, repeats=20):
    """
    Learn Alzheimer's against healthy from circle tracing, in units of each study's own healthy
    people, then score the spirals. Healthy spiral drawers are each judged against the other 14.
    """
    make = lambda: LogisticRegression(C=1.0)
    Z = against(C[columns], C.loc[y == 0, columns])
    m = make().fit(Z, y)
    H = S.loc[S.group == "healthy", columns].reset_index(drop=True)
    out = {}
    p = np.zeros((repeats, len(y)))
    for r in range(repeats):
        for a, b in StratifiedKFold(5, shuffle=True, random_state=r).split(C, y):
            ref = C.iloc[a][y[a] == 0][columns]
            p[r, b] = make().fit(against(C.iloc[a][columns], ref), y[a]).predict_proba(against(C.iloc[b][columns], ref))[:, 1]
    out["circle tracing, held-out AUC"] = float(np.mean([roc_auc_score(y, q) for q in p]))
    out["Alzheimer's"] = {"people": int(y.sum()), "flagged": float((p[:, y == 1] > 0.5).mean())}
    out["healthy, circles"] = {"people": int((y == 0).sum()), "flagged": float((p[:, y == 0] > 0.5).mean())}
    alone = [m.predict_proba(against(H.iloc[[i]], H.drop(i)))[0, 1] > 0.5 for i in range(len(H))]
    out["healthy, spirals"] = {"people": len(H), "flagged": float(np.mean(alone))}
    rng = np.random.default_rng(0)
    for g in list(FOLDERS.values())[1:]:
        P = S.loc[S.group == g, columns]
        share = lambda P, H: float((m.predict_proba(against(P, H))[:, 1] > 0.5).mean())
        boot = [share(P.iloc[rng.integers(0, len(P), len(P))], H.iloc[rng.integers(0, len(H), len(H))]) for _ in range(2000)]
        out[g] = {"people": len(P), "flagged": share(P, H), "low": float(np.percentile(boot, 2.5)), "high": float(np.percentile(boot, 97.5))}
    return out


def without_pressure():
    """All 25 DARWIN tasks, own-tempo scaling, with every pressure column removed."""
    X, y = hw.load()
    columns = [c for c in X if not lk.kind(c).startswith("pressure")]
    P = hw.cross_validate(X, y, lambda: lk.Blend(True, columns), 10)
    return {"columns": len(columns), **hw.summarize(y, P, hw.bootstrap(y))}


def recording_trap(S):
    first = S[S.group != "Parkinson's, folder 2"]
    slow_clock = first.ms_between_points == 9
    return {"people": len(first), "sorted_correctly_by_tablet_clock_alone": int((slow_clock == (first.group != "healthy")).sum()),
            "ms_between_points": {g: S[S.group == g].ms_between_points.value_counts().sort_index().rename(lambda v: f"{v:.0f} ms").to_dict() for g in S.group.unique()},
            "stretched_drawings": {g: int((S[S.group == g].width_over_height > 1.3).sum()) for g in S.group.unique()}}


def run():
    S, (C, y) = spiral_table(), circle_table()
    straight = S[(S.group == "healthy") | (S.width_over_height < 1.3)]
    healthy = S[S.group == "healthy"]
    return {
        "people": S.group.value_counts().to_dict(), "recording_trap": recording_trap(S),
        "medians": S.groupby("group")[list(SHARED) + ["uneven speed", "pauses", "wobble"]].median().T.to_dict(),
        "higher_in_patients": compare(S, C, y),
        "wobble_without_stretched_drawings": {g: higher_in_patients(straight.loc[straight.group == g, "wobble"], healthy.wobble) for g in list(FOLDERS.values())[1:]},
        "flagged_as_alzheimers": {"time, speed and pressure": flagged(S, C, y, list(SHARED)), "pressure only (speed-free)": flagged(S, C, y, ["pressure", "pressure swings"]),
                                  "time and speed only": flagged(S, C, y, ["time", "speed"])},
        "speed_free_model_without_pressure": without_pressure(),
    }


def plot(r, path=hw.ROOT / "results" / "parkinson_check.png"):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.titlesize": 10.5, "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
    look = {"Alzheimer's": ("#a63d2f", "D", 0.22), "Parkinson's, folder 1": ("#1f5f8b", "o", 0.0), "Parkinson's, folder 2": ("#5b8f3f", "^", -0.22)}
    names = list(r["higher_in_patients"])[::-1]
    fig, ax = plt.subplots(figsize=(7.6, 4.8), layout="constrained")
    for g, (color, mark, dy) in look.items():
        for i, n in enumerate(names):
            v = r["higher_in_patients"][n].get(g)
            if v:
                ax.plot([v["low"], v["high"]], [i + dy] * 2, color=color, lw=1.8, zorder=1)
                ax.plot(v["value"], i + dy, mark, color=color, ms=7)
        ax.plot([], [], mark, color=color, ms=7, label=g)
    ax.axvline(0.5, color="#888888", lw=1, ls=":")
    ax.set_yticks(range(len(names)), names)
    ax.set(xlim=(0, 1), ylim=(-0.5, len(names) - 0.4), xlabel="Lower in patients  ←  0.5 = no difference  →  Higher in patients",
           title="Pressure shifts the same way in both diseases. Speed does not settle it.")
    fig.legend(loc="outside lower center", ncols=3)
    fig.savefig(path, dpi=200)
    return fig


if __name__ == "__main__":
    result = run()
    (hw.ROOT / "results" / "parkinson_check.json").write_text(json.dumps(result, indent=2) + "\n")
    plot(result)
    print(json.dumps(result, indent=2))
