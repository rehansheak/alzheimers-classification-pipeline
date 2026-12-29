"""
Does the model see Alzheimer's, or just slow writing?

Plenty of healthy people write slowly: older people, tired people, people with sore hands
or poor eyesight. This file builds a model that cannot see how fast someone writes, then
tries to fool it.

The idea. If someone does the same movements 1.5 times slower, physics fixes what happens
to every measurement: times grow 1.5x, speeds shrink 1.5x, accelerations 1.5^2, jerks
1.5^3, while sizes, pressure and pen lifts stay the same. So each person can be rescaled to
their own average tempo. What is left is the pattern: which tasks cost this person extra
time, how big they write, how hard they press, how smooth the pen is for its speed.

Questions, all scored on people the model was not trained on (5 folds, 10 repeats):

1. How good is the speed-free model next to the stopwatch and the full model?
2. Among people who write at the same speed, which models still work?
3. Which kinds of measurement carry the signal: time, size and shape, pressure, ...?
4. If a healthy person's data is changed to look slow, small or faint, who raises a false alarm?
5. If the model may answer "not sure", can it reach 95% on the people it does answer?
6. How many of the 25 tasks are needed?
7. How many people would it take to prove 95%?

Question 4 uses simulated changes to real healthy people. They are not patients with other
diseases.

Run:  python src/lookalikes.py     (about 10 minutes)
"""

import json
import math
import re

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import handwriting as hw

TASKS = list(hw.TASKS)
kind = lambda column: re.sub(r"\d+$", "", column)
task = lambda column: int(re.search(r"\d+$", column).group())

FAMILIES = {
    "time": ("air_time", "paper_time", "total_time"),
    "speed and smoothness": ("mean_speed", "mean_acc", "mean_jerk"),
    "tremor": ("gmrt", "mean_gmrt"),
    "size and shape": ("max_x_extension", "max_y_extension", "disp_index"),
    "pressure": ("pressure",),
    "pen lifts": ("num_of_pendown",),
}


def tempo_power(column):
    """How a measurement changes when the same movement is done s times slower: it is multiplied by s ** power."""
    k = kind(column)
    if k.endswith("time"):
        return 1
    if "jerk" in k:
        return -3
    if "acc" in k:
        return -2
    return -1 if "speed" in k or "gmrt" in k else 0


def size_power(column):
    """The same for writing everything g times larger in the same time."""
    k = kind(column)
    return 1 if any(w in k for w in ("speed", "acc", "jerk", "gmrt", "extension")) else 0


def change(X, slower=1.0, larger=1.0, pressure=1.0):
    """The same people, writing slower, larger or harder."""
    f = [slower ** tempo_power(c) * larger ** size_power(c) * (pressure if kind(c) == "pressure_mean" else pressure**2 if kind(c) == "pressure_var" else 1)
         for c in X.columns]
    return X * np.array(f)


def logs(X, floor):
    """Logs, with the few zeros (tasks where the pen never touched) set to the smallest value in the training data."""
    return np.log(X.where(X > 0).fillna(floor))


def speed_free(L):
    """Rescale everyone to their own tempo: the mean log time over the 25 tasks."""
    own = L[[f"total_time{i}" for i in TASKS]].mean(axis=1).to_numpy()[:, None]
    return L - own * np.array([tempo_power(c) for c in L.columns])


def svm():
    """A support vector machine whose scores are turned into probabilities by 5-fold calibration."""
    return make_pipeline(StandardScaler(), CalibratedClassifierCV(SVC(C=1.0), ensemble=False, cv=5))


class Blend:
    """Average of three simple models with fixed settings. No tuning on this data beyond a first look."""

    def __init__(self, free, columns=None):
        self.free, self.columns = free, columns

    def _prepare(self, X):
        L = logs(X, self.floor)
        L = speed_free(L) if self.free else L
        return L if self.columns is None else L[self.columns]

    def fit(self, X, y):
        self.floor = X.where(X > 0).min()
        Z = self._prepare(X)
        self.models = [ExtraTreesClassifier(300, min_samples_leaf=2, n_jobs=-1, random_state=0),
                       svm(),
                       make_pipeline(StandardScaler(), LogisticRegression(C=0.003, max_iter=5000))]
        for m in self.models:
            m.fit(Z, y)
        return self

    def predict_proba(self, X):
        Z = self._prepare(X)
        return np.mean([m.predict_proba(Z) for m in self.models], axis=0)


class Stopwatch:
    def fit(self, X, y):
        self.m = hw.logistic(1.0)().fit(hw.stopwatch(X), y)
        return self

    def predict_proba(self, X):
        return self.m.predict_proba(hw.stopwatch(X))


MODELS = {"stopwatch": Stopwatch, "all measurements": lambda: Blend(False), "speed-free": lambda: Blend(True)}

PRETENDERS = {
    "unchanged": {},
    "25% slower": dict(slower=1.25),
    "50% slower": dict(slower=1.5),
    "twice as slow": dict(slower=2.0),
    "older writer (25% slower, 15% fainter)": dict(slower=1.25, pressure=0.85),
    "Parkinson-like (30% slower, 20% smaller)": dict(slower=1.3, larger=0.8),
    "writes 30% larger": dict(larger=1.3),
    "presses 30% lighter": dict(pressure=0.7),
}


def folds(y, repeats, seed=0):
    for r in range(repeats):
        for a, b in StratifiedKFold(5, shuffle=True, random_state=seed + r).split(y, y):
            yield r, a, b


def score_all(X, y, repeats=10):
    """Held-out probabilities for every model, for the real data and for every pretender version of the test people."""
    out = {m: {p: np.zeros((repeats, len(y))) for p in PRETENDERS} for m in MODELS}
    for r, a, b in folds(y, repeats):
        for name, make in MODELS.items():
            m = make().fit(X.iloc[a], y[a])
            for p, how in PRETENDERS.items():
                out[name][p][r, b] = m.predict_proba(change(X.iloc[b], **how))[:, 1]
    return out


def matched_pairs(X, y, caliper=0.05):
    """Pair each patient with a healthy person whose average time is within 5%. Greedy, closest first, nobody used twice."""
    t = hw.stopwatch(X)["mean_log_time"].to_numpy()
    options = sorted((abs(t[i] - t[j]), i, j) for i in np.where(y == 1)[0] for j in np.where(y == 0)[0] if abs(t[i] - t[j]) < caliper)
    used, pairs = set(), []
    for _, i, j in options:
        if i not in used and j not in used:
            used |= {i, j}
            pairs.append((int(i), int(j)))
    return pairs


def matched_auc(P, pairs, seed=0):
    """AUC inside the speed-matched group, with a 95% interval from resampling pairs."""
    p, k = P.mean(0), np.array(pairs)
    auc = lambda q: roc_auc_score([1] * len(q) + [0] * len(q), np.r_[p[q[:, 0]], p[q[:, 1]]])
    rng = np.random.default_rng(seed)
    lo, hi = np.percentile([auc(k[rng.integers(0, len(k), len(k))]) for _ in range(2000)], [2.5, 97.5])
    return {"auc": float(auc(k)), "low": float(lo), "high": float(hi)}


def by_family(X, y, repeats=5):
    out = {}
    for name, words in FAMILIES.items():
        columns = [c for c in X if kind(c).startswith(words)]
        out[name] = {"columns": len(columns)}
        for label, free in (("raw", False), ("speed_free", True)):
            P = hw.cross_validate(X, y, lambda: Blend(free, columns), repeats)
            out[name][label + "_auc"] = float(np.mean([roc_auc_score(y, q) for q in P]))
    return out


def not_sure(X, y, target=0.95, repeats=10):
    """
    Let the model stay silent. Inside each training set, find the smallest confidence at which
    held-out training people are classified at least `target` correctly, then use it on the test people.
    """
    right, answered, truth = (np.zeros((repeats, len(y))) for _ in range(3))
    for r, a, b in folds(y, repeats):
        Xa, ya = X.iloc[a], y[a]
        inner = np.zeros(len(a))
        for c, d in StratifiedKFold(5, shuffle=True, random_state=100 + r).split(Xa, ya):
            inner[d] = Blend(True).fit(Xa.iloc[c], ya[c]).predict_proba(Xa.iloc[d])[:, 1]
        sure, ok = np.abs(inner - 0.5), (inner > 0.5) == ya
        order = np.argsort(-sure)
        running = np.cumsum(ok[order]) / np.arange(1, len(a) + 1)
        good = np.where(running >= target)[0]
        cut = sure[order][good[-1]] if len(good) else np.inf
        p = Blend(True).fit(Xa, ya).predict_proba(X.iloc[b])[:, 1]
        answered[r, b] = np.abs(p - 0.5) >= cut
        right[r, b] = (p > 0.5) == y[b]
    share = answered.mean()
    accuracy = (right * answered).sum() / answered.sum()
    rng, n, boot = np.random.default_rng(0), len(y), []
    for _ in range(2000):
        i = rng.integers(0, n, n)
        boot.append((right[:, i] * answered[:, i]).sum() / answered[:, i].sum())
    return {"answered": float(share), "accuracy_when_answered": float(accuracy), "low": float(np.percentile(boot, 2.5)), "high": float(np.percentile(boot, 97.5)),
            "accuracy_if_forced_to_answer_everyone": float(right.mean())}


def fewer_tasks(X, y, sizes=(1, 3, 5, 10), repeats=3):
    """Rank tasks inside each training set by how well each works alone, then keep the best few."""
    P, picked = {k: np.zeros((repeats, len(y))) for k in sizes}, {k: [] for k in sizes}
    for r, a, b in folds(y, repeats):
        floor = X.iloc[a].where(X.iloc[a] > 0).min()
        L = logs(X, floor)
        scores = {}
        for t in TASKS:
            Z, p = L[[c for c in X if task(c) == t]], np.zeros(len(a))
            for c, d in StratifiedKFold(3, shuffle=True, random_state=r).split(a, y[a]):
                p[d] = svm().fit(Z.iloc[a[c]], y[a[c]]).predict_proba(Z.iloc[a[d]])[:, 1]
            scores[t] = roc_auc_score(y[a], p)
        best = sorted(TASKS, key=lambda t: -scores[t])
        for k in sizes:
            Z = L[[c for c in X if task(c) in best[:k]]]
            picked[k] += best[:k]
            P[k][r, b] = svm().fit(Z.iloc[a], y[a]).predict_proba(Z.iloc[b])[:, 1]
    common = lambda v: [[int(t), round(v.count(t) / (5 * repeats), 2)] for t in sorted(set(v), key=lambda t: -v.count(t))[:6]]
    return {str(k): {"auc": float(np.mean([roc_auc_score(y, q) for q in P[k]])), "accuracy": float(((P[k] > 0.5) == y).mean()),
                     "most_picked_tasks_and_share_of_folds": common(picked[k])} for k in sizes}


def wilson_low(right, n, z=1.96):
    p = right / n
    return (p + z * z / (2 * n) - z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n)


def proof_needed(target=0.95):
    """Correct answers needed before the 95% interval lies wholly above the target."""
    out = {}
    for n in (174, 1000):
        k = next(k for k in range(n + 1) if wilson_low(k, n) > target)
        out[str(n)] = {"correct_needed": k, "share": k / n}
    # What a 95% sensitive, 95% specific test means where 1 person in 9 over 65 has Alzheimer's, and where 1 in 50 does
    for label, share in (("1 in 9", 1 / 9), ("1 in 50", 1 / 50)):
        out[f"alarms that are right when {label} is ill"] = 0.95 * share / (0.95 * share + 0.05 * (1 - share))
    return out


def run(repeats=10):
    X, y = hw.load()
    draws, S = hw.bootstrap(y), score_all(X, y, repeats)
    pairs = matched_pairs(X, y)
    out = {"models": {m: hw.summarize(y, S[m]["unchanged"], draws) for m in MODELS}}
    a, b = S["speed-free"]["unchanged"].mean(0), S["stopwatch"]["unchanged"].mean(0)
    gap = [roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b[i]) for i in draws]
    out["speed_free_minus_stopwatch_auc"] = [float(np.mean(gap)), *map(float, np.percentile(gap, [2.5, 97.5]))]
    out["same_speed"] = {"pairs": len(pairs), **{m: matched_auc(S[m]["unchanged"], pairs) for m in MODELS}}
    out["false_alarms_among_85_healthy"] = {m: {p: float((S[m][p][:, y == 0] > 0.5).mean()) for p in PRETENDERS} for m in MODELS}
    out["families"] = by_family(X, y)
    out["not_sure"] = not_sure(X, y, repeats=repeats)
    out["fewer_tasks"] = fewer_tasks(X, y)
    out["proof"] = proof_needed()
    return out


def plot(r, path=hw.ROOT / "results" / "lookalikes.png"):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.titlesize": 10.5, "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
    look = {"stopwatch": ("#a63d2f", "D"), "all measurements": ("#6b6b6b", "s"), "speed-free": ("#1f5f8b", "o")}
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.4, 4.3), layout="constrained", width_ratios=[1, 1.2])
    for i, m in enumerate(look):
        color, mark = look[m]
        for dy, v, fill in ((0.13, r["models"][m], color), (-0.13, r["same_speed"][m], "white")):
            lo, hi = v.get("auc_low", v.get("low")), v.get("auc_high", v.get("high"))
            a.plot([lo, hi], [i + dy] * 2, color=color, lw=1.8, zorder=1)
            a.plot(v["auc"], i + dy, mark, color=color, mfc=fill, mew=1.6, ms=7)
    a.plot([0.5, 0.5], [-0.5, 2.45], color="#999999", lw=1, ls=":")
    a.set_yticks(range(3), ["stopwatch\nalone", "all 450\nmeasurements", "speed-free\nmodel"])
    a.set(xlim=(0.4, 1.01), ylim=(-0.5, 3.1), xlabel="AUC with 95% interval (0.5 = guessing)", title="Can it still tell when speed is equal?")
    a.plot([], [], "o", color="#333333", label="everyone")
    a.plot([], [], "o", color="#333333", mfc="white", mew=1.6, label=f"{r['same_speed']['pairs']} pairs writing at the same speed")
    a.legend(loc="upper left", fontsize=9, borderaxespad=0)
    names = list(PRETENDERS)[::-1]
    for m, (color, mark) in look.items():
        v = r["false_alarms_among_85_healthy"][m]
        b.plot([100 * v[n] for n in names], range(len(names)), mark, color=color, ms=7, label=m)
    b.set_yticks(range(len(names)), [n.replace(" (", "\n(") for n in names])
    b.grid(axis="y", color="#e6e2da", lw=0.8)
    b.set_axisbelow(True)
    b.set(xlim=(-3, 103), ylim=(-0.5, len(names) + 0.4), xlabel="Healthy people wrongly flagged (%)", title="Healthy people, digitally changed")
    b.legend(loc="upper left", ncols=3, fontsize=9, columnspacing=1.0, handletextpad=0.2, borderaxespad=0)
    fig.savefig(path, dpi=200)
    return fig


if __name__ == "__main__":
    result = run()
    (hw.ROOT / "results" / "lookalikes.json").write_text(json.dumps(result, indent=2) + "\n")
    plot(result)
    print(json.dumps(result, indent=2))
