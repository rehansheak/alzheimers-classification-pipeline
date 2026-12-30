"""
Big writing used to fool the model. Does measuring everyone against themselves fix it?

The speed-free model rescales people to their own tempo, but it still sees how large they write and
how hard they press. Somebody who writes large because they can't see well could be flagged for it.
This file takes those two habits out as well, and then asks which kinds of measurement deserve the
most say.

Questions, all scored on people the model was not trained on:

1. What does each version lose, and who can still fool it?
2. Do the versions still work on pairs of people who write at the same size?
3. If each kind of measurement gets its own vote, how should the votes be weighted?

Changing the size here is a simulation. The dispersion index should change with size too, but the
table does not say how, so it is left alone.

Run:  python src/own_hand.py     (about 20 minutes)
"""

import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

import handwriting as hw
import lookalikes as lk

SIZE = [f"{side}{t}" for t in lk.TASKS for side in ("max_x_extension", "max_y_extension")]
FORCE = [f"pressure_mean{t}" for t in lk.TASKS]


def own_scale(L, tempo=True, size=True, force=False):
    """Rescale each person to their own average tempo, size and pressure. L holds logs."""
    if size:
        L = L - L[SIZE].mean(axis=1).to_numpy()[:, None] * np.array([lk.size_power(c) for c in L.columns])
    if force:
        power = [{"pressure_mean": 1, "pressure_var": 2}.get(lk.kind(c), 0) for c in L.columns]
        L = L - L[FORCE].mean(axis=1).to_numpy()[:, None] * np.array(power)
    return lk.speed_free(L) if tempo else L


class OwnHand(lk.Blend):
    def __init__(self, columns=None, **scale):
        super().__init__(True, columns)
        self.scale = scale

    def _prepare(self, X):
        L = own_scale(lk.logs(X, self.floor), **self.scale)
        return L if self.columns is None else L[self.columns]


MODELS = {
    "speed-free (before)": lambda: OwnHand(size=False),
    "speed and size removed": lambda: OwnHand(),
    "speed, size and pressure removed": lambda: OwnHand(force=True),
}
TRICKS = {
    "unchanged": {},
    "50% slower": dict(slower=1.5),
    "writes 30% larger": dict(larger=1.3),
    "writes 60% larger": dict(larger=1.6),
    "writes 30% smaller": dict(larger=0.7),
    "presses 30% lighter": dict(pressure=0.7),
    "large, slow and light": dict(larger=1.3, slower=1.5, pressure=0.7),
}


def same_size_pairs(X, y, caliper=0.05):
    """Patient and healthy person whose average writing size is within 5%."""
    s = np.log(X[SIZE].where(X[SIZE] > 0)).mean(axis=1).to_numpy()
    options = sorted((abs(s[i] - s[j]), i, j) for i in np.where(y == 1)[0] for j in np.where(y == 0)[0] if abs(s[i] - s[j]) < caliper)
    used, pairs = set(), []
    for _, i, j in options:
        if i not in used and j not in used:
            used |= {i, j}
            pairs.append((int(i), int(j)))
    return pairs


def fool_it(X, y, repeats):
    P = {m: {t: np.zeros((repeats, len(y))) for t in TRICKS} for m in MODELS}
    for r, a, b in lk.folds(y, repeats):
        for name, make in MODELS.items():
            m = make().fit(X.iloc[a], y[a])
            for t, how in TRICKS.items():
                P[name][t][r, b] = m.predict_proba(lk.change(X.iloc[b], **how))[:, 1]
    return P


def logit(p):
    p = np.clip(p, .01, .99)
    return np.log(p / (1 - p))


def votes(X, y, repeats, target=0.95):
    """
    One model per kind of measurement, all of them blind to a person's overall speed, size and pressure.
    Then the votes are combined two ways: all equal, or weighted. The weights come from held-out training
    people only and can't go below zero. "Not sure" works as in lookalikes.py: the cut-off is chosen
    inside the training people, where the equal votes were right 95% of the time.
    """
    names = list(lk.FAMILIES)
    P = {k: {t: np.zeros((repeats, len(y))) for t in TRICKS} for k in ("equal votes", "weighted votes")}
    alone, weights = {n: np.zeros((repeats, len(y))) for n in names}, []
    answered = np.zeros((repeats, len(y)))
    make = {n: (lambda cols: lambda: OwnHand(cols, force=True))([c for c in X if lk.kind(c).startswith(w)]) for n, w in lk.FAMILIES.items()}
    for r, a, b in lk.folds(y, repeats):
        Xa, ya = X.iloc[a], y[a]
        inner = np.zeros((len(a), len(names)))
        for c, d in StratifiedKFold(4, shuffle=True, random_state=50 + r).split(Xa, ya):
            for j, n in enumerate(names):
                inner[d, j] = make[n]().fit(Xa.iloc[c], ya[c]).predict_proba(Xa.iloc[d])[:, 1]
        w = np.maximum(LogisticRegression(C=0.05).fit(logit(inner), ya).coef_[0], 0)
        weights.append(w / w.sum())
        fitted = [make[n]().fit(Xa, ya) for n in names]
        for t, how in TRICKS.items():
            test = np.column_stack([m.predict_proba(lk.change(X.iloc[b], **how))[:, 1] for m in fitted])
            P["equal votes"][t][r, b] = test.mean(1)
            P["weighted votes"][t][r, b] = 1 / (1 + np.exp(-logit(test) @ weights[-1]))
            if t == "unchanged":
                for j, n in enumerate(names):
                    alone[n][r, b] = test[:, j]
        sure, ok = np.abs(inner.mean(1) - .5), (inner.mean(1) > .5) == ya
        order = np.argsort(-sure)
        good = np.where(np.cumsum(ok[order]) / np.arange(1, len(a) + 1) >= target)[0]
        cut = sure[order][good[-1]] if len(good) else np.inf
        answered[r, b] = np.abs(P["equal votes"]["unchanged"][r, b] - .5) >= cut
    W = np.array(weights)
    return P, alone, {n: {"average": float(W[:, j].mean()), "low": float(W[:, j].min()), "high": float(W[:, j].max())} for j, n in enumerate(names)}, answered


def run(repeats=10):
    X, y = hw.load()
    draws, P, pairs = hw.bootstrap(y), fool_it(X, y, repeats), same_size_pairs(X, y)
    size = np.log(X[SIZE].where(X[SIZE] > 0)).mean(axis=1)
    V, alone, w, answered = votes(X, y, repeats)
    P |= V
    right = (V["equal votes"]["unchanged"] > .5) == y
    speed = lk.matched_pairs(X, y)
    old, new = P["speed-free (before)"]["unchanged"].mean(0), V["equal votes"]["unchanged"].mean(0)
    gain = [roc_auc_score(y[i], new[i]) - roc_auc_score(y[i], old[i]) for i in draws]
    sure = [float((right[:, i] * answered[:, i]).sum() / answered[:, i].sum()) for i in draws]
    return {
        "size_alone_auc": float(max(roc_auc_score(y, size), 1 - roc_auc_score(y, size))),
        "models": {m: hw.summarize(y, P[m]["unchanged"], draws) for m in P},
        "equal_votes_minus_speed_free_auc": [float(np.mean(gain)), *map(float, np.percentile(gain, [2.5, 97.5]))],
        "same_size": {"pairs": len(pairs), **{m: lk.matched_auc(P[m]["unchanged"], pairs) for m in P}},
        "same_speed": {"pairs": len(speed), **{m: lk.matched_auc(P[m]["unchanged"], speed) for m in P}},
        "healthy_people_wrongly_flagged": {m: {t: float((P[m][t][:, y == 0] > .5).mean()) for t in TRICKS} for m in P},
        "patients_caught": {m: float((P[m]["unchanged"][:, y == 1] > .5).mean()) for m in P},
        "each_kind_alone": {k: {"auc": float(np.mean([roc_auc_score(y, q) for q in v])), "accuracy": float(((v > .5) == y).mean())} for k, v in alone.items()},
        "weights": w,
        "not_sure": {"answered": float(answered.mean()), "right_when_answered": float((right * answered).sum() / answered.sum()),
                     "low": float(np.percentile(sure, 2.5)), "high": float(np.percentile(sure, 97.5))},
        "equal_votes_accuracy_95": [float(np.percentile([right[:, i].mean() for i in draws], q)) for q in (2.5, 97.5)],
    }


if __name__ == "__main__":
    result = run()
    (hw.ROOT / "results" / "own_hand.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
