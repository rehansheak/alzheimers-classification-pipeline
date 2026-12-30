"""
Does any of this hold in a second group of people?

Preti and Bolognini (Milan, 2026, CC BY 4.0) recorded 210 healthy adults aged 18 to 96 and 12 people
with dementia aged 82 to 96, signing their name, writing words and writing a sentence.

1. A small model learns from DARWIN only, using the three tasks and two measurements both studies
   share on a tablet: time and average pressure. Then it scores Milan. (Both count strokes too, but the
   Milan file has no tablet stroke count for the patients' sentence, and the studies may count differently.)
   The two tablets use different units, so each study is measured against its own healthy people.
   For Milan those are the healthy people aged 55 to 74, whose average age is close to DARWIN's.
   Nobody used for that is scored.
2. Patients are compared with healthy people aged 80 and over, because the patients are very old.

Run:  python src/second_group.py     (a few seconds)
"""

import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

import handwriting as hw

SHARED = [f"{m}_{t}" for t in ("signature", "words", "sentence") for m in ("time", "pressure")]
# DARWIN tasks: 1 signature, 10 and 12 copy one word, 20 sentence from dictation
DARWIN_TASKS = {"signature": [1], "words": [10, 12], "sentence": [20]}
DARWIN_NAMES = {"time": "total_time", "pressure": "pressure_mean"}


def darwin():
    X, y = hw.load()
    out = {f"{m}_{t}": X[[f"{DARWIN_NAMES[m]}{k}" for k in ks]].replace(0, np.nan).mean(axis=1) for t, ks in DARWIN_TASKS.items() for m in DARWIN_NAMES}
    return pd.DataFrame(out)[SHARED], y


def milan():
    return pd.read_csv(hw.ROOT / "data" / "milan_handwriting.csv")


def against(L, reference):
    return ((L - L[reference].mean()) / L[reference].std()).fillna(0)


def interval(y, p, seed=0, n=4000):
    rng, a, b, out = np.random.default_rng(seed), p[y == 1], p[y == 0], []
    for _ in range(n):
        i, j = rng.choice(a, len(a)), rng.choice(b, len(b))
        out.append(roc_auc_score(np.r_[np.ones(len(i)), np.zeros(len(j))], np.r_[i, j]))
    return [float(v) for v in np.percentile(out, [2.5, 97.5])]


def run():
    X, y = darwin()
    M = milan()
    sick, age = (M.group == "dementia").to_numpy(), M.age.to_numpy()
    ruler = ~sick & (age >= 55) & (age < 75)
    A, B = against(np.log(X), y == 0), against(np.log(M[SHARED]), ruler)
    old = ~sick & (age >= 80)
    out = {"people": {"healthy": int((~sick).sum()), "dementia": int(sick.sum()), "used_as_ruler": int(ruler.sum()), "healthy_80_plus": int(old.sum()),
                      "mean_age_dementia": float(age[sick].mean()), "mean_age_healthy_80_plus": float(age[old].mean())}, "trained_on_DARWIN": {}}
    for name, cols in {"time and pressure": SHARED, "time": SHARED[0::2], "pressure": SHARED[1::2]}.items():
        m = LogisticRegression(C=0.1, max_iter=5000).fit(A[cols], y)
        p, use = m.predict_proba(B[cols])[:, 1], sick | old
        flags = {k: [int((p[g] > .5).sum()), int(g.sum())] for k, g in {
            "dementia": sick, "healthy under 40": ~sick & (age < 40), "healthy 40 to 54": ~sick & (age >= 40) & (age < 55),
            "healthy 75 to 79": ~sick & (age >= 75) & (age < 80), "healthy 80 and over": old}.items()}
        out["trained_on_DARWIN"][name] = {"auc_dementia_vs_healthy_80_plus": float(roc_auc_score(sick[use], p[use])), "interval": interval(sick[use], p[use]), "flagged": flags}
    use = sick | old
    out["each_measurement_dementia_vs_healthy_80_plus"] = {c: float(roc_auc_score(sick[use], M.loc[use, c])) for c in SHARED}
    return out


if __name__ == "__main__":
    r = run()
    (hw.ROOT / "results" / "second_group.json").write_text(json.dumps(r, indent=2) + "\n")
    print(json.dumps(r, indent=2))
