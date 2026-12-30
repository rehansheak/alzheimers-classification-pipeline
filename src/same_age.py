"""
Is the model reading age? And do people with Alzheimer's wobble like people with Parkinson's?

The DARWIN table has no ages. The same team's picture set, DARWIN-I on Kaggle, comes with an
information sheet that does, plus a picture of each drawing. The Alzheimer's group turns out
to be eight years older than the healthy group, so age has to be ruled out.

Matching people. Colours in the pictures store pressure (red) and speed (green), so each
picture can be checked against the DARWIN table. Patients are in the same order in both. In
the healthy list, two people were moved to the end (see healthy_rows). `check_order` prints
the evidence. About eight healthy people could be one row off, so results are repeated
without them.

The pictures are not in this repository. Download archive.zip from
https://www.kaggle.com/datasets/tizianadalessandro/darwin-i and run:

    python src/same_age.py path/to/archive.zip     (about 2 minutes)
"""

import io
import json
import sys
import zipfile

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy.ndimage import map_coordinates
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import handwriting as hw
import lookalikes as lk
import parkinson_check as pk

PATIENTS, HEALTHY = 89, 85
MOVED = (1, 53)                        # healthy people listed last in the DARWIN table
UNSURE = (1, *range(52, 60))           # healthy people whose row could be one off


def healthy_rows():
    """For each row of the healthy half of the DARWIN table, the person's number on the information sheet."""
    return np.array([k for k in range(1, HEALTHY + 1) if k not in MOVED] + list(MOVED))


def read_sheet(z):
    """Age and years of school, in the order of the DARWIN table."""
    d = pd.read_excel(io.BytesIO(z.read("dataset_info.xlsx")))
    d = d.set_index("ID")
    ids = [f"AD_{k:03d}" for k in range(1, PATIENTS + 1)] + [f"HC_{k:03d}" for k in healthy_rows()]
    return d.loc[ids, "AGE"].to_numpy(float), d.loc[ids, "EDUCATION YEARS"].to_numpy(float)


def picture(z, task, group, number, kind="rgb_on_paper"):
    try:
        return np.array(Image.open(io.BytesIO(z.read(f"{kind}/{kind}/TASK_{task:02d}/{group}/T{task:02d}_{group}_{number:03d}.png"))).convert("RGB")).astype(float)
    except KeyError:
        return None


def check_order(z, X):
    """Rank correlation between picture colours and the DARWIN table, once people are matched."""
    out = {}
    for task, group in ((4, "AD"), (4, "HC"), (24, "HC")):
        numbers = range(1, PATIENTS + 1) if group == "AD" else healthy_rows()
        rows = np.arange(PATIENTS) if group == "AD" else np.arange(PATIENTS, PATIENTS + HEALTHY)
        ink = []
        for k in numbers:
            a = picture(z, task, group, k)
            ink.append([np.nan] * 2 if a is None else a[a.min(2) < 250][:, :2].mean(0))
        ink = np.array(ink)
        ok = np.isfinite(ink[:, 0])
        out[f"task {task}, {'patients' if group == 'AD' else 'healthy'}"] = {
            c: float(spearmanr(ink[ok, i], X[f"{c}{task}"].to_numpy()[rows][ok])[0]) for i, c in enumerate(("pressure_mean", "mean_speed_on_paper"))}
    return out


# ---------------------------------------------------------------- age


def pair_up(y, features, limits, ok=None):
    """Pair each patient with a healthy person who is close on every feature. Closest first, nobody used twice."""
    ok = np.ones(len(y), bool) if ok is None else ok
    options = []
    for i in np.where((y == 1) & ok)[0]:
        for j in np.where((y == 0) & ok)[0]:
            gaps = [abs(f[i] - f[j]) / c for f, c in zip(features, limits)]
            if max(gaps) <= 1:
                options.append((sum(gaps), int(i), int(j)))
    used, pairs = set(), []
    for _, i, j in sorted(options):
        if i not in used and j not in used:
            used |= {i, j}
            pairs.append((i, j))
    return np.array(pairs)


def paired_auc(score, pairs, n=2000):
    f = lambda q: roc_auc_score(np.r_[np.ones(len(q)), np.zeros(len(q))], np.r_[score[q[:, 0]], score[q[:, 1]]])
    rng = np.random.default_rng(0)
    lo, hi = np.percentile([f(pairs[rng.integers(0, len(pairs), len(pairs))]) for _ in range(n)], [2.5, 97.5])
    return {"value": float(f(pairs)), "low": float(lo), "high": float(hi)}


def age_test(X, y, age, school, repeats=5):
    P = {m: np.zeros((repeats, len(y))) for m in [*lk.MODELS, "age and school"]}
    B = np.c_[age, school]
    for r, a, b in lk.folds(y, repeats):
        for m, make in lk.MODELS.items():
            P[m][r, b] = make().fit(X.iloc[a], y[a]).predict_proba(X.iloc[b])[:, 1]
        P["age and school"][r, b] = make_pipeline(StandardScaler(), LogisticRegression()).fit(B[a], y[a]).predict_proba(B[b])[:, 1]
    score = {"age alone": age, **{m: p.mean(0) for m, p in P.items()}}
    tempo = hw.stopwatch(X)["mean_log_time"].to_numpy()
    sure = np.r_[np.ones(PATIENTS, bool), ~np.isin(healthy_rows(), UNSURE)]
    groups = {
        "same age (2 years)": pair_up(y, [age], [2]),
        "same age, only surely matched people": pair_up(y, [age], [2], sure),
        "same age and school (3 years)": pair_up(y, [age, school], [3, 3]),
        "same age (3 years) and same speed (10%)": pair_up(y, [age, tempo], [3, 0.1]),
    }
    bands = {"under 60": (0, 60), "60 to 69": (60, 70), "70 and over": (70, 200)}
    healthy = lambda lo, hi: (y == 0) & (age >= lo) & (age < hi)
    return {
        "mean_age": {"Alzheimer's": float(age[y == 1].mean()), "healthy": float(age[y == 0].mean())},
        "age_against_writing_time_in_healthy": float(spearmanr(age[y == 0], tempo[y == 0])[0]),
        "everyone": {m: pk.higher_in_patients(s[y == 1], s[y == 0]) for m, s in score.items()},
        "pairs": {g: {"pairs": len(q), **{m: paired_auc(s, q) for m, s in score.items()}} for g, q in groups.items()},
        "healthy_people_by_age": {k: int(healthy(*v).sum()) for k, v in bands.items()},
        "healthy_people_wrongly_flagged": {m: {k: float((P[m][:, healthy(*v)] > 0.5).mean()) for k, v in bands.items()} for m in lk.MODELS},
    }


# ---------------------------------------------------------------- wobble


def darkness(a):
    return 1 - (a.min(2) if a.ndim == 3 else a) / 255


def fit_circle(D):
    """Centre of the ink and every ink pixel's distance from it, ignoring stray marks far off the circle."""
    v, u = np.nonzero(D > 0.4)
    keep = np.ones(len(u), bool)
    for _ in range(5):
        c = np.linalg.lstsq(np.c_[2 * u[keep], 2 * v[keep], np.ones(keep.sum())], (u**2 + v**2)[keep], rcond=None)[0]
        r = np.hypot(u - c[0], v - c[1])
        keep = abs(r / np.median(r) - 1) < 0.35
    return c[:2], r[keep] / np.median(r[keep])


def broad_wobble(a):
    """How far the ink strays from a true circle, in % of its radius."""
    D = darkness(a)
    return 100 * fit_circle(D)[1].std() if (D > 0.4).sum() >= 800 else np.nan


def fine_wobble(a, centre=None, window=25, widest=9, smallest=40):
    """
    Shake of single, uncrossed strokes around a smooth curve, over stretches of 25 degrees, in %
    of the distance from the centre. Four loops drawn on top of each other cross all the time,
    so only stretches where one line is clearly alone are used.
    """
    D = darkness(a)
    if (D > 0.4).sum() < 200:
        return np.nan
    cx, cy = fit_circle(D)[0] if centre is None else centre
    angle, r = np.arange(1080) / 3 * np.pi / 180, np.arange(smallest, 215, 0.25)
    rays = map_coordinates(D, [cy + r * np.sin(angle[:, None]), cx + r * np.cos(angle[:, None])], order=1, cval=0)
    tracks, live = [], []
    for i, ray in enumerate(rays):
        edge = np.diff(np.r_[0, (ray > 0.25).astype(int), 0])
        still = []
        for s, e in zip(np.where(edge == 1)[0], np.where(edge == -1)[0]):
            if (e - s) * 0.25 <= widest:
                p = (ray[s:e] * r[s:e]).sum() / ray[s:e].sum()
                k = next((k for k in live if abs(k[-1] - p) < 1.5), None)
                if k is None:
                    k = []
                    tracks.append(k)
                else:
                    live = [q for q in live if q is not k]
                k.append(p)
                still.append(k)
        live = still
    n, u, shake = window * 3, np.linspace(-1, 1, window * 3), []
    for k in tracks:
        for j in range(0, len(k) - n + 1, n):
            q = np.array(k[j : j + n])
            shake.append(100 * np.sqrt(np.mean((q - np.polyval(np.polyfit(u, q, 3), u)) ** 2)) / q.mean())
    return float(np.median(shake)) if len(shake) >= 3 else np.nan


def draw(x, y, size=299, width=5):
    """Draw a pen path the way the DARWIN pictures were drawn."""
    im = Image.new("L", (size * 4, size * 4), 255)
    ImageDraw.Draw(im).line([(4 * a, 4 * b) for a, b in zip(x, y)], fill=0, width=width * 4)
    return np.array(im.resize((size, size), Image.LANCZOS)).astype(float)


def spiral_fine_wobble():
    out = []
    for _, group, q in pk.read_spirals():
        _, x, y, _ = pk.even_out(q)
        s = 270 / max(np.ptp(x), np.ptp(y))
        x, y = (x - x.min()) * s + 14, (y - y.min()) * s + 14
        out.append((group, fine_wobble(draw(x, y), (x[0], y[0]))))
    return pd.DataFrame(out, columns=["group", "wobble"])


def wobble_test(z, age, y):
    rows = []
    for task in (4, 5):
        for group, n in (("AD", PATIENTS), ("HC", HEALTHY)):
            for k in range(1, n + 1):
                a = picture(z, task, group, k)
                if a is not None:
                    rows.append((task, group, k, fine_wobble(a), broad_wobble(a)))
    W = pd.DataFrame(rows, columns=["task", "group", "number", "fine", "broad"])
    out = {"fine": {}, "broad": {}, "same_age_pairs_task_4": {}, "drawings_measured": {}}
    row = {("AD", k): k - 1 for k in range(1, PATIENTS + 1)} | {("HC", int(k)): PATIENTS + i for i, k in enumerate(healthy_rows())}
    for ruler in ("fine", "broad"):
        for task in (4, 5):
            d = W[W.task == task].dropna(subset=[ruler])
            name = f"Alzheimer's, circle {'6' if task == 4 else '3'} cm"
            out[ruler][name] = pk.higher_in_patients(d[d.group == "AD"][ruler], d[d.group == "HC"][ruler])
            out["drawings_measured"][f"{ruler}, {name}"] = d.group.value_counts().to_dict()
            if task == 4:
                s = np.full(len(y), np.nan)
                s[[row[g, k] for g, k in zip(d.group, d.number)]] = d[ruler]
                q = pair_up(y, [age], [2], np.isfinite(s))
                out["same_age_pairs_task_4"][ruler] = {"pairs": len(q), **paired_auc(s, q)}
    S, T = spiral_fine_wobble().dropna(), pk.spiral_table()
    for g in list(pk.FOLDERS.values())[1:]:
        out["fine"][g] = pk.higher_in_patients(S[S.group == g].wobble, S[S.group == "healthy"].wobble)
        out["broad"][g] = pk.higher_in_patients(T[T.group == g].wobble, T[T.group == "healthy"].wobble)
    return out


def run(path):
    X, y = hw.load()
    with zipfile.ZipFile(path) as z:
        age, school = read_sheet(z)
        return {"order_check": check_order(z, X), "age": age_test(X, y, age, school), "wobble": wobble_test(z, age, y)}


def rounded(v):
    return {k: rounded(w) for k, w in v.items()} if isinstance(v, dict) else round(v, 4) if isinstance(v, float) else v


def plot(r, path=hw.ROOT / "results" / "same_age.png"):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.titlesize": 10.5, "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.4, 4.4), layout="constrained")

    def dot(ax, v, at, color, mark, fill):
        ax.plot([v["low"], v["high"]], [at, at], color=color, lw=1.8, zorder=1)
        ax.plot(v["value"], at, mark, color=color, mfc=fill, mew=1.6, ms=7)

    models = ["age alone", "stopwatch", "all measurements", "speed-free"]
    pairs = r["age"]["pairs"]["same age (2 years)"]
    for i, m in enumerate(models[::-1]):
        dot(a, r["age"]["everyone"][m], i + 0.13, "#1f5f8b", "o", "#1f5f8b")
        dot(a, pairs[m], i - 0.13, "#a63d2f", "D", "white")
    a.set_yticks(range(4), ["speed-free\nmodel", "all 450\nmeasurements", "stopwatch\nalone", "age\nalone"])
    a.plot([], [], "o", color="#1f5f8b", label="everyone")
    a.plot([], [], "D", color="#a63d2f", mfc="white", mew=1.6, label=f"{pairs['pairs']} pairs of the same age")
    a.set(xlim=(0.4, 1.01), ylim=(-0.5, 3.5), title="The model still works at equal age", xlabel="AUC with 95% interval (0.5 = guessing)")
    names = list(r["wobble"]["broad"])
    for i, n in enumerate(names[::-1]):
        dot(b, r["wobble"]["broad"][n], i + 0.13, "#1f5f8b", "o", "#1f5f8b")
        dot(b, r["wobble"]["fine"][n], i - 0.13, "#a63d2f", "D", "white")
    b.set_yticks(range(len(names)), [n.replace(", ", ",\n") for n in names[::-1]])
    b.plot([], [], "o", color="#1f5f8b", label="straying from the shape")
    b.plot([], [], "D", color="#a63d2f", mfc="white", mew=1.6, label="fine shake")
    b.set(xlim=(0.3, 1.01), ylim=(-0.5, 3.5), title="Both diseases make the line stray", xlabel="0.5 = same as healthy  →  higher in patients")
    for ax in (a, b):
        ax.axvline(0.5, color="#888888", lw=1, ls=":", zorder=0)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncols=2, fontsize=9)
    fig.savefig(path, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    result = rounded(run(sys.argv[1]))
    (hw.ROOT / "results" / "same_age.json").write_text(json.dumps(result, indent=2) + "\n")
    plot(result)
    print(json.dumps(result, indent=2))
