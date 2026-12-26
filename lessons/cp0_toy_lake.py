"""
Checkpoint 0 practice: a FAKE lake where we know the right answer.

Every number this script prints comes from SYNTHETIC (made-up) data.
None of it says anything about Lake Simcoe or real fish. We use fake data
because it is the only way to see the "true" answer and check whether
our ML habits (splitting, baselines, spatial CV, bias correction) actually work.

Run:  .venv/bin/python lessons/cp0_toy_lake.py
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split, GroupKFold, KFold
from sklearn.metrics import roc_auc_score

rng = np.random.default_rng(42)  # fixed seed -> same results every run (reproducibility)

# ---------------------------------------------------------------------------
# 1. Build the fake lake: a 60 x 60 grid of water cells
# ---------------------------------------------------------------------------
N = 60
xs, ys = np.meshgrid(np.linspace(0, 1, N), np.linspace(0, 1, N))
x, y = xs.ravel(), ys.ravel()  # one row per cell (3,600 cells)

# Depth: a smooth bumpy surface built from a few "bowls" (metres, 1..20).
depth = np.zeros_like(x)
for cx, cy, amp, w in [(0.7, 0.7, 18, 0.25), (0.3, 0.6, 10, 0.15), (0.6, 0.2, 12, 0.2)]:
    depth += amp * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * w**2))
depth = np.clip(depth + 1, 1, 20)

# Slope: how fast depth changes between neighbouring cells (a "drop-off").
gy, gx = np.gradient(depth.reshape(N, N))
slope = np.hypot(gx, gy).ravel()

# THE TRUTH (we never get this in real life):
# fish like ~8 m water, and like it more near a drop-off.
# Weed beds: patchy cover that fish love. We DON'T have this as a feature
# (just like real life, where we have no lake-wide weed map). It is
# "spatially autocorrelated": a weedy cell's neighbours are usually weedy too.
weeds = np.zeros_like(x)
for _ in range(15):
    cx, cy = rng.random(2)
    weeds += np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * 0.06**2))
weeds = weeds / weeds.max()

suitability = (np.exp(-(((depth - 8) / 3) ** 2))
               * (0.4 + 0.6 * slope / slope.max())
               * (0.3 + 0.7 * weeds))
p_fish = 0.7 * suitability                       # chance fish are in a cell
fish_present = rng.random(x.size) < p_fish       # a "perfect survey" of every cell

# Anglers mostly fish near the marina at (0.1, 0.1): effort fades with distance.
dist_marina = np.hypot(x - 0.1, y - 0.1)
effort = np.exp(-dist_marina / 0.3)

def show(title):
    print("\n" + "=" * 70 + f"\n{title}\n" + "=" * 70)

# ---------------------------------------------------------------------------
# LESSON 1: train/test split, baselines, overfitting
# Here we cheat and use the perfect survey (real presence AND absence).
# ---------------------------------------------------------------------------
show("LESSON 1: baseline vs models, and overfitting (perfect-survey labels)")

X_raw = np.column_stack([depth, slope])
X_eng = np.column_stack([depth, (depth - 8) ** 2, slope])   # feature engineering
yv = fish_present.astype(int)

idx_train, idx_test = train_test_split(np.arange(x.size), test_size=0.3, random_state=0)

def auc(model, X):
    model.fit(X[idx_train], yv[idx_train])
    tr = roc_auc_score(yv[idx_train], model.predict_proba(X[idx_train])[:, 1])
    te = roc_auc_score(yv[idx_test], model.predict_proba(X[idx_test])[:, 1])
    return tr, te

# Baseline: an angler's rule of thumb, no learning at all.
rule = ((depth > 5) & (depth < 12)).astype(float)
print(f"{'model':42s} {'train AUC':>9s} {'test AUC':>9s}")
print(f"{'Baseline rule: depth 5-12 m':42s} {'-':>9s} {roc_auc_score(yv[idx_test], rule[idx_test]):9.3f}")

for name, model, X in [
    ("Logistic regression, raw depth+slope", LogisticRegression(), X_raw),
    ("Logistic regression, + (depth-8)^2 feature", LogisticRegression(), X_eng),
    ("Decision tree, unlimited depth", DecisionTreeClassifier(random_state=0), X_raw),
    ("Decision tree, max_depth=4", DecisionTreeClassifier(max_depth=4, random_state=0), X_raw),
    ("Gradient boosting (sklearn)", HistGradientBoostingClassifier(max_depth=3, random_state=0), X_raw),
]:
    tr, te = auc(model, X)
    print(f"{name:42s} {tr:9.3f} {te:9.3f}")

print("\nRead it: a big gap between train and test AUC = OVERFITTING (memorised).")
print("Logistic regression only draws straight-line relationships, so it can't")
print("express 'not too shallow, not too deep' until we hand it (depth-8)^2.")

# ---------------------------------------------------------------------------
# LESSON 2: spatial leakage. Give a flexible model the x,y coordinates.
# ---------------------------------------------------------------------------
show("LESSON 2: random split vs spatial-block split (data leakage)")

X_xy = np.column_stack([x, y, depth, slope])
# Group cells into 6x6 = 36 square blocks; spatial CV holds out whole blocks.
blocks = (np.floor(x * 5.999) * 6 + np.floor(y * 5.999)).astype(int)

def cv_auc(splitter, groups=None):
    scores = []
    for tr, te in splitter.split(X_xy, yv, groups):
        m = HistGradientBoostingClassifier(max_depth=6, random_state=0).fit(X_xy[tr], yv[tr])
        scores.append(roc_auc_score(yv[te], m.predict_proba(X_xy[te])[:, 1]))
    return np.mean(scores)

print(f"Random 5-fold CV AUC        : {cv_auc(KFold(5, shuffle=True, random_state=0)):.3f}")
print(f"Spatial-block 5-fold CV AUC : {cv_auc(GroupKFold(5), blocks):.3f}")
print("\nRead it: weed beds matter but aren't a feature. With random folds, every")
print("test cell has a training neighbour next door, so the model uses x,y to")
print("memorise WHERE the good patches are. That trick fails on water it has")
print("never seen. Spatial blocks give the honest (lower) number.")

# ---------------------------------------------------------------------------
# LESSON 3: presence-only data and sampling bias (this is our real situation)
# ---------------------------------------------------------------------------
show("LESSON 3: presence-only data, sampling bias, target-group background")

# Real life: we only see a fish if fish are there AND someone fished there.
observed = fish_present & (rng.random(x.size) < effort)
pres_idx = np.flatnonzero(observed)
print(f"Cells with fish (truth): {fish_present.sum()},  cells with an observation: {len(pres_idx)}")

X_bias = np.column_stack([depth, (depth - 8) ** 2, slope, dist_marina])
n_bg = 1000

def fit_presence_background(bg_idx):
    Xp = np.vstack([X_bias[pres_idx], X_bias[bg_idx]])
    yp = np.r_[np.ones(len(pres_idx)), np.zeros(len(bg_idx))]
    m = LogisticRegression(max_iter=2000).fit(Xp, yp)
    score = m.predict_proba(X_bias)[:, 1]
    # Judge against the TRUTH (only possible in a toy world):
    return m, score, roc_auc_score(fish_present, score)

random_bg = rng.choice(x.size, n_bg, replace=False)                          # anywhere
target_bg = rng.choice(x.size, n_bg, replace=False, p=effort / effort.sum())  # where people fish

m_r, score_r, auc_r = fit_presence_background(random_bg)
m_t, score_t, auc_t = fit_presence_background(target_bg)
print(f"\nRandom background       -> AUC vs true fish map: {auc_r:.3f}, "
      f"dist_marina coefficient: {m_r.coef_[0][3]:+.2f}")
print(f"Target-group background -> AUC vs true fish map: {auc_t:.3f}, "
      f"dist_marina coefficient: {m_t.coef_[0][3]:+.2f}")
print("\nRead it: with random background, the model learns 'fish live near the")
print("marina' (big negative coefficient) because that's where PEOPLE are.")
print("Drawing background from where people fish cancels that bias out.")

# ---------------------------------------------------------------------------
# LESSON 4: suitability score != catch probability
# ---------------------------------------------------------------------------
show("LESSON 4: a habitat score is a RANKING, not a catch probability")

for n in (300, 3000):
    bg = rng.choice(x.size, n, replace=True, p=effort / effort.sum())
    Xp = np.vstack([X_bias[pres_idx], X_bias[bg]])
    yp = np.r_[np.ones(len(pres_idx)), np.zeros(n)]
    s = LogisticRegression(max_iter=2000).fit(Xp, yp).predict_proba(X_bias)[:, 1]
    print(f"{n:5d} background points -> mean score {s.mean():.3f}, "
          f"AUC vs truth {roc_auc_score(fish_present, s):.3f}")
print(f"True average chance fish are in a cell: {p_fish.mean():.3f}")
print("\nRead it: change a setting WE chose (how many background points) and the")
print("scores slide up or down, while the ranking (AUC) barely moves. So the")
print("score means 'more or less like places fish were seen', not '% chance")
print("you catch one'. Catch probability would also need effort, gear, skill,")
print("time of day and real 'caught nothing' records.")
