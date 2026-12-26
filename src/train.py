"""Step 4: baselines, two models, honest evaluation, final habitat map.

Question the model learns: "among cells where somebody recorded a fish, what
makes the ones with YELLOW PERCH different?" Using other-fish cells as the 0s
(target-group background) cancels much of the "where people go" bias.

The output is a RELATIVE habitat score. It is not a chance of catching a fish.
"""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neighbors import KernelDensity
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).parents[1]
FEATURES = ["log_depth", "slope_mean", "dist_shore_km"]  # few features: only 27 positives
REPEATS, FOLDS = 20, 5


def add_features(df):
    return df.assign(log_depth=np.log1p(df.depth_mean.clip(lower=0)),
                     dist_shore_km=df.dist_shore / 1000)


# Each scorer: learn from `train`, return a score for every row of `new`.
def depth_rule(train, new):
    """No learning: 'perch are in 2-10 m of water'."""
    return new.depth_mean.between(2, 10).astype(float).values

def density(train, new):
    """No habitat: 'perch are near where perch were already recorded' (2 km blur)."""
    kde = KernelDensity(bandwidth=2000).fit(train.loc[train.perch == 1, ["x", "y"]].values)
    return kde.score_samples(new[["x", "y"]].values)

def fit_logistic(train):
    return make_pipeline(StandardScaler(), LogisticRegression()).fit(train[FEATURES], train.perch)

def fit_boosting(train):
    return HistGradientBoostingClassifier(max_iter=60, learning_rate=0.05, max_depth=2,
        min_samples_leaf=8, random_state=0).fit(train[FEATURES], train.perch)

def logistic(train, new):
    return fit_logistic(train).predict_proba(new[FEATURES])[:, 1]

def boosting(train, new):
    return fit_boosting(train).predict_proba(new[FEATURES])[:, 1]


def cross_validate(scorer, table, lake, groups, seed):
    """Score each cell using a model that never saw its group. Also: what share of
    held-out perch cells land in the top 10% of the WHOLE lake?"""
    names = np.random.default_rng(seed).permutation(np.unique(groups))
    fold_of = {g: i % FOLDS for i, g in enumerate(names)}
    fold = np.array([fold_of[g] for g in groups])
    out, hit = np.zeros(len(table)), []
    for k in range(FOLDS):
        train, test = table[fold != k], table[fold == k]
        s = scorer(train, pd.concat([test, lake]))
        out[fold == k] = s[:len(test)]
        cut = np.quantile(s[len(test):], 0.9)
        hit += list(s[:len(test)][test.perch.values == 1] > cut)
    return out, np.mean(hit)


def evaluate(scorer, table, lake, groups):
    runs = [cross_validate(scorer, table, lake, groups, s) for s in range(REPEATS)]
    y = table.perch.values
    return (np.mean([roc_auc_score(y, o) for o, _ in runs]),
            np.mean([average_precision_score(y, o) for o, _ in runs]),
            np.mean([h for _, h in runs]), [o for o, _ in runs])


def block_bootstrap(table, runs_a, runs_b=None, n=1000):
    """95% range for AUC (or AUC difference a-b): resample whole blocks, so
    neighbouring cells are not counted as independent evidence."""
    rng = np.random.default_rng(0)
    y, by = table.perch.values, [np.flatnonzero(table.block.values == b) for b in table.block.unique()]
    vals = []
    for i in range(n):
        idx = np.concatenate([by[j] for j in rng.integers(len(by), size=len(by))])
        if 0 < y[idx].sum() < len(idx):
            v = roc_auc_score(y[idx], runs_a[i % REPEATS][idx])
            vals.append(v - roc_auc_score(y[idx], runs_b[i % REPEATS][idx]) if runs_b else v)
    return np.percentile(vals, [2.5, 97.5])


def main():
    table = add_features(pd.read_csv(ROOT / "data/training_table.csv"))
    lake = add_features(pd.read_csv(ROOT / "data/lake_cells.csv"))
    blocks, singles = table.block.values, np.arange(len(table))
    print(f"{len(table)} cells, {table.perch.sum()} with perch. PR-AUC of guessing = {table.perch.mean():.2f}\n")

    results, runs = {}, {}
    print(f"{'':22s}{'AUC':>6s}{'95% range':>14s}{'PR-AUC':>8s}{'top-10%':>9s}{'| random-split AUC':>20s}")
    for name, scorer in [("Depth rule 2-10 m", depth_rule), ("Past-sightings map", density),
                         ("Logistic regression", logistic), ("Gradient boosting", boosting)]:
        auc, pr, top, runs[name] = evaluate(scorer, table, lake, blocks)
        lo, hi = block_bootstrap(table, runs[name])
        rand = evaluate(scorer, table, lake, singles)[0]
        results[name] = dict(spatial_auc=auc, ci95=[lo, hi], pr_auc=pr,
                             top10_capture=None if scorer is depth_rule else top, random_split_auc=rand)
        t = "  n/a" if scorer is depth_rule else f"{top:.0%}"
        print(f"{name:22s}{auc:6.3f}{f'{lo:.2f}-{hi:.2f}':>14s}{pr:8.3f}{t:>9s}{rand:20.3f}")

    print("\nDifference in AUC (95% range; if it includes 0, not a proven win):")
    for a, b in [("Logistic regression", "Depth rule 2-10 m"), ("Logistic regression", "Past-sightings map"),
                 ("Gradient boosting", "Logistic regression")]:
        lo, hi = block_bootstrap(table, runs[a], runs[b])
        results[f"{a} minus {b}"] = [lo, hi]
        print(f"  {a} - {b}: {lo:+.2f} to {hi:+.2f}")
    print(f"\nEffort check: number of records in a cell, on its own, AUC = "
          f"{roc_auc_score(table.perch, table.n_records):.3f}")

    final = fit_logistic(table)
    coefs = dict(zip(FEATURES, final[-1].coef_[0].round(3)))
    print("Logistic weights (standardised):", coefs)
    results["logistic_weights"] = coefs
    joblib.dump(final, ROOT / "models/logistic.joblib")
    (ROOT / "reports/metrics.json").write_text(json.dumps(results, indent=2, default=float))

    lake["score"] = final.predict_proba(lake[FEATURES])[:, 1]
    lake["percentile"] = (lake.score.rank(pct=True) * 100).round(1)
    lake[["cx", "cy", "x", "y", "depth_mean", "slope_mean", "score", "percentile"]].to_csv(
        ROOT / "reports/habitat_scores.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 7))
    m = ax.scatter(lake.x / 1000, lake.y / 1000, c=lake.percentile, s=9, marker="s", cmap="viridis")
    p = table[table.perch == 1]
    ax.scatter(p.x / 1000, p.y / 1000, s=28, facecolor="none", edgecolor="red", label="perch recorded")
    fig.colorbar(m, label="habitat score percentile (100 = most suitable)")
    ax.set(title="Lake Simcoe yellow perch: relative habitat score\n(not a chance of catching a fish)",
           xlabel="km east", ylabel="km north", aspect="equal")
    ax.legend(loc="lower right")
    fig.savefig(ROOT / "reports/habitat_map.png", dpi=130, bbox_inches="tight")


if __name__ == "__main__":
    main()
