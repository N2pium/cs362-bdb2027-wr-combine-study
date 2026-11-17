"""Step 1b: rep-to-rep reliability of each 40-yard-dash tracking metric.

For each player with exactly 2 attempts we have a pair (rep1, rep2). Reliability asks: of all the
variance in the metric across reps, how much is stable player differences vs rep-to-rep wobble?
  Pearson/Spearman r : how well rep1 predicts rep2 (Spearman is robust to the odd bad trace).
  ICC(2,1)           : (between-player var) / (between + within + rater var), from a two-way ANOVA.
  Spearman-Brown     : reliability of the MEAN of 2 reps = 2r/(1+r). Predicts what averaging buys you.
  SEM                : SD*sqrt(1-r) in the metric's own units: typical size of measurement error.
"""
import sys
import numpy as np
import pandas as pd
from scipy import stats

D, OUT = sys.argv[1], sys.argv[2]
feat = pd.read_csv(OUT + "/forty_attempt_features.csv")
pos = pd.read_csv(D + "/combine_results.csv").set_index("nfl_id").combine_position

# keep players with exactly two attempts; label them rep 1 / rep 2 in attempt order
n = feat.groupby("nfl_id").attempt.transform("size")
two = feat[n == 2].sort_values(["nfl_id", "attempt"]).copy()
two["rep"] = two.groupby("nfl_id").cumcount() + 1
print("attempt index values seen:", sorted(feat.attempt.unique()))


def icc21(a, b):
    """ICC(2,1): two-way random effects, single measurement (Shrout & Fleiss)."""
    X = np.column_stack([a, b]); n, k = X.shape
    gm = X.mean()
    msr = k * ((X.mean(1) - gm) ** 2).sum() / (n - 1)          # between players
    msc = n * ((X.mean(0) - gm) ** 2).sum() / (k - 1)          # between reps (systematic drift)
    mse = ((X - X.mean(1, keepdims=True) - X.mean(0) + gm) ** 2).sum() / ((n - 1) * (k - 1))
    return (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)


def table(sub, label):
    out = []
    for m in ["peak_speed", "max_accel", "t10_A", "t10_B", "t40_A", "t40_B", "t10to30"]:
        w = sub.pivot(index="nfl_id", columns="rep", values=m).dropna()
        if len(w) < 10:
            continue
        a, b = w[1].to_numpy(), w[2].to_numpy()
        r = np.corrcoef(a, b)[0, 1]
        rho = stats.spearmanr(a, b)[0]
        sd = np.concatenate([a, b]).std(ddof=1)
        out.append(dict(group=label, metric=m, n=len(w), pearson=r, spearman=rho, icc=icc21(a, b),
                        spearman_brown=2 * r / (1 + r), sem=sd * np.sqrt(1 - r), sd=sd,
                        rep2_minus_rep1=(b - a).mean()))
    return pd.DataFrame(out)


res = pd.concat([table(two, "all"), table(two[two.nfl_id.map(pos) == "WR"], "WR")])
res.round(3).to_csv(OUT + "/reliability_table.csv", index=False)
print(res.round(3).to_string(index=False))
