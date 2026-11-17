"""Builds notebooks/step5_stage3_test.ipynb (run: python src/build_step5_notebook.py)."""
import nbformat as nbf
from pathlib import Path

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = []

cells.append(md("""# Step 5 - Stage 3: does Combine tracking add anything beyond size and the 40?
**Project:** NFL Big Data Bowl 2027 - Does Combine tracking predict WR performance beyond the 40?

**Plain-language idea.** Two models predict a receiver's in-game separation skill from Combine numbers:
- **M0 (baseline):** height, weight, official 40.
- **M1 (test):** M0 plus `peak_speed` and `t10to30`.

If M1 predicts receivers it has **not seen** better than M0, tracking adds something.

**Methods you will meet here**
- **Weighted least squares**: linear regression where receivers with more routes count more, because their averages are less noisy.
- **Leave-one-draft-class-out**: train on two draft classes, predict the third, rotate. This mimics scouting a class you have no NFL data on yet.
- **Delta R^2**: `(SSE of M0 - SSE of M1) / total SS`. Positive means M1's errors were smaller out of fold.
- **Permutation test**: shuffle the tracking numbers across players 9,999 times to see how large a delta R^2 chance produces.
- **Jackknife interval**: redo everything with each player removed. Step 4 showed these intervals are too wide, so they are conservative.

**All of this was fixed in `PLAN.md` before this notebook ran** (git commit e2f4e41): sample, target, weights, features, test, and how to read the answer.
**The decision:** `p < 0.05` and delta R^2 > 0 means tracking adds detectable value. Anything else means no detectable improvement, and effects below `f` of about 0.43 are not ruled out. Sensitivity checks cannot overturn this."""))

cells.append(code("""from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold, KFold
from sklearn.preprocessing import OrdinalEncoder
from sklearn.metrics import r2_score

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
OUT_DIR = ROOT / "out"
DATA_DIR = ROOT / "raw_data" / "nfl-big-data-bowl-2027"
T2, S2 = 0.0124, 4.051              # fixed from Step 3
PERMS = 9999

d = pd.read_csv(OUT_DIR / "wr_routes_resid.csv")
cr = pd.read_csv(DATA_DIR / "combine_results.csv").set_index("nfl_id")
pl = pd.read_csv(DATA_DIR / "players.csv").set_index("nfl_id")
feat = pd.read_csv(OUT_DIR / "forty_attempt_features.csv")
tr = feat[feat.qc_ok].groupby("nfl_id")[["peak_speed", "t10to30"]].mean()

P = d.groupby("nfl_id").agg(n=("resid", "size"), mean_resid=("resid", "mean"), draft_year=("draft_year", "first"))
P = P.join(cr[["combine_height", "combine_weight", "forty"]]).join(tr).dropna()
P = P[P.n >= 20]
M0_COLS, ADD = ["combine_height", "combine_weight", "forty"], ["peak_speed", "t10to30"]
print("players:", len(P), "| by class:", P.draft_year.value_counts().sort_index().to_dict())
assert len(P) == 69, "sample rule changed"
P[["n", *M0_COLS, *ADD]].describe().round(2)"""))

cells.append(md("""## 5a. The test
`oof` standardizes features using the training fold only, adds an intercept and fits weighted least squares. It accepts a leading batch axis so all permutations can be fit at once.
The weights are `1/(t2 + s2/n)`: the inverse of how noisy a player's mean residual is, including the true spread between players."""))

cells.append(code("""def oof(X, y, w, fold):
    pred = np.empty(X.shape[:-1])
    for f in np.unique(fold):
        te, trn = fold == f, fold != f
        A = X[..., trn, :]
        mu, sd = A.mean(axis=-2, keepdims=True), A.std(axis=-2, keepdims=True)
        A = (A - mu) / sd
        B = (X[..., te, :] - mu) / sd
        A = np.concatenate([np.ones((*A.shape[:-1], 1)), A], axis=-1)
        B = np.concatenate([np.ones((*B.shape[:-1], 1)), B], axis=-1)
        At = A.swapaxes(-1, -2) * w[trn]
        b = np.linalg.solve(At @ A, (At @ y[trn])[..., None])
        pred[..., te] = (B @ b)[..., 0]
    return pred

def delta_r2(X0, X1, y, w, fold):
    e0, e1 = y - oof(X0, y, w, fold), y - oof(X1, y, w, fold)
    sst = (w * (y - np.average(y, weights=w)) ** 2).sum()
    return ((w * e0 ** 2).sum() - (w * e1 ** 2).sum()) / sst, e0, e1

def perm_p(X0, Tb, y, w, fold, rng, perms=PERMS, chunk=1000):
    obs = delta_r2(X0, np.c_[X0, Tb], y, w, fold)[0]
    sst = (w * (y - np.average(y, weights=w)) ** 2).sum()
    sse0 = (w * (y - oof(X0, y, w, fold)) ** 2).sum()
    N, null = len(y), []
    for start in range(0, perms, chunk):
        b = min(chunk, perms - start)
        idx = rng.permuted(np.tile(np.arange(N), (b, 1)), axis=1)
        Xp = np.concatenate([np.broadcast_to(X0, (b, *X0.shape)), Tb[idx]], axis=2)
        null.append((sse0 - (w * (y - oof(Xp, y, w, fold)) ** 2).sum(axis=1)) / sst)
    null = np.concatenate(null)
    return obs, (1 + (null >= obs).sum()) / (perms + 1), null

def jackknife(X0, Tb, y, w, fold):
    N = len(y); dj = np.empty(N)
    for i in range(N):
        k = np.arange(N) != i
        dj[i] = delta_r2(X0[k], np.c_[X0, Tb][k], y[k], w[k], fold[k])[0]
    se = np.sqrt((N - 1) / N * ((dj - dj.mean()) ** 2).sum())
    return se

X0 = P[M0_COLS].to_numpy(); Tb = P[ADD].to_numpy()
y = P.mean_resid.to_numpy(); w = 1 / (T2 + S2 / P.n.to_numpy()); cl = P.draft_year.to_numpy()"""))

cells.append(md("""## 5b. The primary result
This is the one test the project is judged on."""))

cells.append(code("""rng = np.random.default_rng(362)
obs, p, null = perm_p(X0, Tb, y, w, cl, rng)
se = jackknife(X0, Tb, y, w, cl)
_, e0, e1 = delta_r2(X0, np.c_[X0, Tb], y, w, cl)
sst = (w * (y - np.average(y, weights=w)) ** 2).sum()
print(f"out-of-fold weighted R2: M0 = {1 - (w * e0 ** 2).sum() / sst:.4f} | M1 = {1 - (w * e1 ** 2).sum() / sst:.4f}")
print(f"delta R2 = {obs:.4f} | permutation p = {p:.4f} | conservative 95% interval {obs - 1.96 * se:.3f} to {obs + 1.96 * se:.3f}")
print("DECISION:", "tracking adds detectable value" if (p < 0.05 and obs > 0) else "no detectable improvement; effects below f ~0.43 are not ruled out")
print(f"chance range: 95% of shuffles gave delta R2 below {np.percentile(null, 95):.4f}")

fig, ax = plt.subplots(figsize=(7.5, 3.8), facecolor="#fcfcfb"); ax.set_facecolor("#fcfcfb")
ax.hist(null, bins=60, color="#2a78d6", rwidth=0.9)
ax.axvline(obs, color="#0b0b0b", lw=2); ax.text(obs, ax.get_ylim()[1] * 0.92, f"  real data {obs:.3f}", color="#0b0b0b", fontsize=9)
ax.set_xlabel("delta R^2 (M1 minus M0, out of fold)"); ax.set_ylabel("shuffles")
ax.set_title("Real result against 9,999 shuffled tracking blocks", color="#0b0b0b", loc="left")
ax.grid(axis="y", color="#e6e5e0", lw=0.8); ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig(OUT_DIR / "stage3_permutation.png", dpi=130); plt.show()"""))

cells.append(md("""## 5c. Each draft class separately
Pooled numbers can hide one class doing all the work. Each row is the class that was held out. The 2025 class has only one season of NFL data, so its scores are the noisiest."""))

cells.append(code("""rows = []
for c in np.unique(cl):
    k = cl == c
    s = (w[k] * (y[k] - np.average(y[k], weights=w[k])) ** 2).sum()
    rows.append({"held-out class": c, "players": int(k.sum()), "R2 M0": 1 - (w[k] * e0[k] ** 2).sum() / s, "R2 M1": 1 - (w[k] * e1[k] ** 2).sum() / s,
                 "delta R2": ((w[k] * e0[k] ** 2).sum() - (w[k] * e1[k] ** 2).sum()) / s})
by_class = pd.DataFrame(rows).round(4)
by_class.to_csv(OUT_DIR / "stage3_by_class.csv", index=False)
by_class"""))

cells.append(md("""## 5d. Secondary: repeated 5-fold CV
Random folds by player instead of draft classes, repeated 10 times. This does not decide anything. It checks that the primary answer is not an accident of how the classes fell."""))

cells.append(code("""ds = []
for r in range(10):
    fold = np.empty(len(y), int)
    for j, (_, te) in enumerate(KFold(5, shuffle=True, random_state=362 + r).split(y)):
        fold[te] = j
    ds.append(delta_r2(X0, np.c_[X0, Tb], y, w, fold)[0])
print(f"repeated 5-fold delta R2: mean {np.mean(ds):.4f}, range {min(ds):.4f} to {max(ds):.4f}")"""))

cells.append(md("""## 5e. What do the fitted models look like?
Weighted fit on all 69 players, with z-scored features, so each coefficient is yards of separation residual per 1 SD of the feature. These are descriptive: with correlations of 0.83-0.90 among the speed measures, single coefficients are unstable, and they play no part in the decision."""))

cells.append(code("""def coefs(cols):
    Z = ((P[cols] - P[cols].mean()) / P[cols].std()).to_numpy()
    A = np.c_[np.ones(len(y)), Z]; At = A.T * w
    return pd.Series(np.linalg.solve(At @ A, At @ y)[1:], index=cols)
pd.DataFrame({"M0": coefs(M0_COLS), "M1": coefs(M0_COLS + ADD)}).round(4)"""))

cells.append(md("""## 5f. Exploratory sensitivities
**None of these can change the decision.** They show how much the answer depends on our choices. Each uses the same test as 5b.
- **Unweighted** and **shrunken skill as target**: the analysis choices Step 4 compared.
- **Add draft pick**: does tracking add anything beyond what teams already priced in? Undrafted players get last pick + 1.
- **Add mean dropback duration**: a rough control for how long a player's QB holds the ball, which gives routes more time to develop. It is stored only on offensive-line rows, so it covers some plays and not every player.
- **Stage 1 without cushion**: defenders set cushion partly from a receiver's speed, so controlling for it may hide a speed effect. Removing it refits all of Stage 1."""))

cells.append(code("""def row(name, X, T_, y_, w_, fold=cl):
    o, pv, _ = perm_p(X, T_, y_, w_, fold, np.random.default_rng(362))
    return {"analysis": name, "players": len(y_), "delta R2": o, "p": pv}

sens = [row("primary", X0, Tb, y, w), row("unweighted", X0, Tb, y, np.ones(len(y)))]
k = S2 / T2
sens.append(row("shrunken skill, unweighted", X0, Tb, (P.n / (P.n + k) * P.mean_resid).to_numpy(), np.ones(len(y))))

pick = pl.draft_overall_pick.reindex(P.index)
print("undrafted in sample:", int(pick.isna().sum()))
pick = pick.fillna(pl.draft_overall_pick.max() + 1).to_numpy(float)
sens.append(row("add draft pick", np.c_[X0, pick], Tb, y, w))

pp = pd.read_csv(DATA_DIR / "player_play.csv", usecols=["game_id", "play_id", "dropback_duration"])
play_db = pp.dropna().groupby(["game_id", "play_id"]).dropback_duration.first().reset_index()     # only on offensive-line rows in this data
dm = d[["game_id", "play_id", "nfl_id"]].merge(play_db, on=["game_id", "play_id"], how="left")
print("share of routes with a dropback value:", round(dm.dropback_duration.notna().mean(), 3))
db = dm.groupby("nfl_id").dropback_duration.mean().reindex(P.index)
print("dropback missing:", int(db.isna().sum()))
k2 = db.notna().to_numpy()
sens.append(row("primary, same players as next row", X0[k2], Tb[k2], y[k2], w[k2], cl[k2]))
sens.append(row("add mean dropback (partial coverage)", np.c_[X0, db.to_numpy()][k2], Tb[k2], y[k2], w[k2], cl[k2]))

CAT = ["lined_up_position", "route_ran", "team_coverage_man_zone", "team_coverage_type", "receiver_alignment",
       "offense_formation", "in_motion_at_ball_snap", "play_direction", "down", "quarter"]
NUM = ["yards_to_go", "yards_to_end_zone", "score_diff", "team_win_prob"]
Xc = d[CAT + NUM].copy()
Xc[CAT] = Xc[CAT].apply(lambda c: c.map(lambda v: v if pd.isna(v) else str(v)))
Xc[CAT] = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-2).fit_transform(Xc[CAT].astype(object))
sep = d.separation_at_pass_forward.to_numpy(); pred = np.zeros(len(d))
for trn, te in GroupKFold(n_splits=5).split(Xc, sep, d.nfl_id):
    h = HistGradientBoostingRegressor(max_depth=4, learning_rate=0.05, max_iter=300, l2_regularization=1.0,
                                      categorical_features=[True] * len(CAT) + [False] * len(NUM), random_state=0)
    pred[te] = h.fit(Xc.iloc[trn], sep[trn]).predict(Xc.iloc[te])
print("Stage 1 R2 without cushion:", round(r2_score(sep, pred), 4))
y_nc = pd.Series(sep - pred).groupby(d.nfl_id.to_numpy()).mean().reindex(P.index).to_numpy()
sens.append(row("Stage 1 without cushion", X0, Tb, y_nc, w))

sens = pd.DataFrame(sens).round(4)
sens.to_csv(OUT_DIR / "stage3_sensitivity.csv", index=False)
sens"""))

cells.append(md("""## What this step decided
- **Decision: no detectable improvement.** Delta R^2 = -0.021, permutation p = 0.349, conservative 95% interval -0.17 to +0.13, n = 69. M0 out-of-fold R^2 is 0.161, M1 is 0.140.
- **What that does and does not say.** Effects below `f` of about 0.43 are not ruled out. Step 4 showed an effect of `f = 0.50` would have been caught about 90% of the time, so a very large effect is unlikely. A modest one (`f = 0.10` had about 21% power) could easily be hiding here.
- **By class:** delta R^2 is -0.006 (2023), -0.072 (2024) and +0.011 (2025). No class shows a meaningful gain. M0 itself swings from -0.12 to 0.41 across classes, so three classes are not many.
- **Secondary:** repeated 5-fold CV agrees (mean -0.063, range -0.110 to -0.008).
- **Sensitivities (exploratory):** no version reaches p < 0.05. Delta R^2 runs from -0.022 to +0.004, and removing cushion from Stage 1 changes almost nothing (-0.019, p = 0.32), so the cushion worry does not explain the null.
  The dropback check is weak: the column exists only on offensive-line rows, so it covers 65% of routes and 65 players.
- **Not tested, seen in passing:** in the descriptive fit, weight carries the largest coefficient (-0.07 yd per SD) and the official 40 is about zero (0.001). So M0's signal is not speed. That was not a planned test, so it is a question for later, not a finding.
- Saved: `out/stage3_by_class.csv`, `out/stage3_sensitivity.csv`, `out/stage3_permutation.png`."""))

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}})
out_dir = Path(__file__).resolve().parent.parent / "notebooks"
out_dir.mkdir(exist_ok=True)
(out_dir / "step5_stage3_test.ipynb").write_text(nbf.writes(nb), encoding="utf-8")
print("wrote notebook with", len(cells), "cells")
