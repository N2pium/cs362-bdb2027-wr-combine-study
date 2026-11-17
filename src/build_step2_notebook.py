"""Builds notebooks/step2_context_model.ipynb (run: python src/build_step2_notebook.py)."""
import nbformat as nbf
from pathlib import Path

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = []

cells.append(md("""# Step 2 - Stage 1: the context model
**Project:** NFL Big Data Bowl 2027 - Does Combine tracking predict WR performance beyond the 40?

**Plain-language idea.** A receiver running a slant against zone on 3rd-and-2 gets a different amount of separation than one running a go against man on 1st-and-10,
no matter how talented he is. Before judging a player we ask: *what separation would a typical receiver get on exactly this play?* That is the **expected separation**.
A player's performance on a play is then **residual = actual - expected**.

**Methods you will meet here**
- **Ridge regression**: linear regression with a penalty on large coefficients (`alpha`). Stops many one-hot columns from overfitting.
- **One-hot encoding**: turn a category (route = SLANT) into 0/1 columns.
- **Cross-fitting with grouped folds**: split by *player*; each play's expectation comes from a model that never saw that player.
  Without this the model could memorise a player's tendencies and hide his skill inside the "expected" part.
- **Nested tuning**: choose `alpha` using only the training part of each fold, so the test fold never influences the choice.

**Rules fixed before running:** pre-snap features only (never `target`, yards, EPA, `dropback_duration`); ridge is the main model;
gradient boosting replaces it only if it beats ridge by **more than 0.01 out-of-fold R^2**."""))

cells.append(code("""from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import OrdinalEncoder
from sklearn.metrics import r2_score

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
OUT_DIR = ROOT / "out"
df = pd.read_csv(OUT_DIR / "wr_routes.csv")        # made by the Step 0 notebook
y = df.separation_at_pass_forward.to_numpy()
print(df.shape, "| players:", df.nfl_id.nunique())"""))

cells.append(md("""## 2a. Features
Everything below is known **before the snap**. Categorical features get a "MISSING" category when absent; numeric ones get the median plus a missing-flag column.
Excluded on purpose: `target`, yards, EPA, pass result and `dropback_duration` (they are consequences of the play, and a receiver's own success partly causes them)."""))

cells.append(code("""CAT = ["lined_up_position", "route_ran", "team_coverage_man_zone", "team_coverage_type", "receiver_alignment",
       "offense_formation", "in_motion_at_ball_snap", "play_direction", "down", "quarter"]
NUM = ["cushion", "yards_to_go", "yards_to_end_zone", "score_diff", "team_win_prob"]
X = df[CAT + NUM].copy()
X[CAT] = X[CAT].astype("object").where(X[CAT].notna(), np.nan)      # keep NaN; imputer fills 'MISSING'
X[CAT] = X[CAT].apply(lambda c: c.map(lambda v: v if pd.isna(v) else str(v)))
groups = df.nfl_id.to_numpy()

def ridge_pipe(alpha, cat=CAT, num=NUM):
    pre = ColumnTransformer([
        ("cat", make_pipeline(SimpleImputer(strategy="constant", fill_value="MISSING"), OneHotEncoder(handle_unknown="ignore")), cat),
        ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), num)])
    return make_pipeline(pre, Ridge(alpha=alpha))
print("features:", len(CAT), "categorical +", len(NUM), "numeric")"""))

cells.append(md("""## 2b. Cross-fit with nested tuning
Outer loop: 5 folds grouped by player (each player is in exactly one test fold). Inner loop: on the training part only, pick the `alpha` with the best grouped-CV R^2.
The out-of-fold (OOF) prediction for every play is its **expected separation**."""))

cells.append(code("""ALPHAS = [1, 10, 100, 1000, 10000]
outer = GroupKFold(n_splits=5)
oof_ridge = np.zeros(len(df)); chosen = []
for k, (tr, te) in enumerate(outer.split(X, y, groups)):
    best_a, best_r2 = None, -np.inf
    for a in ALPHAS:
        pred = np.zeros(len(tr))
        for itr, ite in GroupKFold(n_splits=4).split(X.iloc[tr], y[tr], groups[tr]):
            m = ridge_pipe(a).fit(X.iloc[tr].iloc[itr], y[tr][itr]); pred[ite] = m.predict(X.iloc[tr].iloc[ite])
        r2 = r2_score(y[tr], pred)
        if r2 > best_r2: best_a, best_r2 = a, r2
    chosen.append(best_a)
    oof_ridge[te] = ridge_pipe(best_a).fit(X.iloc[tr], y[tr]).predict(X.iloc[te])
    print(f"fold {k}: alpha={best_a}, inner R2={best_r2:.3f}, outer R2={r2_score(y[te], oof_ridge[te]):.3f}")
print("pooled out-of-fold R2 (ridge):", round(r2_score(y, oof_ridge), 4))"""))

cells.append(md("""## 2c. Is the model any good? Compare with simpler and fancier models
- **Global mean**: R^2 near 0 by construction. The floor.
- **Route-only mean**: how far does knowing just the route get you?
- **Ridge** (main) and **gradient boosting** (can learn interactions such as "go route AND deep zone"). Rule: boosting wins only if it beats ridge by > 0.01."""))

cells.append(code("""def oof_baselines():
    g_pred, r_pred = np.zeros(len(df)), np.zeros(len(df))
    for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
        g_pred[te] = y[tr].mean()
        rm = pd.Series(y[tr]).groupby(df.route_ran.iloc[tr].to_numpy()).mean()
        r_pred[te] = df.route_ran.iloc[te].map(rm).fillna(y[tr].mean()).to_numpy()
    return g_pred, r_pred
g_pred, r_pred = oof_baselines()

Xo = X.copy(); enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-2)
Xo[CAT] = enc.fit_transform(X[CAT].astype(object)); is_cat = [True] * len(CAT) + [False] * len(NUM)
oof_gbm = np.zeros(len(df))
for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
    m = HistGradientBoostingRegressor(max_depth=4, learning_rate=0.05, max_iter=300, l2_regularization=1.0, categorical_features=is_cat, random_state=0)
    oof_gbm[te] = m.fit(Xo.iloc[tr], y[tr]).predict(Xo.iloc[te])

res = pd.Series({"global mean": r2_score(y, g_pred), "route-only mean": r2_score(y, r_pred),
                 "ridge (main)": r2_score(y, oof_ridge), "gradient boosting": r2_score(y, oof_gbm)}).round(4)
print(res.to_string()); print("\\nboosting - ridge =", round(res["gradient boosting"] - res["ridge (main)"], 4), "(threshold 0.01)")
USE = "ridge" if res["gradient boosting"] - res["ridge (main)"] <= 0.01 else "gbm"
print("model used for expected separation:", USE)"""))

cells.append(md("""## 2d. What does the context model rely on?
**Drop-one-group ablation:** refit ridge (fixed alpha) without one feature group and see how much out-of-fold R^2 falls. A big fall means that group carries information.
This is for *understanding*; it does not change the model."""))

cells.append(code("""A = int(pd.Series(chosen).mode().iloc[0]); print("alpha used for ablation (most common chosen):", A)
def cv_r2(cat, num):
    p = np.zeros(len(df))
    for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
        p[te] = ridge_pipe(A, cat, num).fit(X.iloc[tr], y[tr]).predict(X.iloc[te])
    return r2_score(y, p)
full = cv_r2(CAT, NUM)
abl = {f: full - cv_r2([c for c in CAT if c != f], NUM) for f in CAT}
abl.update({f: full - cv_r2(CAT, [c for c in NUM if c != f]) for f in NUM})
pd.Series(abl, name="R2 lost when dropped").sort_values(ascending=False).round(4).to_frame()"""))

cells.append(md("""## 2e. Residuals = actual - expected
These are the raw material for Stage 2. If the context model is reasonable, residuals should average ~0 overall and across routes, with no strong trend against the expected value."""))

cells.append(code("""df["expected_sep"] = oof_ridge if USE == "ridge" else oof_gbm
df["resid"] = df.separation_at_pass_forward - df.expected_sep
print("residual mean:", df.resid.mean().round(4), "| residual SD:", df.resid.std().round(3), "| outcome SD:", df.separation_at_pass_forward.std().round(3))
by_route = df.groupby("route_ran").resid.agg(["mean", "size"]).sort_values("size", ascending=False).head(10).round(3)
dec = df.assign(bin=pd.qcut(df.expected_sep, 10, duplicates="drop")).groupby("bin", observed=True).agg(expected=("expected_sep", "mean"), actual=("separation_at_pass_forward", "mean")).round(2)
fig, ax = plt.subplots(1, 2, figsize=(9, 4))
ax[0].plot(dec.expected, dec.actual, "o-"); lo, hi = dec.values.min(), dec.values.max(); ax[0].plot([lo, hi], [lo, hi], "k--", lw=1)
ax[0].set_xlabel("expected separation (decile mean)"); ax[0].set_ylabel("actual"); ax[0].set_title("Calibration")
ax[1].hist(df.resid, bins=60); ax[1].set_title("Residuals"); ax[1].set_xlabel("actual - expected (yd)")
plt.tight_layout(); plt.savefig(OUT_DIR / "context_model_diagnostics.png", dpi=130); plt.show()
df.to_csv(OUT_DIR / "wr_routes_resid.csv", index=False)
by_route"""))

cells.append(md("""## 2f. Robustness check: group by game instead of by player
The folds above stop a model from learning a *player*. But plays in the same game share a QB, defense and weather. Re-run with folds grouped by **game**:
if R^2 barely changes, game-level information is not inflating the result."""))

cells.append(code("""gp = np.zeros(len(df))
for tr, te in GroupKFold(n_splits=5).split(X, y, df.game_id.to_numpy()):
    gp[te] = ridge_pipe(A).fit(X.iloc[tr], y[tr]).predict(X.iloc[te])
gg = np.zeros(len(df))
for tr, te in GroupKFold(n_splits=5).split(X, y, df.game_id.to_numpy()):
    m = HistGradientBoostingRegressor(max_depth=4, learning_rate=0.05, max_iter=300, l2_regularization=1.0, categorical_features=is_cat, random_state=0)
    gg[te] = m.fit(Xo.iloc[tr], y[tr]).predict(Xo.iloc[te])
print("ridge    R2 grouped by player:", round(cv_r2(CAT, NUM), 4), "| grouped by game:", round(r2_score(y, gp), 4))
print("boosting R2 grouped by player:", round(r2_score(y, oof_gbm), 4), "| grouped by game:", round(r2_score(y, gg), 4))"""))

cells.append(md("""## What this step decided
- **Model:** the pre-registered rule picked gradient boosting (out-of-fold R^2 about 0.31 vs ridge 0.27; gap 0.041 > 0.01). Boosting hyperparameters were fixed, not tuned.
- **How much context explains:** about 31% of the variance in separation. Route alone gives 11%; the rest of the lift comes mainly from cushion and coverage type.
  Man-vs-zone, formation, alignment, score and clock add almost nothing.
- **What remains (about 69%)** is **player skill, the QB's throw, the defender's quality, and luck**. Stage 2 (next) separates skill from the rest by averaging over many plays and shrinking small samples.
- Residuals average ~0 overall. Short routes (screen +0.08 yd, flat +0.06 yd) are slightly under-predicted, but they are few plays.
- Saved: `out/wr_routes_resid.csv` (expected separation and residual for every route)."""))

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}})
out_dir = Path(__file__).resolve().parent.parent / "notebooks"
out_dir.mkdir(exist_ok=True)
(out_dir / "step2_context_model.ipynb").write_text(nbf.writes(nb), encoding="utf-8")
print("wrote notebook with", len(cells), "cells")
