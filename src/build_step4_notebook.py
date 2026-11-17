"""Builds notebooks/step4_simulation.ipynb (run: python src/build_step4_notebook.py)."""
import nbformat as nbf
from pathlib import Path

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = []

cells.append(md("""# Step 4 - Simulation: test the method on fake data where we know the answer
**Project:** NFL Big Data Bowl 2027 - Does Combine tracking predict WR performance beyond the 40?

**Plain-language idea.** Before asking the real data a question, we ask: *if the answer were known, would this pipeline find it?*
We make up receivers whose true skill we control, push them through the pipeline, and count how often it gets the right answer.
A null result only means something if we know the pipeline could have detected an effect.

**Methods you will meet here**
- **False-positive rate**: how often the test says "tracking helps" when we built a world where it does not. Should be about 5%.
- **Power**: how often the test finds an effect we planted. **Minimum detectable effect (MDE)** is the smallest effect found 80% of the time.
- **Permutation test**: shuffle the tracking numbers across players so any real link is destroyed, and see how big an improvement appears by chance.
- **Confidence-interval coverage**: a 95% interval should contain the truth in about 95% of simulated runs.
- **Jackknife**: refit with each player removed in turn; how much the answer moves measures its uncertainty.
- **Precision weights**: give a receiver with more routes more say in the fit.

**What is real and what is fake.** Real: each player's Combine numbers, routes per game and draft class. Fake: every skill value and every residual.
**The real link between the Combine and real skill is never used**, so this notebook cannot reveal the final answer.

**Rules fixed before running** (in `PLAN.md`): the options and permutation schemes below, the false-positive limit of 0.064, and the choice rule in 4e."""))

cells.append(code("""from pathlib import Path
import time
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import OrdinalEncoder

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
OUT_DIR = ROOT / "out"
DATA_DIR = ROOT / "raw_data" / "nfl-big-data-bowl-2027"

REPS = 1000           # simulated datasets per scenario; a false-positive rate then has SE about 0.007
PERMS = 199           # shuffles per dataset (enough to estimate a rejection rate across many datasets)
CHAIN_REPS = 30       # full reruns of Stage 1 on planted data (each is 5 boosting fits)

# Step 3 estimates. S2_NAIVE is the within-player ANOVA noise (route noise + game noise).
T2, S2, S2_NAIVE, K_REAL, MIN_ROUTES = 0.0124, 4.051, 3.017, 326.0, 327
T2_LOW, T2_HIGH = 0.0044, 0.0206      # 95% interval for T2

d = pd.read_csv(OUT_DIR / "wr_routes_resid.csv")
gs = d.groupby(["nfl_id", "game_id"]).size().rename("m").reset_index()
ids = np.sort(gs.nfl_id.unique())
pid = np.searchsorted(ids, gs.nfl_id)          # player index of each player-game
m = gs.m.to_numpy(float)                       # routes in each player-game
n = np.bincount(pid, m)
# Step 3's s2 averages players equally, so its game-size factor is the mean of each player's own route-weighted game size:
#   S2 = route + c * game    and    S2_NAIVE = route + game
c = np.mean(np.bincount(pid, m ** 2) / n)
S2_GAME = (S2 - S2_NAIVE) / (c - 1)
S2_ROUTE = S2_NAIVE - S2_GAME
print(f"players {len(ids)} | player-games {len(m)} | routes {int(m.sum())} | c {c:.2f} | route variance {S2_ROUTE:.3f} | game variance {S2_GAME:.4f} (SD {np.sqrt(S2_GAME):.3f} yd)")"""))

cells.append(md("""## 4a. The fake world
Each simulated receiver has a true skill built from three parts, so that its variance always equals the Step 3 estimate:

`skill = SD * ( sqrt(f0) * forty + sqrt(f) * extra + sqrt(1 - f0 - f) * luck-of-talent )`

- `forty` is the real standardized official 40. `f0` is the share of true skill that the 40 explains.
- `extra` is the part of the tracking metrics that height, weight and the 40 **cannot** explain. `f` is the share of true skill it explains. **This is the effect we are hunting.**
- The last part is random talent unrelated to the Combine.

Each route then gets game noise and route noise, sized from Step 3. Only a player's route counts per game come from real data."""))

cells.append(code("""cr = pd.read_csv(DATA_DIR / "combine_results.csv").set_index("nfl_id")
feat = pd.read_csv(OUT_DIR / "forty_attempt_features.csv")
tr = feat[feat.qc_ok].groupby("nfl_id")[["peak_speed", "t10to30"]].mean()
Z = pd.DataFrame(index=ids).join(cr[["draft_year", "combine_height", "combine_weight", "forty"]]).join(tr)
comp = Z.drop(columns="draft_year").notna().all(axis=1).to_numpy()      # complete Combine record
cols = ["combine_height", "combine_weight", "forty", "peak_speed", "t10to30"]
Zs = (Z[cols] - Z.loc[comp, cols].mean()) / Z.loc[comp, cols].std()
X0 = np.c_[np.ones(len(ids)), Zs[cols[:3]].to_numpy()]     # M0: intercept, height, weight, forty
T = Zs[cols[3:]].to_numpy()                                # the block M1 adds
cls = Z.draft_year.to_numpy()

composite = T[comp, 0] - T[comp, 1]                        # fast = high peak speed, low t10to30
beta = np.linalg.lstsq(X0[comp], composite, rcond=None)[0]
extra = np.zeros(len(ids)); extra[comp] = composite - X0[comp] @ beta
extra[comp] /= extra[comp].std()
forty_z = np.zeros(len(ids)); forty_z[comp] = X0[comp, 3]
print("complete players:", int(comp.sum()), "| share of the tracking composite that M0 explains:", round(1 - (composite - X0[comp] @ beta).var() / composite.var(), 3))

def simulate(f0, f, t2, rng):
    z = rng.normal(size=len(ids))
    skill = np.sqrt(t2) * z                                 # incomplete players still feed Stage 2
    skill[comp] = np.sqrt(t2) * (np.sqrt(f0) * forty_z[comp] + np.sqrt(f) * extra[comp] + np.sqrt(1 - f0 - f) * z[comp])
    s = m * (skill[pid] + rng.normal(0, np.sqrt(S2_GAME), len(m))) + np.sqrt(m * S2_ROUTE) * rng.normal(size=len(m))
    return skill, s                                         # s = summed residual of each player-game"""))

cells.append(md("""## 4b. The pipeline under test
**Stage 2** is the same game-split estimator as Step 3, vectorized. Each simulated dataset re-estimates `t2`, `s2` and `k`, because the real analysis has to estimate them too.

**Stage 3** fits M0 and M1 with leave-one-draft-class-out and compares them: `delta R^2 = (SSE of M0 - SSE of M1) / total SS`, all out of fold.

Four analysis options are compared:

| Option | Players | Target | Weights |
|---|---|---|---|
| A (plan as written) | at least 327 routes | shrunken skill | none |
| B | at least 20 routes | shrunken skill | none |
| C | at least 20 routes | shrunken skill | `n/(n+k)` |
| D | at least 20 routes | raw mean residual | `1/(t2 + s2/n)` |

And two ways of shuffling:
- **block:** shuffle the tracking columns across players. This also destroys their 0.83-0.90 correlation with the 40, so the shuffled world may not look like a true null.
- **residualized:** keep the part of tracking that M0 explains, and shuffle only the remainder. The correlation with the 40 survives."""))

cells.append(code("""def stage2(s, rng, splits=10):
    t2s, s2s = [], []
    for _ in range(splits):
        a = rng.random(len(m)) < 0.5
        na, nb = np.bincount(pid, m * a, len(ids)), np.bincount(pid, m * ~a, len(ids))
        sa, sb = np.bincount(pid, s * a, len(ids)), np.bincount(pid, s * ~a, len(ids))
        ok = (na > 0) & (nb > 0)
        A, B, wt = sa[ok] / na[ok], sb[ok] / nb[ok], 1 / (1 / na[ok] + 1 / nb[ok])
        ma, mb = np.average(A, weights=wt), np.average(B, weights=wt)
        t2s.append(np.average((A - ma) * (B - mb), weights=wt))
        s2s.append(np.mean((A - B - (ma - mb)) ** 2 * wt))
    return np.mean(t2s), np.mean(s2s)

def oof(Xb, y, w, c):
    # leave-one-class-out predictions; Xb may carry a leading batch axis, so all permutations are fit at once
    pred = np.empty(Xb.shape[:-1])
    for yr in np.unique(c):
        te, trn = c == yr, c != yr
        A = Xb[..., trn, :]
        At = A.swapaxes(-1, -2) * w[trn]
        b = np.linalg.solve(At @ A, (At @ y[trn])[..., None])
        pred[..., te] = (Xb[..., te, :] @ b)[..., 0]
    return pred

def oof_batch(X, y, W, c):
    # same as oof, but W holds one weight vector per fit
    pred = np.empty((len(W), len(y)))
    for yr in np.unique(c):
        te, trn = c == yr, c != yr
        A = X[trn]
        At = A.T[None] * W[:, None, trn]
        XtX = At @ A + 1e-8 * np.eye(X.shape[1])       # dropping a player can leave a nearly singular fit
        pred[:, te] = np.linalg.solve(XtX, (At @ y[trn])[..., None])[..., 0] @ X[te].T
    return pred

def stage3(Xo, Tb, y, w, c, rng):
    N = len(y)
    M1 = np.c_[Xo, Tb]
    e0, e1 = (y - oof(Xo, y, w, c)) ** 2, (y - oof(M1, y, w, c)) ** 2
    sst = (w * (y - np.average(y, weights=w)) ** 2).sum()
    sse0 = (w * e0).sum()
    delta = (sse0 - (w * e1).sum()) / sst

    perms = rng.permuted(np.tile(np.arange(N), (PERMS, 1)), axis=1)
    X_b = np.broadcast_to(Xo, (PERMS, *Xo.shape))
    Xw = Xo.T * w
    fit = Xo @ np.linalg.solve(Xw @ Xo, Xw @ Tb)
    ps = {}
    for name, Tp in (("block", Tb[perms]), ("resid", fit + (Tb - fit)[perms])):
        ep = (y - oof(np.concatenate([X_b, Tp], axis=2), y, w, c)) ** 2
        dp = (sse0 - (w * ep).sum(axis=1)) / sst
        ps[name] = (1 + (dp >= delta).sum()) / (PERMS + 1)

    W = (1 - np.eye(N)) * w                            # row i = everyone except player i
    e0j, e1j = (y - oof_batch(Xo, y, W, c)) ** 2, (y - oof_batch(M1, y, W, c)) ** 2
    ybar = (W * y).sum(axis=1, keepdims=True) / W.sum(axis=1, keepdims=True)
    dj = (W * (e0j - e1j)).sum(axis=1) / (W * (y - ybar) ** 2).sum(axis=1)
    se = np.sqrt((N - 1) / N * ((dj - dj.mean()) ** 2).sum())
    lo, hi = delta - 1.96 * se, delta + 1.96 * se
    return delta, ps["block"], ps["resid"], lo, hi

def one_run(f0, f, t2_true, rng):
    skill, s = simulate(f0, f, t2_true, rng)
    t2, s2 = stage2(s, rng)
    t2 = max(t2, 1e-4)                                 # a negative estimate would mean 'shrink everyone to zero'
    k = s2 / t2
    raw = np.bincount(pid, s, len(ids)) / n
    shrink = n / (n + k)
    wide, strict = comp & (n >= 20), comp & (n >= MIN_ROUTES)
    opts = {"A": (strict, shrink * raw, np.ones(len(ids))), "B": (wide, shrink * raw, np.ones(len(ids))),
            "C": (wide, shrink * raw, shrink), "D": (wide, raw, 1 / (t2 + s2 / n))}
    out = []
    for name, (sel, y, w) in opts.items():
        out.append((name, *stage3(X0[sel], T[sel], y[sel], w[sel], cls[sel], rng), t2, s2))
    return out

t0 = time.time(); r = one_run(0, 0, T2, np.random.default_rng(1)); print(f"one dataset: {time.time() - t0:.3f} s")
pd.DataFrame(r, columns=["option", "delta_r2", "p_block", "p_resid", "ci_lo", "ci_hi", "t2_hat", "s2_hat"]).round(3)"""))

cells.append(md("""## 4c. Run the worlds
- **World 1 (nothing):** no part of true skill comes from the Combine. M1 should not beat M0.
- **World 2 (only the 40):** the 40 explains 25% of true skill, and tracking adds nothing beyond it. This is the dangerous one: tracking correlates with the 40, so a flawed test would credit tracking with the 40's signal.
- **World 3 (real extra effect):** the 40 explains 10%, and tracking explains a further `f` of true skill. Runs over a grid of `f`.

**True skill is what `f` describes, not the noisy score.** `f = 0.20` means tracking explains 20% of true skill, about a correlation of 0.45 between skill and the extra tracking information."""))

cells.append(code("""FS = [0.05, 0.10, 0.20, 0.30, 0.50, 0.70]
SCEN = [("world1", 0.0, 0.0, T2), ("world2", 0.25, 0.0, T2)] + [(f"world3_f{f:.2f}", 0.10, f, T2) for f in FS]
SCOLS = ["option", "delta_r2", "p_block", "p_resid", "ci_lo", "ci_hi", "t2_hat", "s2_hat"]

def run_scenarios(scen, reps):
    rows = []
    for i, (name, f0, f, t2) in enumerate(scen):
        rng = np.random.default_rng([362, i, int(t2 * 1e4)]); t0 = time.time()
        for rep in range(reps):
            rows += [(name, f, t2, rep, *r) for r in one_run(f0, f, t2, rng)]
        print(f"{name}: {time.time() - t0:.0f} s", flush=True)
    return pd.DataFrame(rows, columns=["scenario", "f", "t2_true", "rep", *SCOLS])

sims = run_scenarios(SCEN, REPS)
sims.to_csv(OUT_DIR / "sim_results.csv", index=False)
print("simulator check, world 1 means: t2", round(sims[sims.scenario == "world1"].t2_hat.mean(), 4), "(target", T2, ") | s2", round(sims[sims.scenario == "world1"].s2_hat.mean(), 3), "(target", S2, ")")"""))

cells.append(md("""## 4d. Did the pipeline behave?
Reading the table:
- `mean_delta`: average out-of-fold delta R^2. A value slightly **below** zero under no effect is expected: fitting two extra coefficients on a small sample costs some accuracy.
- `rej_block`, `rej_resid`: share of runs with p < 0.05. In worlds 1 and 2 this is the **false-positive rate**; in world 3 it is **power**.
- `coverage`: how often the 95% interval contains that scenario's mean delta R^2. Target 0.95.

**How the interval is built: delete-one-player jackknife.** Remove one player, redo the whole leave-one-class-out fit, and see how much delta R^2 moves. The spread of those moves gives a standard error.
Two bootstraps failed on the way here. Reusing fixed out-of-fold errors ignored coefficient uncertainty (coverage 75-90%, too narrow). Refitting on resamples gave coverage near 100%, far too wide, because resampling thins out already small training folds."""))

cells.append(code("""def summarize(s):
    g = s.groupby(["scenario", "option"])
    t = g.agg(f=("f", "first"), mean_delta=("delta_r2", "mean"), sd_delta=("delta_r2", "std"),
              rej_block=("p_block", lambda x: (x < 0.05).mean()), rej_resid=("p_resid", lambda x: (x < 0.05).mean()))
    truth = g.delta_r2.transform("mean")
    t["coverage"] = ((s.ci_lo <= truth) & (truth <= s.ci_hi)).groupby([s.scenario, s.option]).mean()
    return t
summ = summarize(sims)
summ.to_csv(OUT_DIR / "sim_summary.csv")
summ.round(4)"""))

cells.append(md("""## 4e. Apply the choice rule
Fixed before running:
1. Keep option and scheme pairs with a false-positive rate of at most **0.064** (5% + 2 SE) in **both** world 1 and world 2.
2. Among those, take the highest power at `f = 0.20`.
3. Power gaps within 0.03 count as ties. Ties go to the option closest to the plan (A, then B, C, D), and to block over residualized."""))

cells.append(code("""FP_MAX, TIE = 0.064, 0.03
rows = []
for opt in "ABCD":
    for sch in ("block", "resid"):
        c = f"rej_{sch}"
        rows.append({"option": opt, "scheme": sch, "fp_world1": summ.loc[("world1", opt), c], "fp_world2": summ.loc[("world2", opt), c],
                     "power_f20": summ.loc[("world3_f0.20", opt), c]})
ch = pd.DataFrame(rows)
ch["qualifies"] = (ch.fp_world1 <= FP_MAX) & (ch.fp_world2 <= FP_MAX)
q = ch[ch.qualifies]
CHOSEN = None
if len(q):
    CHOSEN = q[q.power_f20.round(3) >= round(q.power_f20.max() - TIE, 3)].iloc[0]      # rows are already in plan order
    print("chosen:", CHOSEN.option, "+", CHOSEN.scheme)
else:
    print("NO PAIR QUALIFIES: fix the pipeline before Step 5")
ch.round(3)"""))

cells.append(md("""## 4f. Minimum detectable effect
The smallest `f` with 80% power (interpolated between grid points), for every option, using the chosen permutation scheme. The chart shows the same thing."""))

cells.append(code("""SCH = CHOSEN.scheme if CHOSEN is not None else "resid"
col = f"rej_{SCH}"
def mde(p, fs):
    if p.max() < 0.8: return np.nan
    return float(np.interp(0.8, np.maximum.accumulate(p), fs))
w3 = summ[summ.index.get_level_values(0).str.startswith("world3")].reset_index()
pw = w3.pivot(index="f", columns="option", values=col)
dl = w3.pivot(index="f", columns="option", values="mean_delta")
print("power by f:"); print(pw.round(3).to_string())
print("\\nmean delta R2 by f:"); print(dl.round(4).to_string())
print("\\nminimum detectable f at 80% power:", {o: (None if np.isnan(mde(pw[o].to_numpy(), pw.index.to_numpy())) else round(mde(pw[o].to_numpy(), pw.index.to_numpy()), 3)) for o in pw})

COL = {"A": "#2a78d6", "B": "#eb6834", "C": "#1baf7a", "D": "#6250d6"}
LBL = {"A": "A: 327+ routes", "B": "B: 20+ routes", "C": "C: 20+, weighted", "D": "D: 20+, raw + weights"}
fig, ax = plt.subplots(figsize=(7.5, 4.2), facecolor="#fcfcfb"); ax.set_facecolor("#fcfcfb")
for o in pw:
    ax.plot(pw.index, pw[o], "-o", color=COL[o], lw=2, ms=6, label=LBL[o])
ax.axhline(0.8, color="#52514e", lw=1, ls="--"); ax.text(0.055, 0.815, "80% power", color="#52514e", fontsize=9)
ax.set_xlabel("share of true skill explained by tracking beyond M0 (f)"); ax.set_ylabel("share of runs detecting it")
ax.set_ylim(0, 1.02); ax.set_title(f"Power of the Stage 3 test ({SCH} permutation)", color="#0b0b0b", loc="left")
ax.grid(axis="y", color="#e6e5e0", lw=0.8); ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False, loc="lower right")
plt.tight_layout(); plt.savefig(OUT_DIR / "sim_power.png", dpi=130); plt.show()"""))

cells.append(md("""## 4g. What if true skill varies more or less than we think?
Step 3 gave an interval for `t2`, not a single value. Rerun at both ends. Skill is harder to find if the low end is true."""))

cells.append(code("""scen2 = [(f"t2low_f{f:.2f}", 0.10, f, T2_LOW) for f in (0.20, 0.50, 0.70)] + [(f"t2high_f{f:.2f}", 0.10, f, T2_HIGH) for f in (0.20, 0.50, 0.70)]
scen2 += [("t2low_world2", 0.25, 0.0, T2_LOW), ("t2high_world2", 0.25, 0.0, T2_HIGH)]
sims2 = run_scenarios(scen2, REPS // 2)
summ2 = summarize(sims2)
summ2.to_csv(OUT_DIR / "sim_summary_t2.csv")
summ2.round(4)"""))

cells.append(md("""## 4h. Full chain: does Stage 1 swallow planted skill?
So far we skipped Stage 1 and assumed residuals are clean. The real risk: Stage 1 never sees player identity, but it does see context, and context can stand in for a player. If fast receivers run more go routes, a model of separation could credit the *route* with some of the *receiver's* skill.

So here we use the **real plays**, keep their real context, set separation to `Stage 1 expected value + planted skill + noise`, refit the whole Stage 1, and regress each player's estimated mean residual on planted skill. **A slope near 1 means skill passes through. Well below 1 means Stage 1 is absorbing it.**

This cannot catch one thing: here the planted skill does not change the context. In real games defenders play faster receivers with more cushion, which is why `PLAN.md` adds a Stage 1 refit without cushion as a Step 5 sensitivity."""))

cells.append(code("""CAT = ["lined_up_position", "route_ran", "team_coverage_man_zone", "team_coverage_type", "receiver_alignment",
       "offense_formation", "in_motion_at_ball_snap", "play_direction", "down", "quarter"]
NUM = ["cushion", "yards_to_go", "yards_to_end_zone", "score_diff", "team_win_prob"]
Xc = d[CAT + NUM].copy()
Xc[CAT] = Xc[CAT].apply(lambda c: c.map(lambda v: v if pd.isna(v) else str(v)))
Xc[CAT] = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-2).fit_transform(Xc[CAT].astype(object))
is_cat = [True] * len(CAT) + [False] * len(NUM)
gid = d.groupby(["nfl_id", "game_id"]).ngroup().to_numpy()
pi = np.searchsorted(ids, d.nfl_id); groups = d.nfl_id.to_numpy()

rng = np.random.default_rng(3621); slopes, slopes_oracle = [], []
for rep in range(CHAIN_REPS):
    t0 = time.time()
    skill, _ = simulate(0.10, 0.50, T2, rng)
    noise = rng.normal(0, np.sqrt(S2_GAME), gid.max() + 1)[gid] + rng.normal(0, np.sqrt(S2_ROUTE), len(d))
    y = d.expected_sep.to_numpy() + skill[pi] + noise
    p = np.zeros(len(d))
    for trn, te in GroupKFold(n_splits=5).split(Xc, y, groups):
        h = HistGradientBoostingRegressor(max_depth=4, learning_rate=0.05, max_iter=300, l2_regularization=1.0, categorical_features=is_cat, random_state=0)
        p[te] = h.fit(Xc.iloc[trn], y[trn]).predict(Xc.iloc[te])
    est = np.bincount(pi, y - p, len(ids)) / n
    oracle = np.bincount(pi, y - d.expected_sep.to_numpy(), len(ids)) / n       # the 'perfect Stage 1' comparison
    slopes.append(np.polyfit(skill, est, 1, w=np.sqrt(n))[0]); slopes_oracle.append(np.polyfit(skill, oracle, 1, w=np.sqrt(n))[0])
    print(f"rep {rep}: slope {slopes[-1]:.3f} (perfect Stage 1 {slopes_oracle[-1]:.3f}), {time.time() - t0:.0f} s", flush=True)
se = np.std(slopes, ddof=1) / np.sqrt(CHAIN_REPS)
print(f"mean slope {np.mean(slopes):.3f} +/- {se:.3f} SE | perfect Stage 1 {np.mean(slopes_oracle):.3f}")"""))

cells.append(md("""## What this step decided
- **The test is honest.** With option D and block shuffling, false positives were 4.6% in world 1 and 5.9% in world 2. Tracking did not get credit for the 40's signal.
  In worlds 1 and 2, mean delta R^2 is about -0.07, not 0. That is the cost of fitting two extra coefficients on a small sample, so a slightly negative real result is what "no effect" looks like.
- **Analysis chosen by the pre-set rule: option D with block permutation.** Players with at least 20 routes (n = 69), target = raw mean residual, weights `1/(t2 + s2/n)`, least squares.
  D beat B by 0.035 at `f = 0.20`, just outside the 0.03 tie margin. An earlier run of this simulation put them level, so treat D and B as practically equal.
- **The plan's 327-route rule is dropped.** Option A failed the false-positive limit in world 2 (7.7%, limit 6.4%) and had much less power (0.22 vs 0.46 at `f = 0.20`).
- **What n = 69 can detect:** 80% power needs `f` of about 0.43 (0.43 to 0.46 across runs). Tracking would have to explain over 40% of true skill beyond size and the 40, a correlation of about 0.66. That is a large effect.
  At `f = 0.10` power is only about 21%. **So a null result rules out a large effect, not a modest one.** If true skill variance is at the low end of the Step 3 interval, power stays below 80% even at `f = 0.70`.
- **Stage 1 does not swallow skill:** slope 1.03 +/- 0.02, the same as a perfect Stage 1 (1.01). This check does not cover the cushion problem, which is a Step 5 sensitivity.
- **Failed check, not fixed:** the 95% interval target was not met. Three methods were tried, and we stopped there rather than shopping for one that passes: fixed-error bootstrap 75-90%, refit bootstrap about 100%, jackknife about 99.5%.
  We keep the jackknife because it errs on the safe side, with a standard error about 1.4 times the true spread. Intervals are conservative, so the **permutation test, not the interval, decides**.
- **Simulator limits:** normal noise, and noise per route 2% below the real value (3.96 vs 4.05), so power is very slightly optimistic. Fixing a noise-calibration bug and an interval bug along the way is logged in `PLAN.md`.
- Saved: `out/sim_results.csv`, `out/sim_summary.csv`, `out/sim_summary_t2.csv`, `out/sim_power.png`. No real Combine-vs-skill result was computed."""))

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}})
out_dir = Path(__file__).resolve().parent.parent / "notebooks"
out_dir.mkdir(exist_ok=True)
(out_dir / "step4_simulation.ipynb").write_text(nbf.writes(nb), encoding="utf-8")
print("wrote notebook with", len(cells), "cells")
