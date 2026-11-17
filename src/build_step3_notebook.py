"""Builds notebooks/step3_skill_score.ipynb (run: python src/build_step3_notebook.py)."""
import nbformat as nbf
from pathlib import Path

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = []

cells.append(md("""# Step 3 - Stage 2: the shrunken skill score
**Project:** NFL Big Data Bowl 2027 - Does Combine tracking predict WR performance beyond the 40?

**Plain-language idea.** Step 2 gave every route a residual (actual - expected separation). Averaging a receiver's residuals gives a first guess at his skill,
but a receiver with 20 routes can look great by luck. So we ask two questions:
1. How much of the spread between receivers is **real and persistent**, and how much is noise?
2. Given that, how far should each receiver's average be pulled toward average?

**Methods you will meet here**
- **Split-half across games**: if a receiver is good in one random half of his games, is he also good in the other half? Luck does not repeat, so agreement between halves measures persistent effects.
- **Shrinkage / empirical Bayes**: `skill = n/(n+k) * mean residual`, where `k = noise variance / true variance`. Few routes means a big pull toward zero; many routes means the average is mostly kept.
- **Bootstrap**: resample players to see how uncertain our estimates are.

**Rules fixed before running** (in `PLAN.md`): the game-split estimate is primary; minimum routes = smallest n with `n/(n+k) >= 0.50`;
if the 95% interval for true variance includes 0, the skill score is not shown to be a stable trait, and we say so.
**No Combine feature is used anywhere in this notebook**, so nothing here can be tuned toward the final answer."""))

cells.append(code("""from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
OUT_DIR = ROOT / "out"
df = pd.read_csv(OUT_DIR / "wr_routes_resid.csv")      # made by the Step 2 notebook
RNG = np.random.default_rng(362)
P = df.groupby("nfl_id").agg(n=("resid", "size"), mean_resid=("resid", "mean"), n_games=("game_id", "nunique"), draft_year=("draft_year", "first"))
print("players:", len(P), "| routes:", int(P.n.sum()), "| grand mean residual:", round(df.resid.mean(), 4))
P[["n", "n_games", "mean_resid"]].describe().round(3)"""))

cells.append(md("""## 3a. The naive estimate (for comparison only)
A classic one-way ANOVA splits residual variance into between-player and within-player parts. It assumes every route is an independent draw.
That is false here: routes in one game share a QB, a defense and a game plan. So a good or bad game looks like player skill, and this estimate of true variance is probably **too high**."""))

cells.append(code("""def anova_t2(frame):
    g = frame.groupby("nfl_id").resid
    n, m = g.size().to_numpy(), g.mean().to_numpy()
    N, K, gm = n.sum(), len(n), frame.resid.mean()
    msb = (n * (m - gm) ** 2).sum() / (K - 1)
    msw = ((frame.resid - g.transform("mean")) ** 2).sum() / (N - K)
    n0 = (N - (n ** 2).sum() / N) / (K - 1)
    return (msb - msw) / n0, msw

t2_naive, s2_naive = anova_t2(df)
print(f"naive: true variance t2 = {t2_naive:.4f} (SD {np.sqrt(max(t2_naive, 0)):.3f} yd), noise per route s2 = {s2_naive:.3f}, k = {s2_naive / t2_naive:.1f}")"""))

cells.append(md("""## 3b. The primary estimate: split each player's games
Randomly put each of a player's **games** into half A or half B, and compute his mean residual in each.
- **True variance `t2`** = the covariance of the two half means across players. Noise in A is unrelated to noise in B, so only persistent effects survive.
- **Noise per route `s2`** comes from how far apart the two halves are: `Var(A - B) = s2 * (1/nA + 1/nB)`. Because the halves are whole games, game-level noise is counted as noise.

Any single split is arbitrary, so we repeat it 500 times and average. Players are weighted by how much data they have (`w = 1 / (1/nA + 1/nB)`)."""))

cells.append(code("""# sufficient stats per (player, game): routes and sum of residuals
gs = df.groupby(["nfl_id", "game_id"]).resid.agg(n="size", s="sum").reset_index()
players = {pid: (g.n.to_numpy(float), g.s.to_numpy()) for pid, g in gs.groupby("nfl_id") if len(g) >= 2}
print("players with at least 2 games:", len(players))

def one_split(rng, ids):
    A, B, wt = [], [], []
    for pid in ids:
        n, s = players[pid]
        mask = rng.random(len(n)) < 0.5
        if mask.all() or not mask.any():      # a half came out empty
            continue
        na, nb = n[mask].sum(), n[~mask].sum()
        A.append(s[mask].sum() / na); B.append(s[~mask].sum() / nb); wt.append(1 / (1 / na + 1 / nb))
    A, B, wt = map(np.array, (A, B, wt))
    ma, mb = np.average(A, weights=wt), np.average(B, weights=wt)
    t2 = np.average((A - ma) * (B - mb), weights=wt)
    s2 = np.mean((A - B - (ma - mb)) ** 2 * wt)      # E[(A-B)^2] = s2/w
    return t2, s2

def estimate(ids, reps, rng):
    r = np.array([one_split(rng, ids) for _ in range(reps)])
    return r[:, 0].mean(), r[:, 1].mean()

ids = list(players)
t2, s2 = estimate(ids, 500, RNG)
k = s2 / t2 if t2 > 0 else np.inf
print(f"game-split: true variance t2 = {t2:.4f} (SD {np.sqrt(max(t2, 0)):.3f} yd), noise per route s2 = {s2:.3f}, k = {k:.1f}")
print(f"naive was:  t2 = {t2_naive:.4f}, s2 = {s2_naive:.3f}, k = {s2_naive / t2_naive:.1f}")"""))

cells.append(md("""## 3c. How sure are we? Bootstrap the players
Resample the players with replacement 1,000 times and re-estimate. This is the **stop-rule** check: if the 95% interval for `t2` includes 0, we have not shown that receivers differ persistently at all."""))

cells.append(code("""boot = []
for _ in range(1000):
    samp = list(RNG.choice(ids, size=len(ids), replace=True))
    boot.append(estimate(samp, 5, RNG))
boot = np.array(boot)
lo, hi = np.percentile(boot[:, 0], [2.5, 97.5])
pos = boot[:, 0] > 0
k_lo, k_hi = np.percentile(boot[pos, 1] / boot[pos, 0], [2.5, 97.5])
print(f"t2 95% interval: {lo:.4f} to {hi:.4f} | SD of true skill: {np.sqrt(max(lo, 0)):.3f} to {np.sqrt(max(hi, 0)):.3f} yd")
print(f"k 95% interval (over {pos.mean():.1%} of resamples with t2 > 0): {k_lo:.0f} to {k_hi:.0f}")
print("STOP RULE TRIGGERED: interval includes 0" if lo <= 0 else "stop rule not triggered: interval excludes 0")"""))

cells.append(md("""## 3d. Build the score, and the minimum-routes rule
`B = n/(n+k)` is how much of a player's own average we keep (his expected reliability). `posterior SD = sqrt(t2 * (1 - B))` is the remaining uncertainty about his skill.
Minimum routes: the smallest n where `n/(n+k) >= 0.50`, which is simply `n >= k`."""))

cells.append(code("""P["shrink"] = P.n / (P.n + k)
P["skill"] = P.shrink * P.mean_resid
P["post_sd"] = np.sqrt(t2 * (1 - P.shrink))
MIN_ROUTES = int(np.ceil(k))
P["meets_min"] = P.n >= MIN_ROUTES
P.round(4).to_csv(OUT_DIR / "wr_skill_scores.csv")
print("minimum routes (rule n >= k):", MIN_ROUTES, "| players meeting it:", int(P.meets_min.sum()), "of", len(P))
print("by draft class:", P[P.meets_min].draft_year.value_counts().sort_index().to_dict())
print("SD of raw mean residual:", round(P.mean_resid.std(), 3), "| SD of shrunken skill:", round(P.skill.std(), 3))

fig, ax = plt.subplots(1, 2, figsize=(9, 4))
sc = ax[0].scatter(P.mean_resid, P.skill, c=np.log10(P.n), s=16, cmap="viridis")
lim = [P.mean_resid.min(), P.mean_resid.max()]; ax[0].plot(lim, lim, "k--", lw=1)
ax[0].set_xlabel("raw mean residual (yd)"); ax[0].set_ylabel("shrunken skill (yd)"); ax[0].set_title("Shrinkage")
plt.colorbar(sc, ax=ax[0], label="log10(routes)")
ns = np.arange(1, 1400); ax[1].plot(ns, ns / (ns + k)); ax[1].axhline(0.5, color="k", ls="--", lw=1)
ax[1].set_xlabel("routes"); ax[1].set_ylabel("expected reliability n/(n+k)"); ax[1].set_title(f"k = {k:.0f}")
plt.tight_layout(); plt.savefig(OUT_DIR / "skill_shrinkage.png", dpi=130); plt.show()
P.sort_values("n", ascending=False).head(8).round(3)"""))

cells.append(md("""## 3e. Does the score repeat? (split-half reliability)
Average many random game splits, correlate half A with half B across players, then apply Spearman-Brown to get the reliability of the full-sample score.
**This is the ceiling.** A Combine metric cannot correlate with the score above `sqrt(reliability of score * reliability of metric)`."""))

cells.append(code("""def split_r(ids_use, rng):
    A, B = [], []
    for pid in ids_use:
        n, s = players[pid]
        mask = rng.random(len(n)) < 0.5
        if mask.all() or not mask.any():
            continue
        A.append(s[mask].sum() / n[mask].sum()); B.append(s[~mask].sum() / n[~mask].sum())
    return np.corrcoef(A, B)[0, 1]

use = [p for p in ids if P.n[p] >= MIN_ROUTES and P.n_games[p] >= 2]
r = np.mean([split_r(use, RNG) for _ in range(500)])
sb = 2 * r / (1 + r)
print(f"players used: {len(use)} | mean split-half r = {r:.3f} | Spearman-Brown reliability = {sb:.3f}")
for name, rel in [("peak_speed", 0.941), ("t10to30", 0.931)]:   # WR values from Step 1
    print(f"ceiling on correlation with {name}: sqrt({sb:.2f} * {rel}) = {np.sqrt(max(sb, 0) * rel):.2f}")"""))

cells.append(md("""## 3f. Three cautions about what the score means
1. **Year to year:** does it carry over between seasons? This is a harder test than split-half, because it spans an off-season.
2. **Teammates:** rookies on the same team share a QB and scheme. If teammates' scores correlate, some of the "skill" belongs to the team. Note that teammates also run on the same plays.
3. **Playing time:** if receivers with fewer routes have lower residuals, shrinking them toward *average* flatters them.

We also test the idea from Step 0 that the dropped plays hurt weak receivers: do receivers with higher drop rates have lower scores?"""))

cells.append(code("""from scipy import stats
ps = df.groupby(["nfl_id", "season"]).resid.agg(["mean", "size"]).reset_index()
ps = ps[ps["size"] >= 50]
a = ps.merge(ps.assign(season=ps.season - 1), on=["nfl_id", "season"], suffixes=("_y1", "_y2"))
print(f"1. consecutive seasons, both >=50 routes: pairs = {len(a)}, players = {a.nfl_id.nunique()}, r = {a.mean_y1.corr(a.mean_y2):.3f}, Spearman = {stats.spearmanr(a.mean_y1, a.mean_y2)[0]:.3f}")

pts = df.groupby(["season", "team_abbr", "nfl_id"]).resid.agg(["mean", "size"]).reset_index()
pts = pts[pts["size"] >= 50]
pairs = pts.merge(pts, on=["season", "team_abbr"], suffixes=("_a", "_b"))
pairs = pairs[pairs.nfl_id_a < pairs.nfl_id_b]
sym = np.r_[pairs.mean_a, pairs.mean_b], np.r_[pairs.mean_b, pairs.mean_a]     # symmetric: neither teammate is 'first'
print(f"2. teammate pairs, both >=50 routes: pairs = {len(pairs)}, teams-seasons = {pairs.groupby(['season', 'team_abbr']).ngroups}, r = {np.corrcoef(*sym)[0, 1]:.3f}")

q = P[P.n >= 20]
print(f"3. Spearman(routes, raw mean residual), players >=20 routes: rho = {stats.spearmanr(q.n, q.mean_resid)[0]:.3f}, p = {stats.spearmanr(q.n, q.mean_resid)[1]:.3f}, n = {len(q)}")

d = pd.read_csv(OUT_DIR / "wr_drop_rate.csv").set_index("nfl_id")
m = P[P.meets_min].join(d.drop_rate)
print(f"4. Spearman(drop rate, skill), players meeting minimum: rho = {stats.spearmanr(m.drop_rate, m.skill)[0]:.3f}, p = {stats.spearmanr(m.drop_rate, m.skill)[1]:.3f}, n = {len(m)}")"""))

cells.append(md("""## What this step decided
- **Receivers do differ persistently, but only slightly.** True skill SD is about 0.11 yd (95% interval 0.07 to 0.14), against about 2 yd of noise per route. The stop rule was not triggered.
- **Game-level noise was real:** noise per route is 4.05 by game split vs 3.02 assuming independent routes, so the naive `k` of 196 was too optimistic. We use **k = 326** (95% interval 190 to 970).
- **The score repeats moderately:** split-half reliability is 0.58 among the 32 players with at least 327 routes. The ceiling on correlation with either tracking metric is about 0.74, so the score is not the main barrier.
- **Year to year:** r = 0.48 (Spearman 0.38) over 55 season pairs from 39 players. The pairs are not independent.
- **Cautions:** no evidence of teammate contamination (r = 0.05, 66 pairs, all rookies, so this is a weak test) and no evidence that low-route players are worse (rho = -0.10).
  The drop rate does not support the flattening idea from Step 0 (rho = +0.14, p = 0.45, n = 32), though QB and line effects are mixed in.
- **Open problem:** the pre-set minimum (327 routes) leaves 29 players with a complete Combine record, only 2 from 2025, so leave-one-class-out testing cannot run under it.
  The alternative is to keep players with at least 20 routes (69 complete) and weight them by precision. Step 4 compares the two on **synthetic data**, before any real Stage 3 result.
- Saved: `out/wr_skill_scores.csv`. It contains no Combine data."""))

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}})
out_dir = Path(__file__).resolve().parent.parent / "notebooks"
out_dir.mkdir(exist_ok=True)
(out_dir / "step3_skill_score.ipynb").write_text(nbf.writes(nb), encoding="utf-8")
print("wrote notebook with", len(cells), "cells")
