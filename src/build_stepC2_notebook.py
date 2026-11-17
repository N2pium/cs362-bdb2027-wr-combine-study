"""Builds notebooks/stepC2_ceoe_reliability.ipynb (run: python src/build_stepC2_notebook.py)."""
import nbformat as nbf
from pathlib import Path

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = []

cells.append(md(r"""# Step C2 - CEOE and its reliability (Extension C, Stage 2)
**Question.** Do some receivers consistently beat their ghost, reliably enough to call it a player trait?

**Status: exploratory.** The ghost model failed its calibration gate in Stage 1 and was fixed afterwards with temperature scaling (Stage 1b). Results here cannot be read as confirmatory.
**No separation data and no Combine tracking are used.** Rules were written in `PLAN.md` before any CEOE value was computed.

## The math
For one break, the ghost is a mixture with weights $\pi_k$, means $\boldsymbol\mu_k$ and covariances $\Sigma_k = \tau^2 L_k L_k^\top$ (the temperature $\tau$ of the fold in which this player was held out).

**Centre and spread of the whole cloud** (law of total covariance):
$$\boldsymbol\mu = \sum_k \pi_k \boldsymbol\mu_k, \qquad \Sigma_{mix} = \sum_k \pi_k\left(\Sigma_k + \boldsymbol\mu_k\boldsymbol\mu_k^\top\right) - \boldsymbol\mu\boldsymbol\mu^\top .$$

**Residual and axes.** $\mathbf r = \mathbf y_{actual} - \boldsymbol\mu$. The drive axis is the direction the ghost expects the receiver to leave in, $\hat{\mathbf u} = \boldsymbol\mu / |\boldsymbol\mu|$. The drift axis is at right angles to it, pointing back toward the approach side: $\hat{\mathbf n} = (-\hat u_y, \hat u_x)$. Neither axis uses the receiver's own exit.

**CEOE**, in units of the ghost's own spread along each axis:
$$\text{CEOE}_{drive} = \frac{\mathbf r\cdot\hat{\mathbf u}}{\sqrt{\hat{\mathbf u}^\top \Sigma_{mix}\hat{\mathbf u}}}, \qquad \text{CEOE}_{drift} = \frac{\mathbf r\cdot\hat{\mathbf n}}{\sqrt{\hat{\mathbf n}^\top \Sigma_{mix}\hat{\mathbf n}}} .$$
Positive drive = farther along the expected exit line than the ghost. Positive drift = carried wide of that line (a rounded cut).

**Player score** = mean over the player's breaks.

**Reliability.** Split each player's *games* into two random halves, average each half, and correlate the halves across players ($r$). Splitting by game keeps plays from one game together, since they share a defence, a field and a game plan. Repeat 500 times, average $r$, then Spearman-Brown gives the reliability of the full score:
$$\text{SB} = \frac{2r}{1+r}. \qquad \textbf{Gate: } \text{SB} \ge 0.70 .$$"""))

cells.append(code("""import sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
import stepC2_ceoe as C
OUT_DIR = ROOT / "out"

B = C.score_breaks()
B.to_csv(OUT_DIR / "cache_stepC" / "break_ceoe.csv", index=False)          # row-level: local only
n = B.groupby("nfl_id").size()
D = B[B.nfl_id.isin(n[n >= C.MIN_BREAKS].index)]
print("breaks scored:", len(B), "| players:", B.nfl_id.nunique())
print(f"players with >= {C.MIN_BREAKS} breaks:", D.nfl_id.nunique(), "| their breaks:", len(D), "| games per player:", D.groupby("nfl_id").game_id.nunique().describe().round(1)[["min", "50%", "max"]].to_dict())"""))

cells.append(md("""## C2a. Do the per-break scores behave?
If the ghost is centred and its spread is right, each CEOE should average about 0 with a standard deviation about 1 across all breaks, and very large values should be rare. This also checks the worry that a too-small covariance could blow scores up."""))

cells.append(code("""desc = B[C.METRICS].agg(["mean", "std", "min", "max"]).T
desc["share beyond 3"] = [(B[m].abs() > 3).mean() for m in C.METRICS]
desc["share beyond 5"] = [(B[m].abs() > 5).mean() for m in C.METRICS]
print(desc.round(3).to_string())
print("normal distribution for comparison: share beyond 3 = 0.003, beyond 5 = 0.000")
print("drive vs drift correlation across breaks: 0.5 s", round(B.drive_05.corr(B.drift_05), 3), "| 1.0 s", round(B.drive_10.corr(B.drift_10), 3))"""))

cells.append(md("""## C2b. GATE: split-half reliability by games
Each metric is judged on its own. The interval resamples players."""))

cells.append(code("""rows, pairs = [], {}
for m in C.METRICS:
    out, pairs[m] = C.reliability(D, m)
    rows.append({"metric": m, **out, "passes_0.70": out["spearman_brown"] >= C.GATE})
rel = pd.DataFrame(rows).round(3)
rel.to_csv(OUT_DIR / "stepC2_reliability.csv", index=False)
print(rel.to_string(index=False))
passed = rel.loc[rel["passes_0.70"], "metric"].tolist()
print()
print("GATE (Spearman-Brown >= 0.70):", ("PASS for " + ", ".join(passed)) if passed else "FAIL for every metric")
failed = [m for m in C.METRICS if m not in passed]
if failed: print("stop here:", ", ".join(failed))

fig, axes = plt.subplots(1, 4, figsize=(14, 3.6), facecolor="#fcfcfb")
for ax, m in zip(axes, C.METRICS):
    a, b = pairs[m]
    ax.plot(a, b, "o", color="#2a78d6", ms=4, alpha=0.7); lim = [min(a.min(), b.min()) - 0.05, max(a.max(), b.max()) + 0.05]
    ax.plot(lim, lim, color="#9a9995", lw=1); ax.set_title(f"{m}: SB {rel.set_index('metric').loc[m, 'spearman_brown']:.2f}", loc="left", fontsize=10)
    ax.set_xlabel("half A mean"); ax.set_ylabel("half B mean")
fig.suptitle("One random split of each player's games (each dot = one receiver)", x=0.01, ha="left", fontsize=10)
plt.tight_layout(); plt.savefig(OUT_DIR / "stepC2_split_half.png", dpi=120); plt.show()"""))

cells.append(md("""## C2c. Player scores and checks on what the reliability means
A reliable score is a stable difference between players. It is not yet proof of skill: anything else that stays with a player across games (role, alignment, how a team runs its routes) would also repeat. The checks below are descriptive."""))

cells.append(code("""per = D.groupby("nfl_id").agg(breaks=("drive_05", "size"), games=("game_id", "nunique"), **{m: (m, "mean") for m in C.METRICS},
                              level_05=("level_05", "mean"), level_10=("level_10", "mean"), slot_share=("lined_up_position", lambda s: (s == "SLOT_WR").mean()),
                              entry_speed=("entry_speed", "mean"), forty=("forty", "first"), weight=("combine_weight", "first"), height=("combine_height", "first"))
per.round(3).to_csv(OUT_DIR / "stepC2_player_ceoe.csv")
print("player scores (SD across players):", per[C.METRICS].std().round(3).to_dict())
print()
print("correlation between the four player scores:"); print(per[C.METRICS].corr().round(2).to_string())
print()
print("correlation of player scores with things that are not cornering skill:")
print(per[C.METRICS + ["breaks", "slot_share", "entry_speed", "forty", "weight", "height"]].corr().loc[["breaks", "slot_share", "entry_speed", "forty", "weight", "height"], C.METRICS].round(2).to_string())
seas = D.groupby(["nfl_id", "season"]).agg(n=("drive_05", "size"), **{m: (m, "mean") for m in C.METRICS}).reset_index()
seas = seas[seas.n >= 10]; pair = seas.merge(seas.assign(season=seas.season - 1), on=["nfl_id", "season"], suffixes=("", "_next"))
print()
print(f"season to next season (player-seasons with >= 10 breaks; {len(pair)} pairs from {pair.nfl_id.nunique()} players):",
      {m: round(float(pair[m].corr(pair[m + '_next'])), 2) for m in C.METRICS})"""))

cells.append(md("""## C2d. Sensitivity (labelled, cannot overturn the gate): dominant component
The same scores built on the single most likely mixture component for each break, instead of the mixture mean and total covariance."""))

cells.append(code("""rows = []
for m in C.METRICS:
    out, _ = C.reliability(D, m + "_dom")
    rows.append({"metric": m + " (dominant component)", **out, "r with primary, per break": B[m].corr(B[m + "_dom"]),
                 "r with primary, per player": D.groupby("nfl_id")[m].mean().corr(D.groupby("nfl_id")[m + "_dom"].mean())})
sens = pd.DataFrame(rows).round(3); sens.to_csv(OUT_DIR / "stepC2_reliability_dominant.csv", index=False)
print(sens.to_string(index=False))"""))

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}})
out = Path(__file__).resolve().parent.parent / "notebooks" / "stepC2_ceoe_reliability.ipynb"
nbf.write(nb, out)
print("wrote", out)
