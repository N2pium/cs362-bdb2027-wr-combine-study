"""Builds notebooks/stepC3_ceoe_vs_separation.ipynb (run: python src/build_stepC3_notebook.py).

RUN_REAL = False builds the simulation-only notebook. Set it to True only after the amended Stage 3 protocol in
PLAN.md has been committed: the last section is the only code that reads the real separation residuals.
"""
import sys
import nbformat as nbf
from pathlib import Path

RUN_REAL = "--real" in sys.argv
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = []

cells.append(md(r"""# Step C3 - Does game CEOE predict separation? (Extension C, Stage 3)
**Question.** Do receivers who get farther along their expected exit line than the ghost (CEOE drive, 0.5 s after the apex) also get more separation than the context model expects, beyond size, 40 time and role?

**Status: exploratory.** The ghost failed its calibration gate and was fixed afterwards (Stage 1b), and the one metric tested here passed reliability at 0.703 with an interval of 0.52 to 0.81.
The protocol was amended once, before any real separation residual was read; both versions are in `PLAN.md`. One primary test, one predictor.

## The math
**Outcome.** A route's separation residual = separation at the throw minus what the Step 2 context model expected. A player's outcome is the mean residual over all his thrown routes in a set of games, in yards.

**Cross-split.** A break and the separation on the same play share a defender, a coverage and luck. So each player's games are split in two at random (500 times). Drive comes from one half and separation from the **other**; then the roles swap.

**Shrinking the predictor.** A half with few breaks gives a noisy drive score. It is pulled toward the average (0) in proportion to how little data is behind it:
$$\tilde x_{i} = x_{i}\,\frac{n_i}{n_i + k}, \qquad k = \frac{s_c^2}{t_c^2},$$
where $n_i$ is the breaks in that half, $t_c^2$ is the lasting player-to-player variance of drive and $s_c^2$ its per-break noise, both measured from drive alone.

**Models,** fit by weighted least squares across players in each direction of each split:
$$M_0:\ y_i = \beta_0 + \beta_1\,\text{height}_i + \beta_2\,\text{weight}_i + \beta_3\,\text{forty}_i + \beta_4\,\text{slot share}_i + \beta_5\,\text{entry speed}_i + \varepsilon_i$$
$$M_1:\ M_0 + \beta_{drive}\,\tilde x_i, \qquad \text{weights } w_i = \frac{1}{t^2 + s^2/n_i^{routes}},\quad t^2 = 0.0124,\ s^2 = 4.051 .$$
Slot share and entry speed come from the predictor half. $y_i$ and the route count come from the target half.

**Primary test.** $\hat\beta_{drive}$, averaged over both directions and all splits, is positive (one-sided). **Permutation:** each player's drive values are handed to another player, 9,999 times, and $\hat\beta_{drive}$ recomputed:
$$p = \frac{1 + \#\{\hat\beta_{shuffled} \ge \hat\beta_{observed}\}}{9999 + 1}.$$
Shuffling whole players keeps each player's rows together, which is what clustering by player is for.

**Also reported, not deciding.** The same slope without covariates or $M_0$ (the first committed version); the cross-half correlation $r_{cross}$ and its disattenuated value $r_{cross}/\sqrt{r_x r_y}$; leave-one-player-out error of $M_0$ minus $M_1$."""))

cells.append(code("""import sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
import stepC3_separation as S
OUT_DIR = ROOT / "out"
print("t2", S.T2, "| s2", S.S2, "| splits", S.SPLITS, "| shuffles", S.PERMS, "| simulation", S.SIM)"""))

cells.append(md(r"""## C3a. Simulation first (no real residual is read here)
Fake separation residuals are generated on the real 52 players with their real break counts, route counts and covariates. Only the key columns of the residual file (who ran a route in which game) are read.

- **No-effect worlds:** (1) the real drive values with skill drawn at random; (2) simulated drive with $\rho = 0$. The test should reject about 5% of the time.
- **Planted worlds:** true drive $c_i \sim N(0, t_c^2)$, each break $= c_i +$ noise with variance $s_c^2$, and true separation skill $\theta_i = \sqrt{t^2}\,(\rho\,c_i/t_c + \sqrt{1-\rho^2}\,e_i)$. So $\rho$ is the correlation between **true** drive and **true** separation skill, before either is blurred by noise. One SD of true drive is then worth $\rho \times 0.111$ yards of separation skill.

Each run uses 60 splits and 199 shuffles to keep thousands of runs affordable."""))

cells.append(code("""sim, info = S.simulate(verbose=False)          # resumable: reads out/stepC3_sim_amended.csv if it exists
print("players:", info["players"], "| player-games:", info["player_games"], "| breaks:", info["breaks"], "| routes:", info["routes"], "| median routes per player:", info["median_routes_per_player"])
print("drive: lasting variance t_c^2", round(info["drive_t2"], 4), "| per-break noise s_c^2", round(info["drive_s2"], 3), "| shrinkage k", round(info["k"], 1), "breaks")
sim["yards_per_SD_of_true_drive"] = sim.rho * np.sqrt(S.T2)
print(sim.round(4).to_string(index=False))
null = sim[sim.rho.isna() | (sim.rho == 0)]
print()
print("TYPE I ERROR, primary test:", null.reject_primary.round(3).tolist(), "| bivariate:", null.reject_bivariate.round(3).tolist(), "| limit", S.SIM["fp_limit"], "->",
      "OK" if (null.reject_primary <= S.SIM["fp_limit"]).all() else "TOO HIGH: fix on synthetic data before reading real outcomes")
pw = sim[sim.rho > 0]
for col in ("reject_primary", "reject_bivariate"):
    hit = pw.loc[pw[col] >= 0.80, "rho"]
    print(f"smallest planted rho with >= 80% power ({col}):", f"{hit.min()} = {hit.min() * np.sqrt(S.T2):.3f} yd per SD of true drive" if len(hit) else
          f"none: power is {pw[col].iloc[-1]:.2f} even at rho = {pw.rho.iloc[-1]}")

fig, ax = plt.subplots(figsize=(6.4, 3.6), facecolor="#fcfcfb")
ax.plot(pw.rho, pw.reject_primary, "o-", color="#2a78d6", label="primary (M1 coefficient)"); ax.plot(pw.rho, pw.reject_bivariate, "o--", color="#eb6834", label="bivariate slope")
ax.axhline(0.80, color="#9a9995", lw=1); ax.axhline(0.05, color="#9a9995", lw=1, ls=":")
ax.set_xlabel("planted correlation between true drive and true separation skill"); ax.set_ylabel("share of runs with p < 0.05"); ax.set_ylim(0, 1); ax.legend(fontsize=8)
ax.set_title("Power of the Stage 3 test at n = 52 (grey: 80% power, 5% false positives)", loc="left", fontsize=10)
plt.tight_layout(); plt.savefig(OUT_DIR / "stepC3_power.png", dpi=120); plt.show()"""))

if RUN_REAL:
    cells.append(md("""## C3b. The real test
This cell is the first and only place the real separation residuals are read in Extension C. **Reading rule, fixed before running:** p < 0.05 with a positive coefficient means that in this sample receivers with higher drive CEOE also had higher separation residuals beyond size, 40 and role (exploratory, needs new data). Anything else means no detectable link, and effects below the simulated minimum are not ruled out."""))

    cells.append(code("""out, null, per = S.real_test()
pd.DataFrame([out]).round(4).to_csv(OUT_DIR / "stepC3_result.csv", index=False)
per.round(4).to_csv(OUT_DIR / "stepC3_player_table.csv")
for k_, v in out.items(): print(f"{k_:>18}: {v:.4f}" if isinstance(v, float) else f"{k_:>18}: {v}")
print()
print("PRIMARY RESULT:", "p < 0.05 and coefficient > 0: higher drive CEOE went with higher separation residual in this sample (exploratory)"
      if out["p_primary"] < 0.05 and out["slope_primary"] > 0 else "NO DETECTABLE LINK between drive CEOE and the separation residual")

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), facecolor="#fcfcfb")
axes[0].hist(null["primary"], bins=60, color="#c9c8c4"); axes[0].axvline(out["slope_primary"], color="#eb6834", lw=2)
axes[0].set_title("M1 drive coefficient: 9,999 shuffles (grey), observed (orange)", loc="left", fontsize=10); axes[0].set_xlabel("yards of separation residual per unit of shrunk drive")
axes[1].scatter(per.drive, per.resid, s=np.sqrt(per.routes) * 2.5, color="#2a78d6", alpha=0.6)
axes[1].axhline(0, color="#c9c8c4", lw=0.8); axes[1].axvline(0, color="#c9c8c4", lw=0.8)
axes[1].set_title("Descriptive only: all games pooled (dot size = routes)", loc="left", fontsize=10); axes[1].set_xlabel("player CEOE drive, 0.5 s"); axes[1].set_ylabel("player mean separation residual (yd)")
plt.tight_layout(); plt.savefig(OUT_DIR / "stepC3_permutation.png", dpi=120); plt.show()"""))

    cells.append(md("""## C3c. Appendix (labelled, cannot overturn the primary result)
- **Composite:** drive replaced by the average of drive at 0.5 s and 1.0 s.
- **All players:** every player with a Combine record and at least one break; shrinkage handles small counts."""))

    cells.append(code("""rows = []
for label, kw in [("composite 0.5 * (drive 0.5 s + drive 1.0 s), 52 players", {"composite": True}), ("drive 0.5 s, all players", {"cohort": "all"})]:
    o, _, _ = S.real_test(**kw)
    rows.append({"analysis": label, **{c: o[c] for c in ("players", "slope_primary", "p_primary", "slope_bivariate", "p_bivariate", "r_cross", "lopo_dMSE")}})
app = pd.DataFrame(rows).round(4); app.to_csv(OUT_DIR / "stepC3_appendix.csv", index=False)
print(app.to_string(index=False))"""))
else:
    cells.append(md("""## C3b. The real test: NOT RUN
The real separation residuals have not been read. This section is added only after the amended protocol in `PLAN.md` is committed (`python src/build_stepC3_notebook.py --real`)."""))

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}})
out = Path(__file__).resolve().parent.parent / "notebooks" / "stepC3_ceoe_vs_separation.ipynb"
nbf.write(nb, out)
print("wrote", out, "| real test included:", RUN_REAL)
