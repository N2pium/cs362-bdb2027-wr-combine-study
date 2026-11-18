"""Builds notebooks/stepC4_combine_vs_game.ipynb (run: python src/build_stepC4_notebook.py).

The real-fit section reads game drive values. Its first code line refuses to run unless the fake-data benchmark in
out/stepC4_fake_primary.csv passes (coverage 0.90-0.99 at every planted rho, max R-hat < 1.01, bulk and tail ESS > 400).
"""
import sys
import nbformat as nbf
from pathlib import Path

RUN_REAL = "--real" in sys.argv   # not used: the fake-data gate failed and Stage 4 stopped (PLAN.md)
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = []

cells.append(md(r"""# Step C4 - Is Combine cornering the same trait as game CEOE? (Extension C, Stage 4)
**Question.** Receivers who keep more speed through the cut in Combine drills: are they the same receivers who get farther along the exit line than the ghost in games (drive CEOE, 0.5 s)?

**Status: secondary and exploratory.** The game score rests on the ghost that was fixed after a failed calibration gate (Stage 1b). Combine cornering was expected up front to be unreliable (about 0.1 to 0.3), so a wide interval is a valid answer. Separation is not used. Rules, detector changes, prior change and sampler change are all logged in `PLAN.md` before the real fit.

## The math
**Combine metric, per rep.** Speed retention $= v(t_0 + 0.5\,\text{s}) \,/\, v(t_0 - 0.5\,\text{s})$, where $t_0$ is the apex (largest chord turn after the stem's first speed peak). It is z-scored within drill and draft year, so every rep is compared only with reps of the same designed cut. Primary drills: CURL and SLOT_STRIKE. COMEBACK is a labelled sensitivity check, because it shows two cut styles (stop-and-pivot and rounded) that retention ranks in opposite order to coaching.

**Model.** Each player $i$ has two latent traits, Combine cornering $\theta_{C,i}$ and game drive $\theta_{G,i}$:
$$\begin{pmatrix}\theta_{C,i}\\ \theta_{G,i}\end{pmatrix} \sim N\!\left(\mathbf 0,\ \begin{pmatrix}\sigma_C^2 & \rho\,\sigma_C\sigma_G\\ \rho\,\sigma_C\sigma_G & \sigma_G^2\end{pmatrix}\right), \qquad \rho \sim \text{LKJ}(2).$$
A Combine rep $r$ in drill $d$:
$$z_{ir} = b_d + \boldsymbol\gamma^\top \mathbf x_i + \gamma_e\, \text{entry}_{ir} + \theta_{C,i} + \varepsilon_{ir}, \qquad \varepsilon_{ir} \sim N(0, \sigma_d^2),$$
with $\mathbf x_i$ = standardized height, weight, forty. Game side, the player's mean drive over $n_i$ breaks:
$$\bar y_i = \mu_G + \theta_{G,i} + u_i, \qquad u_i \sim N\!\left(0,\ s_c^2 / n_i\right),\quad s_c^2 = 0.904 .$$
The known game noise and the per-drill Combine noise weight each player by how much data is behind him. The traits are sampled non-centered: $\boldsymbol\theta_i = L\,\boldsymbol\eta_i$, $\boldsymbol\eta_i \sim N(\mathbf 0, I)$, $L$ the Cholesky factor of the covariance above.

**Implied Combine reliability of one rep** $= \sigma_C^2 / (\sigma_C^2 + \overline{\sigma_d^2})$.

**Reading rule (fixed before the fit).** The posterior of $\rho$ is reported beside the fake-data interval widths. An interval spanning 0 means this sample cannot tell whether the two share a trait; it is not evidence that they do not."""))

cells.append(code("""import sys, warnings, logging
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
warnings.filterwarnings("ignore"); logging.getLogger("pytensor").setLevel(logging.ERROR)

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
import stepC4_model as M
OUT_DIR = ROOT / "out"
print("priors", M.PRIORS); print("sampler", M.SAMPLER, "| refit at target_accept 0.99 only if divergences > 0")"""))

cells.append(md("""## C4a. Combine side only (no game value is read here)
Rep audit after the plot-based detector fixes, then how consistent Combine cornering is across drills. With one rep per drill for most players, consistency is measured across drills on the covariate-adjusted z-scores."""))

cells.append(code("""audit = pd.read_csv(OUT_DIR / "stepC4_rep_audit.csv")
print(audit.pivot_table(index="drill_name", columns="reason", values="reps", aggfunc="sum", fill_value=0).to_string())
print()
chk = M.combine_checks()
for k_, v in chk.items():
    print(k_, {a: (round(float(b), 3) if isinstance(b, (float, np.floating)) else b) for a, b in v.items()})"""))

cells.append(md("""## C4b. Prior predictive
Simulated rep z-scores should mostly stay inside $\\pm 3$ (real z has SD 1 by construction) and simulated player drive means should be plausible (real player SD about 0.2 to 0.3). The first priors (all $N(0,1)$) failed this; the tightened priors below were chosen from this check alone."""))

cells.append(code("""D = M.design(M.PRIMARY)
print("primary sample: players", len(D["ids"]), "| reps", len(D["z"]))
pp = M.prior_predictive(D)
for k_, v in pp.items(): print(k_, {a: round(b, 3) for a, b in v.items()})"""))

cells.append(md("""## C4c. GATE: fake-data recovery
$\\rho$ planted at 0, 0.3 and 0.6 on the real players, rep counts and break counts (per-rep trait share 0.2), 100 fits each. Gate: 95% interval coverage between 0.90 and 0.99 at every $\\rho$. Benchmark (user): across all 300 fits, max $\\hat R < 1.01$ and minimum bulk and tail ESS above 400."""))

cells.append(code("""F = pd.read_csv(OUT_DIR / "stepC4_fake_primary.csv")
g = F.groupby("rho_true").agg(fits=("covered", "size"), coverage=("covered", "mean"), mean_width_95=("width", "mean"),
                              median_estimate=("rho_median", "median"), refit_at_099=("target_accept", lambda v: int((v > 0.95).sum())),
                              max_rhat=("max_rhat", "max"), min_ess_bulk=("min_ess_bulk", "min"), min_ess_tail=("min_ess_tail", "min"))
print(g.round(3).to_string())
lo, hi = M.FAKE["coverage"]
cov_ok = bool(((g.coverage >= lo) & (g.coverage <= hi)).all())
diag_ok = bool((F.max_rhat < 1.01).all() and (F.min_ess_bulk > 400).all() and (F.min_ess_tail > 400).all())
print()
print("COVERAGE GATE:", "PASS" if cov_ok else "FAIL", "| DIAGNOSTIC BENCHMARK:", "PASS" if diag_ok else "FAIL",
      f"(max R-hat {F.max_rhat.max():.4f}, min bulk ESS {F.min_ess_bulk.min():.0f}, min tail ESS {F.min_ess_tail.min():.0f})")
GATE_OK = cov_ok and diag_ok"""))

if RUN_REAL:
    cells.append(md("""## C4d. The real fit
    This section is the first and only place game drive values enter Stage 4. One primary fit, then the labelled sensitivity fits (COMEBACK added; locked 52 players). Gate on the real fit: $\\hat R < 1.01$ and zero divergences after the pre-set fallback."""))

    cells.append(code("""assert GATE_OK, "fake-data gate or benchmark failed: the real fit is not run"
    fits, traces = [], {}
    for label, drills, cohort in [("PRIMARY: CURL + SLOT_STRIKE, all players", M.PRIMARY, "all"),
                                  ("sensitivity: + COMEBACK (all three drills), all players", M.ALL3, "all"),
                                  ("sensitivity: CURL + SLOT_STRIKE, locked 52", M.PRIMARY, "52")]:
        s, idata, Dr = M.real_fit(drills, cohort)
        traces[label] = (idata, Dr)
        fits.append({"fit": label, **s})
    res = pd.DataFrame(fits)
    cols = ["fit", "players", "reps", "rho_mean", "rho_sd", "rho_median", "rho_hdi90_lo", "rho_hdi90_hi", "rho_hdi95_lo", "rho_hdi95_hi",
            "p_rho_pos", "sd_C", "sd_G", "rep_reliability", "max_rhat", "min_ess_bulk", "min_ess_tail", "divergences", "target_accept"]
    res[cols].round(4).to_csv(OUT_DIR / "stepC4_result.csv", index=False)
    print(res[cols].round(3).T.to_string(header=False))
    p = res.iloc[0]
    print()
    print("REAL-FIT DIAGNOSTICS (primary):", "PASS" if (p.max_rhat < 1.01 and p.divergences == 0) else "FAIL",
          f"(max R-hat {p.max_rhat:.4f}, divergences {int(p.divergences)}, target_accept {p.target_accept})")
    inside = p.rho_hdi95_lo < 0 < p.rho_hdi95_hi
    print("PRIMARY RESULT:", f"rho mean {p.rho_mean:.2f} (SD {p.rho_sd:.2f}), 95% HDI {p.rho_hdi95_lo:.2f} to {p.rho_hdi95_hi:.2f}:",
          "the interval spans 0; this sample cannot tell whether Combine cornering and game drive share a trait" if inside
          else "the 95% interval excludes 0 (exploratory)")
    print("for comparison, mean 95% width on fake data:", g.mean_width_95.round(2).to_dict())"""))

    cells.append(code("""fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), facecolor="#fcfcfb")
    colors = ["#2a78d6", "#eb6834", "#9a9995"]
    for (label, (idata, _)), c in zip(traces.items(), colors):
        r = np.asarray(idata["posterior"]["rho"]).ravel()
        axes[0].hist(r, bins=80, range=(-1, 1), density=True, histtype="step", lw=1.8, color=c, label=label.split(":")[0] + (": " + label.split(": ")[1] if ":" in label else ""))
    prior = np.random.default_rng(362).beta(2, 2, 200_000) * 2 - 1           # LKJ(2) marginal for 2x2: (rho+1)/2 ~ Beta(2, 2)
    axes[0].hist(prior, bins=80, range=(-1, 1), density=True, histtype="step", ls=":", color="black", label="prior LKJ(2)")
    axes[0].axvline(0, color="#c9c8c4", lw=0.8); axes[0].legend(fontsize=7); axes[0].set_xlabel("rho: latent correlation, Combine cornering vs game drive")
    axes[0].set_title("Posterior of rho", loc="left", fontsize=10)
    idata, Dr = traces["PRIMARY: CURL + SLOT_STRIKE, all players"]
    th = np.asarray(idata["posterior"]["theta"]).reshape(-1, len(Dr["ids"]), 2).mean(0)
    axes[1].scatter(th[:, 0], th[:, 1], s=np.sqrt(Dr["n"]) * 2.5, color="#2a78d6", alpha=0.6)
    axes[1].set_xlabel("posterior mean Combine cornering trait"); axes[1].set_ylabel("posterior mean game drive trait")
    axes[1].set_title("Descriptive only: shrunk player traits (dot size = game breaks)", loc="left", fontsize=10)
    plt.tight_layout(); plt.savefig(OUT_DIR / "stepC4_rho_posterior.png", dpi=120); plt.show()"""))

    cells.append(md("""## C4e. Model comparison (reported, not deciding)
    Does knowing a player's Combine reps help predict his game drive when his game data is held out? Free $\\rho$ against $\\rho = 0$, by held-out log predictive density (ELPD) of $\\bar y_i$. Held-out players keep their Combine reps. Whole players are left out (10 folds), then whole draft classes. Positive delta favours free $\\rho$."""))

    cells.append(code("""cmp = M.compare(traces["PRIMARY: CURL + SLOT_STRIKE, all players"][1])
    cmp.round(3).to_csv(OUT_DIR / "stepC4_model_comparison.csv", index=False)
    print(cmp.round(3).to_string(index=False))"""))

else:
    cells.append(md("""## C4d. The real fit: NOT RUN
The fake-data gate failed (coverage 1.00 at rho = 0, outside 0.90-0.99) and 15 of 300 fake fits missed the diagnostic benchmark. Per the study rules Stage 4 stops here; game drive values were never read in Stage 4.

**Stage 4 result.** Combine cornering is barely consistent across drills (C4a), and on fake data built on the real players the posterior of rho is about as wide as its prior at every planted value (C4c). This sample cannot tell whether Combine cornering and game drive CEOE share a trait. That is not evidence that they do not."""))

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}})
out = Path(__file__).resolve().parent.parent / "notebooks" / "stepC4_combine_vs_game.ipynb"
nbf.write(nb, out)
print("wrote", out)
