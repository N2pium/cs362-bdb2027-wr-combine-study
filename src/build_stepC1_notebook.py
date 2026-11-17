"""Builds notebooks/stepC1_ghost_baseline.ipynb (run: python src/build_stepC1_notebook.py)."""
import nbformat as nbf
from pathlib import Path

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = []

cells.append(md(r"""# Step C1 - The ghost baseline (Extension C, Stage 1)
**Question.** Given a receiver's size, 40 time, route and how he entered the break, where is an *average* rookie receiver 0.5 s and 1.0 s after the apex?
The answer is not a point but a cloud of likely positions: the "ghost".

**No separation data and no Combine tracking are used here.** Every rule below was written in `PLAN.md` before any model was fit.

## The math
**Inputs** $\mathbf c$ (known before the break): height, weight, official 40, route type, turn side, entry speed and entry velocity 1.0 s before the apex.
**Target** $\mathbf y = (x, y)$: position in the canonical frame at $t_0 + 0.5$ s or $t_0 + 1.0$ s.

**Mixture Density Network.** A small neural network reads $\mathbf c$ and outputs a mixture of $K$ two-dimensional Gaussians:
$$p(\mathbf y \mid \mathbf c) = \sum_{k=1}^{K} \pi_k(\mathbf c)\ \mathcal N\!\big(\mathbf y;\ \boldsymbol\mu_k(\mathbf c),\ \Sigma_k(\mathbf c)\big), \qquad \sum_k \pi_k = 1 .$$
Each covariance is built from a lower-triangular matrix so it is always valid:
$$\Sigma_k = L_k L_k^\top, \qquad L_k = \begin{pmatrix} \operatorname{softplus}(a_k) + \epsilon & 0 \\ b_k & \operatorname{softplus}(d_k) + \epsilon \end{pmatrix}, \quad \epsilon = 10^{-3}.$$

**Loss.** Negative log-likelihood, the average surprise of the model at what actually happened (lower is better):
$$\text{NLL} = -\frac1N \sum_{i=1}^{N} \log p(\mathbf y_i \mid \mathbf c_i).$$

**Cross-fitting by player.** Players are split into 5 groups. Each group is scored by a model trained on the other four, so no receiver is ever scored by a model that saw him. Size and 40 time nearly identify a player; without this the ghost would learn each player's own habits.

**Calibration by highest-density regions.** The 50% region is the smallest area that holds 50% of the predicted probability. For each held-out break we draw 2,000 points from its predicted cloud and compute
$$h_i = \Pr_{\tilde{\mathbf y}\sim p(\cdot\mid \mathbf c_i)}\big[\,p(\tilde{\mathbf y}\mid \mathbf c_i) > p(\mathbf y_i\mid \mathbf c_i)\,\big].$$
The actual position is inside the $q$ region when $h_i \le q$. A calibrated model has 50% of breaks with $h_i \le 0.5$ and 90% with $h_i \le 0.9$."""))

cells.append(code("""import sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
import stepC1_ghost as G
OUT_DIR = ROOT / "out"

B, res = G.run(verbose=False)          # resumable: finished fits are loaded from the local cache
per = B.groupby("nfl_id").size()
print("settings:", G.CFG)
print("breaks:", len(B), "| players:", B.nfl_id.nunique(), "| dropped for missing size or forty:", B.attrs["dropped"])
print("players with >= 20 breaks:", int((per >= 20).sum()), "| >= 30:", int((per >= 30).sum()))
print("inputs:", G.CONT + ["route one-hot x" + str(len(G.ROUTES)), "turn side"])
print("epochs to early stop, per fold:", {f"h{h} K{K}": r["epochs"].tolist() for (h, K), r in res.items()})"""))

cells.append(md("""## C1a. Mixture or single Gaussian?
**Rule fixed before fitting:** the 3-component mixture is used only if its held-out NLL beats the single Gaussian by at least 0.02 nats per break, averaged over the two horizons. The standard error resamples whole players."""))

cells.append(code("""ids = B.nfl_id.to_numpy(); rows = []
for h, lab in [("05", "0.5 s"), ("10", "1.0 s")]:
    gap = res[(h, 1)]["nll"] - res[(h, 3)]["nll"]
    rows.append({"horizon": lab, "NLL K=1": res[(h, 1)]["nll"].mean(), "NLL K=3": res[(h, 3)]["nll"].mean(), "gap (K=1 minus K=3)": gap.mean(),
                 "SE of gap": G.player_bootstrap_gap(gap, ids)})
cmp_ = pd.DataFrame(rows)
mean_gap = cmp_["gap (K=1 minus K=3)"].mean()
SEL = 3 if mean_gap >= G.CFG["nll_margin"] else 1
cmp_.round(4).to_csv(OUT_DIR / "stepC1_model_comparison.csv", index=False)
print(cmp_.round(4).to_string(index=False))
print(f"mean gap over horizons: {mean_gap:.4f} nats per break (margin {G.CFG['nll_margin']}) -> selected K = {SEL}")"""))

cells.append(md("""## C1b. GATE: calibration on held-out players
**Bounds fixed before fitting:** the 50% region must hold 45-55% of actual positions and the 90% region 87-93%, at both horizons, for the **selected** model. The other model is shown for information only."""))

cells.append(code("""rows = []
for (h, K), r in res.items():
    c50, c90 = float(np.mean(r["hdr"] <= 0.5)), float(np.mean(r["hdr"] <= 0.9))
    rows.append({"horizon": {"05": "0.5 s", "10": "1.0 s"}[h], "K": K, "selected": K == SEL, "in 50% region": round(c50, 4), "in 90% region": round(c90, 4),
                 "50% ok (0.45-0.55)": 0.45 <= c50 <= 0.55, "90% ok (0.87-0.93)": 0.87 <= c90 <= 0.93})
cal = pd.DataFrame(rows).sort_values(["selected", "horizon"], ascending=[False, True])
cal.to_csv(OUT_DIR / "stepC1_calibration.csv", index=False)
print(cal.to_string(index=False))
sel = cal[cal.selected]
passed = bool(sel["50% ok (0.45-0.55)"].all() and sel["90% ok (0.87-0.93)"].all())
print(f"\\nGATE (selected K = {SEL}, all four numbers inside their bounds):", "PASS" if passed else "FAIL")

q = np.linspace(0.05, 0.95, 19)
fig, axes = plt.subplots(1, 2, figsize=(9, 4), facecolor="#fcfcfb", sharey=True)
for ax, h in zip(axes, ["05", "10"]):
    ax.plot([0, 1], [0, 1], color="#9a9995", lw=1)
    for K, col in [(3, "#2a78d6"), (1, "#eb6834")]:
        ax.plot(q, [np.mean(res[(h, K)]["hdr"] <= v) for v in q], "o-", ms=3, color=col, label=f"K = {K}" + (" (selected)" if K == SEL else ""))
    ax.set_title({"05": "0.5 s after the apex", "10": "1.0 s after the apex"}[h], loc="left", fontsize=10); ax.set_xlabel("region size the model claims"); ax.legend(fontsize=8)
axes[0].set_ylabel("share of actual positions inside")
fig.suptitle("Calibration on held-out players (on the grey line = calibrated; below = overconfident)", x=0.01, ha="left", fontsize=10)
plt.tight_layout(); plt.savefig(OUT_DIR / "stepC1_calibration.png", dpi=120); plt.show()

by_fold = pd.DataFrame({f"h{h} K{K} 50%": [np.mean(r["hdr"][r["fold"] == f] <= 0.5) for f in range(G.CFG["folds"])] for (h, K), r in res.items()}).round(3)
print("\\n50% region coverage by fold:"); print(by_fold.to_string())"""))

cells.append(md("""## C1c. Diagnostic (not a gate): does entry speed move the ghost the expected way?
**Expected direction, stated before fitting:** a faster entry puts the predicted mean farther along +y (more carry along the approach) and gives a smaller exit angle (a wider turn).
Entry speed is swept over its 10th to 90th percentile for IN and OUT breaks, with the entry heading set to what real breaks near that speed show. Size and 40 are held at the sample medians. Reported whichever way it comes out."""))

cells.append(code("""sw = pd.concat([G.speed_sweep(B, h, SEL, route).assign(horizon=lab) for h, lab in [("05", "0.5 s"), ("10", "1.0 s")] for route in ["IN", "OUT"]])
sw.round(3).to_csv(OUT_DIR / "stepC1_speed_sweep.csv", index=False)
print(sw.round(2).to_string(index=False))
fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), facecolor="#fcfcfb")
for (route, lab), g in sw.groupby(["route_ran", "horizon"]):
    st = dict(color="#2a78d6" if route == "IN" else "#eb6834", ls="-" if lab == "1.0 s" else "--", marker="o", ms=3)
    axes[0].plot(g.entry_speed, g.mean_y, label=f"{route.lower()}, {lab}", **st); axes[1].plot(g.entry_speed, g.exit_deg, **st)
axes[0].set_title("predicted mean along +y (yards)", loc="left", fontsize=10); axes[1].set_title("predicted exit angle (degrees right of approach)", loc="left", fontsize=10)
for ax in axes: ax.set_xlabel("entry speed 1.0 s before the apex (yd/s)")
axes[0].legend(fontsize=8); plt.tight_layout(); plt.savefig(OUT_DIR / "stepC1_speed_sweep.png", dpi=120); plt.show()
for (route, lab), g in sw.groupby(["route_ran", "horizon"]):
    print(f"{route} {lab}: mean y {g.mean_y.iloc[0]:.2f} -> {g.mean_y.iloc[-1]:.2f} yd, exit angle {g.exit_deg.iloc[0]:.1f} -> {g.exit_deg.iloc[-1]:.1f} deg",
          "| as expected" if g.mean_y.iloc[-1] > g.mean_y.iloc[0] and g.exit_deg.iloc[-1] < g.exit_deg.iloc[0] else "| NOT as expected")"""))

cells.append(md(r"""## C1d. After the failed gate: a post-hoc fix (exploratory from here on)
The plan's rule was to stop at a failed gate. **The user chose to try a fix instead.** The failure above stands as reported, and everything after this point in Extension C is **exploratory**: the method changed after a gate result was seen. The rules for this section were written in `PLAN.md` before the refit, and only one fix was tried, once.

**First, is it variance collapse?** A mixture trained on NLL can shrink one component onto a tight cluster of points. If that happened, the total covariance would be tiny on some breaks and standardized scores would explode. The check uses held-out predicted parameters only."""))

cells.append(code("""chk = pd.DataFrame({f"{lab}, K = 3": G.collapse_check(res[(h, 3)]) for h, lab in [("05", "0.5 s"), ("10", "1.0 s")]})
print(chk.round(3).to_string())
print(); print("share of held-out breaks in each tenth of the model's probability (0.10 each if calibrated; first = near the mode, last = far tail):")
for h, lab in [("05", "0.5 s"), ("10", "1.0 s")]: print(" ", lab, (np.histogram(res[(h, 3)]["hdr"], bins=10, range=(0, 1))[0] / len(B)).round(3).tolist())"""))

cells.append(md(r"""**No collapse.** No component comes near a point, and the tightest total spread on any break is about 60% of the typical one. The miss is a mild, general overconfidence: too few actual positions near the mode and too many in the tails, at every level. So **no variance floor** is added; there is nothing for it to fix and its level would be a free choice.

**The one fix: temperature scaling.** Each fitted model gets a single number $\tau$ that stretches every component's spread without moving its centre or weight:
$$L_k \to \tau L_k \quad\Longleftrightarrow\quad \Sigma_k \to \tau^2 \Sigma_k .$$
$\tau$ minimises NLL on a **calibration set**: 20% of the training players, used for nothing else (training players are now split 60% fit, 20% early stopping, 20% calibration). The held-out fold is never touched. Same folds, seed, comparison rule and gate bounds."""))

cells.append(code("""_, resT = G.run(verbose=False, temper=True)
print("tau per fold:", {f"h{h} K{K}": r["tau"].round(3).tolist() for (h, K), r in resT.items()})
rows = []
for h, lab in [("05", "0.5 s"), ("10", "1.0 s")]:
    gap = resT[(h, 1)]["nll"] - resT[(h, 3)]["nll"]
    rows.append({"horizon": lab, "NLL K=1": resT[(h, 1)]["nll"].mean(), "NLL K=3": resT[(h, 3)]["nll"].mean(), "gap (K=1 minus K=3)": gap.mean(),
                 "SE of gap": G.player_bootstrap_gap(gap, ids), "NLL K=3 before fix": res[(h, 3)]["nll"].mean()})
cmpT = pd.DataFrame(rows); gapT = cmpT["gap (K=1 minus K=3)"].mean(); SELT = 3 if gapT >= G.CFG["nll_margin"] else 1
print(cmpT.round(4).to_string(index=False))
print(f"mean gap over horizons: {gapT:.4f} nats per break (margin {G.CFG['nll_margin']}) -> selected K = {SELT}")
rows = []
for (h, K), r in resT.items():
    c50, c90 = float(np.mean(r["hdr"] <= 0.5)), float(np.mean(r["hdr"] <= 0.9))
    rows.append({"horizon": {"05": "0.5 s", "10": "1.0 s"}[h], "K": K, "selected": K == SELT, "in 50% region": round(c50, 4), "in 90% region": round(c90, 4),
                 "50% ok (0.45-0.55)": 0.45 <= c50 <= 0.55, "90% ok (0.87-0.93)": 0.87 <= c90 <= 0.93})
calT = pd.DataFrame(rows).sort_values(["selected", "horizon"], ascending=[False, True])
calT.to_csv(OUT_DIR / "stepC1b_calibration_tempered.csv", index=False)
print(); print(calT.to_string(index=False))
selT = calT[calT.selected]
print(); print(f"GATE AFTER POST-HOC FIX, EXPLORATORY (selected K = {SELT}):", "PASS" if bool(selT["50% ok (0.45-0.55)"].all() and selT["90% ok (0.87-0.93)"].all()) else "FAIL")
print("50% region coverage by fold:", {f"h{h} K{K}": [round(float(np.mean(r["hdr"][r["fold"] == f] <= 0.5)), 3) for f in range(G.CFG["folds"])] for (h, K), r in resT.items() if K == SELT})
print(pd.DataFrame({f"{lab}, K = 3 tempered": G.collapse_check(resT[(h, 3)]) for h, lab in [("05", "0.5 s"), ("10", "1.0 s")]}).round(3).to_string())"""))

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}})
out = Path(__file__).resolve().parent.parent / "notebooks" / "stepC1_ghost_baseline.ipynb"
nbf.write(nb, out)
print("wrote", out)
