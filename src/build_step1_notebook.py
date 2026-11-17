"""Builds notebooks/step1_measurement_audit.ipynb from the cell text below (run: python src/build_step1_notebook.py)."""
import nbformat as nbf
from pathlib import Path

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = []

cells.append(md("""# Step 1 - Measurement audit
**Project:** NFL Big Data Bowl 2027 - Does Combine tracking predict WR performance beyond the 40?

**Question for this notebook:** before asking whether tracking *predicts* anything, can we trust it as a *measurement*?
1. Turn raw 40-yard-dash traces into a few numbers (1a).
2. Check each number repeats between a player's two attempts (1b).
3. Check the tracking 40 time agrees with the official time (1c).
4. Check how much of it is already in the official 40 (1d).

Run the cells top to bottom. Data is **not** included: download it from Kaggle yourself (competition rules: do not redistribute it)
and set `DATA_DIR` below. Needs: pandas, numpy, scipy, matplotlib."""))

cells.append(code("""from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy import stats

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
DATA_DIR = ROOT / "raw_data" / "nfl-big-data-bowl-2027"   # <- change if your CSVs live elsewhere
OUT_DIR = ROOT / "out"; OUT_DIR.mkdir(exist_ok=True)
assert (DATA_DIR / "combine_tracking.csv").exists(), f"put the Kaggle CSVs in {DATA_DIR}"
print("data:", DATA_DIR)"""))

cells.append(md("""## 1a. From traces to numbers
A trace is a list of rows `(time, x, y, speed)` at 10 per second. The dash is a straight line, so **distance covered = |x - x_start|**.
The time to reach a distance is found by **linear interpolation** between the two 0.1 s frames on either side of it.

**Problem:** traces start with the player already moving (~0.67 yd/s), so the true start of the run is not recorded. A time measured
from a wrong, *varying* start inherits that error. We try three derivations and keep count (this is what keeps us honest):
- **Rule A** - start at the first frame.
- **Rule B** - start at the first frame with speed >= 1.0 yd/s.
- **t10to30** - time between the 10-yd and 30-yd marks. A start error shifts both marks equally, so it **cancels**.

Also: **peak speed** (maximum of the speed column)."""))

cells.append(code('''ct = pd.read_csv(DATA_DIR / "combine_tracking.csv", usecols=[
    "draft_year", "event_id", "nfl_id", "entity_type", "time", "drill_type", "attempt", "x", "y", "s", "a"])
f = ct[(ct.drill_type == "FORTY_YARD_DASH") & (ct.entity_type == "PLAYER")].copy()
f["time"] = pd.to_datetime(f["time"])

def time_to(t, dist, d):
    """First time the distance reaches d yards (linear interpolation); NaN if the trace never gets there."""
    if dist.max() < d:
        return np.nan
    i = np.argmax(dist >= d)
    if i == 0:
        return t[0]
    frac = (d - dist[i - 1]) / (dist[i] - dist[i - 1])
    return t[i - 1] + frac * (t[i] - t[i - 1])

rows = []
for (ev, pid, att, yr), g in f.groupby(["event_id", "nfl_id", "attempt", "draft_year"]):
    g = g.sort_values("time")
    t = (g.time - g.time.iloc[0]).dt.total_seconds().to_numpy()
    x, s = g.x.to_numpy(), g.s.to_numpy()
    r = dict(draft_year=yr, event_id=ev, nfl_id=int(pid), attempt=att, n_frames=len(g),
             total_yards=abs(x[-1] - x[0]), peak_speed=s.max(), max_accel=g.a.max(), first_speed=s[0])
    for rule, start in (("A", 0), ("B", int(np.argmax(s >= 1.0)) if (s >= 1.0).any() else None)):
        if start is None:
            continue
        d = np.maximum.accumulate(np.abs(x[start:] - x[start]))
        tt = t[start:]
        r[f"t10_{rule}"] = time_to(tt, d, 10) - tt[0]
        r[f"t40_{rule}"] = time_to(tt, d, 40) - tt[0]
        if rule == "A":
            r["t10to30"] = time_to(tt, d, 30) - time_to(tt, d, 10)
    rows.append(r)

feat = pd.DataFrame(rows)
feat["qc_ok"] = (feat.total_yards >= 39) & (feat.t10_A < 3.5)   # drop short traces / a 6-second 'first 10 yards'
feat.to_csv(OUT_DIR / "forty_attempt_features.csv", index=False)
print("attempts:", len(feat), "| players:", feat.nfl_id.nunique(), "| failing QC:", int((~feat.qc_ok).sum()))
print("share of attempts reaching 40 yd -> rule A:", feat.t40_A.notna().mean().round(3), "rule B:", feat.t40_B.notna().mean().round(3))
feat[["t10_A", "t40_A", "t10_B", "t40_B", "t10to30", "peak_speed"]].describe().round(2)'''))

cells.append(md("""## 1b. Do the numbers repeat? (reliability)
For each player with exactly two attempts we have a pair (rep 1, rep 2). **Reliability** asks: of all the variation across these
numbers, how much is stable player differences, and how much is rep-to-rep wobble?
- **Pearson / Spearman r** - how well rep 1 predicts rep 2 (Spearman resists a single bad trace).
- **ICC(2,1)** - between-player variance / total variance, from a two-way ANOVA.
- **Spearman-Brown** - reliability of the *mean of 2 reps*: `2r / (1 + r)`.
- **SEM** - `SD * sqrt(1 - r)`: typical measurement error in the metric's own units.

**Gate chosen in advance:** Spearman-Brown >= 0.70 to be allowed into any model.
**Important:** report reliability for **WRs only**. Mixing positions makes metrics look more repeatable than they are
(range restriction: big differences between players hide rep-to-rep noise)."""))

cells.append(code('''pos = pd.read_csv(DATA_DIR / "combine_results.csv").set_index("nfl_id").combine_position
n_att = feat.groupby("nfl_id").attempt.transform("size")
two = feat[(n_att == 2) & feat.qc_ok].sort_values(["nfl_id", "attempt"]).copy()
two = two[two.groupby("nfl_id").attempt.transform("size") == 2]          # QC may have removed one rep
two["rep"] = two.groupby("nfl_id").cumcount() + 1

def icc21(a, b):
    X = np.column_stack([a, b]); n, k = X.shape; gm = X.mean()
    msr = k * ((X.mean(1) - gm) ** 2).sum() / (n - 1)
    msc = n * ((X.mean(0) - gm) ** 2).sum() / (k - 1)
    mse = ((X - X.mean(1, keepdims=True) - X.mean(0) + gm) ** 2).sum() / ((n - 1) * (k - 1))
    return (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)

def reliability(sub, label, metrics=("peak_speed", "max_accel", "t10_A", "t10_B", "t40_A", "t40_B", "t10to30")):
    out = []
    for m in metrics:
        w = sub.pivot(index="nfl_id", columns="rep", values=m).dropna()
        if len(w) < 10:
            continue
        a, b = w[1].to_numpy(), w[2].to_numpy()
        r = np.corrcoef(a, b)[0, 1]; sd = np.concatenate([a, b]).std(ddof=1)
        out.append(dict(group=label, metric=m, n=len(w), pearson=r, spearman=stats.spearmanr(a, b)[0], icc=icc21(a, b),
                        spearman_brown=2 * r / (1 + r), sem=sd * np.sqrt(1 - r), sd=sd))
    return pd.DataFrame(out)

rel = pd.concat([reliability(two, "all"), reliability(two[two.nfl_id.map(pos) == "WR"], "WR")]).round(3)
rel["passes_gate"] = rel.spearman_brown >= 0.70
rel.to_csv(OUT_DIR / "reliability_table.csv", index=False)
rel'''))

cells.append(code('''# Look at it: rep 1 vs rep 2 for the two metrics that pass the gate (WRs only)
wr = two[two.nfl_id.map(pos) == "WR"]
fig, ax = plt.subplots(1, 2, figsize=(9, 4))
for a_, m in zip(ax, ["peak_speed", "t10to30"]):
    w = wr.pivot(index="nfl_id", columns="rep", values=m).dropna()
    a_.scatter(w[1], w[2], s=14); lo, hi = w.values.min(), w.values.max()
    a_.plot([lo, hi], [lo, hi], "k--", lw=1); a_.set_title(f"{m} (WR, n={len(w)})"); a_.set_xlabel("rep 1"); a_.set_ylabel("rep 2")
plt.tight_layout(); plt.savefig(OUT_DIR / "rep_vs_rep_wr.png", dpi=130); plt.show()'''))

cells.append(md("""**Reading 1b:** peak speed and the 10-to-30-yd time repeat well for WRs; time-to-10/40 yd (which depend on the unrecorded start)
and max acceleration do not. A failed metric is a finding, not a bug - it simply cannot be used as a predictor."""))

cells.append(md("""## 1c. Does the tracking 40 match the official 40? (calibration)
We fit `official ~ a + b * tracking` with **Deming (orthogonal) regression**. Ordinary least squares assumes the x variable is exact and
would flatten the slope; here *both* are noisy seconds, so Deming minimises perpendicular distance.

**Honest-testing rule:** choose the best option (start rule, mean-vs-fastest rep) on the **2023-24** classes only, then report the
**2025** class as an unseen check. Agreement is summarised by bias and **limits of agreement** (Bland-Altman): bias +/- 1.96 SD of the residuals."""))

cells.append(code('''cr = pd.read_csv(DATA_DIR / "combine_results.csv").set_index("nfl_id")

def deming(x, y):
    sxx, syy, sxy = np.var(x, ddof=1), np.var(y, ddof=1), np.cov(x, y)[0, 1]
    b = (syy - sxx + np.sqrt((syy - sxx) ** 2 + 4 * sxy ** 2)) / (2 * sxy)
    return y.mean() - b * x.mean(), b

def per_player(metric, how, qc=True):
    g = (feat[feat.qc_ok] if qc else feat).dropna(subset=[metric]).groupby("nfl_id")[metric]
    return (g.mean() if how == "mean" else g.min()).rename("trk")

def evaluate(metric, official, how, qc=True):
    t = per_player(metric, how, qc).to_frame().join(cr[[official, "draft_year"]]).dropna()
    tr, te = t[t.draft_year < 2025], t[t.draft_year == 2025]
    a, b = deming(tr.trk.to_numpy(), tr[official].to_numpy())
    res = te[official] - (a + b * te.trk)
    return dict(metric=metric, official=official, rep=how, qc=qc, n_tune=len(tr), n_test=len(te), a=a, b=b,
                tune_resid_sd=(tr[official] - (a + b * tr.trk)).std(), test_bias=res.mean(), test_resid_sd=res.std(),
                loa_low=res.mean() - 1.96 * res.std(), loa_high=res.mean() + 1.96 * res.std(), test_r=np.corrcoef(te.trk, te[official])[0, 1])

cal = pd.DataFrame([evaluate(m, o, h, qc) for m, o in (("t40_A", "forty"), ("t40_B", "forty"), ("t10_A", "ten_yd_split"), ("t10_B", "ten_yd_split"))
                    for h in ("mean", "min") for qc in (True, False)]).round(3)
cal.to_csv(OUT_DIR / "calibration_table.csv", index=False)
best = cal[(cal.official == "forty") & cal.qc].sort_values("tune_resid_sd").iloc[0]   # chosen on 2023-24 ONLY
print("best 40 option (by 2023-24 residual SD):\\n", best.to_string())
cal'''))

cells.append(code('''# Bland-Altman on the unseen 2025 class for the chosen option
t = per_player(best.metric, best.rep).to_frame().join(cr[["forty", "draft_year"]]).dropna()
te = t[t.draft_year == 2025]; pred = best.a + best.b * te.trk
fig, ax = plt.subplots(1, 2, figsize=(9, 4))
ax[0].scatter(te.forty, pred, s=12); lo, hi = te.forty.min(), te.forty.max(); ax[0].plot([lo, hi], [lo, hi], "k--", lw=1)
ax[0].set_xlabel("official 40 (s)"); ax[0].set_ylabel("calibrated tracking 40 (s)"); ax[0].set_title(f"2025 class, n={len(te)}")
ax[1].scatter((te.forty + pred) / 2, te.forty - pred, s=12)
for v in (best.test_bias, best.loa_low, best.loa_high):
    ax[1].axhline(v, color="k" if v == best.test_bias else "r", ls="--", lw=1)
ax[1].set_xlabel("mean of the two (s)"); ax[1].set_ylabel("official - tracking (s)"); ax[1].set_title("Bland-Altman")
plt.tight_layout(); plt.savefig(OUT_DIR / "calibration_2025.png", dpi=130); plt.show()'''))

cells.append(md("""## 1d. How much of the tracking signal is already in the official 40?
The model will ask whether tracking adds anything **beyond** the official 40. If a tracking metric is mostly a re-measurement of the 40, there is little left to add.
We check the correlations, **WRs only**."""))

cells.append(code('''tt = pd.concat([per_player("peak_speed", "mean"), per_player("t10to30", "mean")], axis=1, keys=["peak_speed", "t10to30"])
tt = tt.join(cr[["forty", "combine_position"]]).dropna(); tt = tt[tt.combine_position == "WR"]
print(f"WR n={len(tt)}")
print(tt[["peak_speed", "t10to30", "forty"]].corr().round(3))
print("shared variance with official 40 (r^2): peak_speed", round(tt.peak_speed.corr(tt.forty) ** 2, 2), "| t10to30", round(tt.t10to30.corr(tt.forty) ** 2, 2))'''))

cells.append(md("""## What this step decided
- Features allowed into the Step 5 model **M1** (passed the 0.70 gate, chosen before seeing any on-field outcome): **peak speed** and **10-to-30-yd time**.
- Start-dependent times, max acceleration and the tracking 10-yd split are **not** used.
- Derivations tried: 3 start rules x 2 rep summaries x 2 filters. Report this count in the writeup.
- Caveat: `t40` exists only for ~72-80% of attempts (traces ending short of 40 yd); whether those missing are random was **not** checked.
- Expect a small added value in Step 5: both features overlap strongly with the official 40."""))

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}})
out_dir = Path(__file__).resolve().parent.parent / "notebooks"
out_dir.mkdir(exist_ok=True)
(out_dir / "step1_measurement_audit.ipynb").write_text(nbf.writes(nb), encoding="utf-8")
print("wrote notebook with", len(cells), "cells")
