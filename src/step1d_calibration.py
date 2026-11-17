"""Step 1d: calibrate tracking-derived times against official Combine times.

Deming (orthogonal) regression: ordinary least squares assumes x (tracking) is exact and puts all the
error in y. Both are noisy here, so OLS would shrink the slope toward 0. Deming minimises perpendicular
distance (equal error variances, delta=1, fine because both are in seconds).
Rule: pick the (start rule, rep summary) with the smallest residual SD on 2023-24; report on 2025.
"""
import sys
import numpy as np
import pandas as pd

D, OUT = sys.argv[1], sys.argv[2]
feat = pd.read_csv(OUT + "/forty_attempt_features.csv")
cr = pd.read_csv(D + "/combine_results.csv").set_index("nfl_id")
feat["qc_ok"] = (feat.total_yards >= 39) & (feat.t10_A < 3.5)
print("attempts failing QC (short trace or t10>3.5 s):", int((~feat.qc_ok).sum()), "of", len(feat))


def deming(x, y):
    sxx, syy = np.var(x, ddof=1), np.var(y, ddof=1)
    sxy = np.cov(x, y)[0, 1]
    b = (syy - sxx + np.sqrt((syy - sxx) ** 2 + 4 * sxy ** 2)) / (2 * sxy)
    return y.mean() - b * x.mean(), b


def per_player(metric, how, qc=True):
    f = feat[feat.qc_ok] if qc else feat
    g = f.dropna(subset=[metric]).groupby("nfl_id")[metric]
    return (g.mean() if how == "mean" else g.min()).rename("trk")


def evaluate(metric, official, how, qc=True):
    t = per_player(metric, how, qc).to_frame().join(cr[[official, "draft_year", "combine_position"]]).dropna()
    tr, te = t[t.draft_year < 2025], t[t.draft_year == 2025]
    a, b = deming(tr.trk.to_numpy(), tr[official].to_numpy())
    res = te[official] - (a + b * te.trk)
    return dict(metric=metric, official=official, rep=how, qc=qc, n_tune=len(tr), n_test=len(te), a=a, b=b,
                tune_resid_sd=(tr[official] - (a + b * tr.trk)).std(), test_bias=res.mean(),
                test_resid_sd=res.std(), test_loa_low=res.mean() - 1.96 * res.std(),
                test_loa_high=res.mean() + 1.96 * res.std(), test_r=np.corrcoef(te.trk, te[official])[0, 1])


rows = [evaluate(m, o, h, qc) for m, o in (("t40_A", "forty"), ("t40_B", "forty"), ("t10_A", "ten_yd_split"),
                                           ("t10_B", "ten_yd_split")) for h in ("mean", "min") for qc in (True, False)]
cal = pd.DataFrame(rows)
cal.round(3).to_csv(OUT + "/calibration_table.csv", index=False)
print(cal.round(3).to_string(index=False))

print("\nOverlap of the two reliable metrics with the official 40 (all years, mean of reps, QC ok):")
for pos in ("ALL", "WR"):
    tt = pd.concat([per_player("peak_speed", "mean"), per_player("t10to30", "mean")], axis=1, keys=["peak", "t10to30"]).join(cr[["forty", "combine_position", "combine_weight"]]).dropna()
    if pos == "WR":
        tt = tt[tt.combine_position == "WR"]
    print(pos, "n =", len(tt), " r(peak_speed, forty) =", round(tt.peak.corr(tt.forty), 3),
          " r(t10to30, forty) =", round(tt.t10to30.corr(tt.forty), 3), " r(peak, t10to30) =", round(tt.peak.corr(tt.t10to30), 3))
