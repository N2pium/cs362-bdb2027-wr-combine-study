"""Step 1a: per-attempt features from 40-yard-dash tracking traces.

Idea: a trace is a list of (time, x, y, speed) at 10 Hz. The dash is a straight line, so distance
covered = |x - x_start|. Time to reach d yards = first moment distance crosses d (linear interpolation
between the two 0.1 s frames that straddle d). The trace begins already moving (~0.6 yd/s), so the true
start is unknown; we compare two start rules instead of trusting one:
  A: first frame in the trace.
  B: first frame with speed >= 1.0 yd/s.
"""
import sys
import numpy as np
import pandas as pd

D, OUT = sys.argv[1], sys.argv[2]
ct = pd.read_csv(D + "/combine_tracking.csv", usecols=[
    "draft_year", "event_id", "nfl_id", "entity_type", "time", "drill_type", "attempt", "x", "y", "s", "a"])
f = ct[(ct.drill_type == "FORTY_YARD_DASH") & (ct.entity_type == "PLAYER")].copy()
f["time"] = pd.to_datetime(f["time"])


def time_to(t, dist, d):
    """first time (s) the monotone-ized distance reaches d; NaN if never."""
    if dist.max() < d:
        return np.nan
    i = np.argmax(dist >= d)          # first frame at/after d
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
        if rule == "A":   # start-free: time between the 10 yd and 30 yd marks (start offset cancels)
            r["t10to30"] = time_to(tt, d, 30) - time_to(tt, d, 10)
    rows.append(r)

df = pd.DataFrame(rows)
df.to_csv(OUT + "/forty_attempt_features.csv", index=False)
print("attempts:", len(df), " players:", df.nfl_id.nunique())
print("trace length (yd) quantiles:\n", df.total_yards.describe(percentiles=[.05, .25, .5, .75]).round(2).to_string())
print("share of attempts that reach 40 yd -> rule A:", df.t40_A.notna().mean().round(3), " rule B:", df.t40_B.notna().mean().round(3))
print(df[["t10_A", "t40_A", "t10_B", "t40_B", "peak_speed", "first_speed"]].describe().round(2).to_string())
