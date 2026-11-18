"""Extension C, Stage 4: Combine cornering reps (COMEBACK, CURL, SLOT_STRIKE).

Rules are in PLAN.md (Extension C, Stage 4). This module reads Combine tracking only; it never reads game drive or
separation. Row-level outputs go to out/cache_stepC/ (git-ignored, CC BY-NC raw-derived).
"""
from pathlib import Path
import numpy as np
import pandas as pd
import stepC_kinematics as K

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "raw_data" / "nfl-big-data-bowl-2027"
CACHE = ROOT / "out" / "cache_stepC"
DRILLS = ("COMEBACK_ROUTE_RIGHT", "CURL_ROUTE_RIGHT", "SLOT_STRIKE_ROUTE_LEFT")
REP_KEYS = ["draft_year", "drill_name", "nfl_id", "event_id", "attempt"]
C4 = {"half": 5,          # +-0.5 s around the apex: speed-retention window
      "plot_half": 10,    # +-1.0 s kept for plots only
      "min_half": 3,      # +-0.3 s for the sensitivity metric (minimum speed)
      # set from trajectory plots (out/stepC4_detector_check.png), logged in PLAN.md:
      "min_speed": None,          # no speed floor: hard plants drop below 1.5 yd/s and were being skipped
      "stem_peak_min": 3.0,       # stem top speed = first local speed maximum above 3.0 yd/s
      "search_after_peak": 2.0}   # apex searched from the stem peak to 2.0 s after it (skips start wobble, later turns)


def load_reps(year):
    """Combine rows for the three drills, one draft year, players only; cached as parquet."""
    f = CACHE / f"combine_reps_{year}.parquet"
    if f.exists(): return pd.read_parquet(f)
    cols = ["draft_year", "event_id", "nfl_id", "entity_type", "time", "drill_name", "attempt", "x", "y", "s"]
    parts = []
    for ch in pd.read_csv(DATA_DIR / "combine_tracking.csv", usecols=cols, chunksize=500_000):
        parts.append(ch[(ch.draft_year == year) & (ch.entity_type == "PLAYER") & ch.drill_name.isin(DRILLS)].drop(columns="entity_type"))
    d = pd.concat(parts)
    d["time"] = pd.to_datetime(d["time"])
    d = d.sort_values(REP_KEYS + ["time"]).reset_index(drop=True)
    CACHE.mkdir(parents=True, exist_ok=True); d.to_parquet(f)
    return d


def detect_rep(g, dt=0.1):
    """One rep (sorted by time) -> (row, window) or (None, reason). Same smoothing and apex rule as Stage 0,
    without the game angle window (the drill fixes the route) and without snap / pass events (Combine has none)."""
    t = (g.time - g.time.iloc[0]).dt.total_seconds().to_numpy()
    if len(t) < 2 * C4["half"] + 1 + 2 * K.SETTINGS["chord"]: return None, "too_short"
    if np.any(np.abs(np.diff(t) - dt) > 0.02): return None, "missing_frames"
    k = K.smooth_kinematics(g.x.to_numpy(float), g.y.to_numpy(float), dt)
    turn = K.chord_turn(k["xs"], k["ys"]); n = len(t); idx = np.arange(n); H = C4["half"]
    sp0 = k["speed"]
    pk = np.flatnonzero((sp0[1:-1] >= sp0[:-2]) & (sp0[1:-1] >= sp0[2:]) & (sp0[1:-1] >= C4["stem_peak_min"])) + 1
    if len(pk) == 0: return None, "no_stem_peak"
    peak = int(pk[0])                                                         # top speed of the stem: first speed peak
    ok = ~np.isnan(turn) & (idx - H >= 0) & (idx + H < n) & (idx >= peak) & (t <= t[peak] + C4["search_after_peak"])
    if C4["min_speed"] is not None: ok &= k["speed"] >= C4["min_speed"]
    if not ok.any(): return None, "no_eligible_frame"
    a = np.abs(turn); i = int(np.argmax(np.where(ok, a, -1.0)))
    if not (a[i] >= np.nan_to_num(a[i - 1], nan=-1) and a[i] >= np.nan_to_num(a[i + 1], nan=-1)): return None, "apex_on_edge"
    sp = k["speed"]; P = C4["plot_half"]; lo, hi = max(i - P, 0), min(i + P + 1, n)
    m = C4["min_half"]
    cx, cy = k["xs"][i - H:i + H + 1], k["ys"][i - H:i + H + 1]
    u0 = np.array([cx[H] - cx[0], cy[H] - cy[0]]); u1 = np.array([cx[-1] - cx[H], cy[-1] - cy[H]])
    total = float(np.degrees(np.arccos(np.clip(u0 @ u1 / (np.linalg.norm(u0) * np.linalg.norm(u1) + 1e-9), -1, 1))))
    row = {"t0": i, "n_frames": n, "turn_deg": float(a[i]), "total_deg_05": total,
           "speed_entry": float(sp[i - H]), "speed_t0": float(sp[i]), "speed_exit": float(sp[i + H]),
           "retention": float(sp[i + H] / sp[i - H]) if sp[i - H] > 0 else np.nan,
           "speed_min_03": float(sp[i - m:i + m + 1].min())}
    win = {"speed": np.pad(sp[lo:hi], (lo - (i - P), (i + P + 1) - hi), constant_values=np.nan),
           "x": k["xs"] - k["xs"][i], "y": k["ys"] - k["ys"][i]}
    return row, win


def detect_all(years=(2023, 2024, 2025)):
    rows, drops, wins = [], [], []
    for yr in years:
        d = load_reps(yr)
        for key, g in d.groupby(REP_KEYS, sort=False):
            rec = dict(zip(REP_KEYS, key))
            out, w = detect_rep(g)
            if out is None: drops.append({**rec, "reason": w}); continue
            rows.append({**rec, **out}); wins.append(w)
    R = pd.DataFrame(rows); D = pd.DataFrame(drops)
    R.to_csv(CACHE / "combine_rep_metrics.csv", index=False)
    audit = (pd.concat([R.assign(reason="kept")[REP_KEYS + ["reason"]], D]) if len(D) else R.assign(reason="kept"))
    audit = audit.groupby(["drill_name", "draft_year", "reason"]).size().rename("reps").reset_index()
    audit.to_csv(ROOT / "out" / "stepC4_rep_audit.csv", index=False)
    return R, D, wins, audit


if __name__ == "__main__":
    R, D, wins, audit = detect_all()
    print(audit.to_string(index=False))
