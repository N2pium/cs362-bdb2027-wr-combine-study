"""Extension C shared logic: kinematics, break (apex) detection and the canonical frame.

Angle convention of the data: `dir` is degrees clockwise from +y, so vx = s*sin(dir), vy = s*cos(dir)
and heading = atan2(vx, vy). Everything is computed per (game_id, play_id, nfl_id), never across plays.

Detector settings live in SETTINGS. They may be changed only from trajectory plots, never from
reliability or outcome results, and every change is logged in PLAN.md (Extension C).
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "out" / "cache_stepC"
OUT_DIR = ROOT / "out"
KEY = ["game_id", "play_id", "nfl_id"]

SETTINGS = {
    "sg_window": 5,        # Savitzky-Golay window in frames (0.5 s), order 2
    "sg_order": 2,
    "chord": 3,            # turn is measured between the path over the previous / next 0.3 s
    "min_speed": 1.5,      # yd/s at the apex (smoothed speed)
    "half_window": 10,     # frames each side of the apex: [t0 - 1.0 s, t0 + 1.0 s]
    "approach": 5,         # frames used for the approach direction (t0 - 0.5 s -> t0)
    "entry_after_snap": True,   # the whole window, including the entry state at t0 - 1.0 s, starts at or after the snap
    "require_local_max": True,  # the apex must be a local peak of the turn, not the edge of the allowed frames
    "turn_window": (15.0, 90.0),  # sharpness: degrees of turn at the apex (0.3 s before vs 0.3 s after)
    "total_window": (45.0, 135.0),  # size: degrees between the direction 1.0 s before and 1.0 s after the apex
    "min_breaks": 20,           # breaks per player for Stage 2; proposed in Stage 0
}
# Ball events that close the window ("pass_arrived / catch").
END_EVENTS = ["pass_arrived", "pass_outcome_caught", "pass_outcome_incomplete", "pass_outcome_interception",
              "pass_outcome_touchdown", "dropped_pass", "pass_tipped", "autoevent_passinterrupted"]


def wrap180(deg):
    """Wrapped angle difference in [-180, 180): ((d + 180) mod 360) - 180."""
    return (np.asarray(deg) + 180.0) % 360.0 - 180.0


def smooth_kinematics(x, y, dt, window=None, order=None):
    """Savitzky-Golay position, velocity and acceleration from the same local quadratic fit."""
    w = window or SETTINGS["sg_window"]; p = order or SETTINGS["sg_order"]
    f = lambda v, d: savgol_filter(v, w, p, deriv=d, delta=dt, mode="interp")
    xs, ys, vx, vy, ax, ay = f(x, 0), f(y, 0), f(x, 1), f(y, 1), f(x, 2), f(y, 2)
    sp = np.hypot(vx, vy)
    heading = np.degrees(np.arctan2(vx, vy)) % 360.0                 # clockwise from +y, like `dir`
    safe = np.maximum(sp, 1e-6)
    a_tan = (vx * ax + vy * ay) / safe                               # along the path: speeding up / slowing down
    a_nrm = (vx * ay - vy * ax) / safe                               # across the path: turning (>0 = counter-clockwise)
    return {"xs": xs, "ys": ys, "vx": vx, "vy": vy, "speed": sp, "heading": heading, "a_tan": a_tan, "a_nrm": a_nrm}


def chord_turn(xs, ys, c=None):
    """Signed turn (degrees) between the path over the previous c frames and the next c frames.
    Positive = counter-clockwise on the field map (a turn to the runner's left). NaN near the ends.
    Uses displacements only, so it stays finite at the near-stops of hard cuts (no division by speed)."""
    c = c or SETTINGS["chord"]
    n = len(xs); out = np.full(n, np.nan)
    if n < 2 * c + 1: return out
    ux, uy = xs[c:-c] - xs[:-2 * c], ys[c:-c] - ys[:-2 * c]
    wx, wy = xs[2 * c:] - xs[c:-c], ys[2 * c:] - ys[c:-c]
    out[c:-c] = np.degrees(np.arctan2(ux * wy - uy * wx, ux * wx + uy * wy))
    return out


def canonical(px, py, i, turn_sign, approach=None):
    """Translate frame i to (0, 0), rotate the approach direction (i - approach -> i) onto +y,
    and mirror so the break turns toward +x. Returns (X, Y) for all frames passed in."""
    k = approach or SETTINGS["approach"]
    dx, dy = px - px[i], py - py[i]
    ux, uy = px[i] - px[i - k], py[i] - py[i - k]
    n = np.hypot(ux, uy)
    if n < 1e-9: return None
    ux, uy = ux / n, uy / n
    Y = dx * ux + dy * uy                 # along the approach
    X = dx * uy - dy * ux                 # to the runner's right
    if turn_sign > 0: X = -X              # counter-clockwise = left turn: mirror so it goes to +x
    return X, Y


def detect_break(g, dt=0.1):
    """One trace (sorted by time) -> dict for its apex, or (None, reason)."""
    S = SETTINGS; H = S["half_window"]
    ev = g["event"].to_numpy(dtype=object)
    n = len(g)
    snap = np.flatnonzero(ev == "ball_snap")
    pf = np.flatnonzero(ev == "pass_forward")
    if len(snap) == 0: return None, "no_snap"
    if len(pf) == 0: return None, "no_pass_forward"
    snap_i, pf_i = int(snap[0]), int(pf[0])
    if pf_i <= snap_i: return None, "pass_before_snap"
    ends = np.flatnonzero(np.isin(ev, END_EVENTS) & (np.arange(n) > pf_i))
    end_i = int(ends[0]) if len(ends) else n - 1
    k = smooth_kinematics(g["x"].to_numpy(float), g["y"].to_numpy(float), dt)
    turn = chord_turn(k["xs"], k["ys"])
    idx = np.arange(n)
    ok = (k["speed"] >= S["min_speed"]) & (idx >= snap_i) & (idx <= pf_i) & (idx + H < end_i) & ~np.isnan(turn)
    ok &= (idx - H >= snap_i) if S["entry_after_snap"] else (idx - H >= 0)
    if not ok.any(): return None, "no_eligible_frame"
    i = int(np.argmax(np.where(ok, np.abs(turn), -1.0)))
    a = np.abs(turn)
    local_max = bool(a[i] >= np.nan_to_num(a[i - 1], nan=-1) and a[i] >= np.nan_to_num(a[i + 1], nan=-1))
    if S["require_local_max"] and not local_max: return None, "apex_on_edge"
    sign = 1.0 if turn[i] > 0 else -1.0
    win = slice(i - H, i + H + 1)
    can = canonical(k["xs"][win], k["ys"][win], H, sign)
    if can is None: return None, "no_approach_motion"
    X, Y = can
    # canonical velocity at t0 - 1.0 s (entry state): rotate/mirror the same way as positions
    ux, uy = k["xs"][i] - k["xs"][i - S["approach"]], k["ys"][i] - k["ys"][i - S["approach"]]
    nn = np.hypot(ux, uy); ux, uy = ux / nn, uy / nn
    evx = k["vx"][i - H] * uy - k["vy"][i - H] * ux
    evy = k["vx"][i - H] * ux + k["vy"][i - H] * uy
    if sign > 0: evx = -evx
    dir_raw = g["dir"].to_numpy(float)
    row = {
        "t0": i, "snap_i": snap_i, "pf_i": pf_i, "end_i": end_i, "n_frames": n,
        "t0_after_snap": (i - snap_i) * dt, "t0_before_pass": (pf_i - i) * dt,
        "entry_after_snap": (i - H - snap_i) * dt,                       # < 0: the window starts before the snap
        "turn_deg": float(a[i]), "turn_side": "L" if sign > 0 else "R", "local_max": local_max,
        "total_deg": float(abs(np.degrees(np.arctan2((X[3] - X[0]) * (Y[2 * H] - Y[2 * H - 3]) - (Y[3] - Y[0]) * (X[2 * H] - X[2 * H - 3]),
                                                     (X[3] - X[0]) * (X[2 * H] - X[2 * H - 3]) + (Y[3] - Y[0]) * (Y[2 * H] - Y[2 * H - 3]))))),
        "heading_change": float(abs(wrap180(k["heading"][i + S["chord"]] - k["heading"][i - S["chord"]]))),
        "dir_change": float(abs(wrap180(dir_raw[i + S["chord"]] - dir_raw[i - S["chord"]]))),
        "speed_t0": float(k["speed"][i]),                                 # execution: reporting only, never a model input
        "speed_min_window": float(k["speed"][win].min()),                 # execution: reporting only
        "entry_speed": float(k["speed"][i - H]),
        "entry_heading": float(np.degrees(np.arctan2(evx, evy))),         # canonical heading at t0 - 1.0 s (0 = along approach)
        "x05": float(X[H + 5]), "y05": float(Y[H + 5]), "x10": float(X[2 * H]), "y10": float(Y[2 * H]),
        "a_tan_min": float(k["a_tan"][i - H:i + 1].min()), "a_nrm_peak": float(np.abs(k["a_nrm"][win]).max()),
    }
    return row, (np.c_[X, Y].astype(np.float32), np.c_[g["x"].to_numpy(float)[win], g["y"].to_numpy(float)[win]].astype(np.float32))


def load_tracking(season):
    t = pd.read_parquet(CACHE / f"tracking_wr_{season}.parquet")
    t["ts"] = pd.to_datetime(t["time"])
    return t.sort_values(KEY + ["ts"]).reset_index(drop=True)


def detect_all(verbose=True):
    """Run the detector over all cached seasons. Returns (breaks table, canonical windows, raw windows, drop counts)."""
    keys = pd.read_csv(CACHE / "route_keys.csv")
    rows, can, raw, drops = [], [], [], {}
    for season in (2023, 2024, 2025):
        t = load_tracking(season)
        for key, g in t.groupby(KEY, sort=False):
            d = g["ts"].diff().dt.total_seconds().to_numpy()[1:]
            if len(g) < 2 * SETTINGS["half_window"] + 1 or not np.allclose(d, d[0], atol=1e-3):
                drops["short_or_uneven_dt"] = drops.get("short_or_uneven_dt", 0) + 1; continue
            row, extra = detect_break(g, dt=float(d[0]))
            if row is None:
                drops[extra] = drops.get(extra, 0) + 1; continue
            rows.append(dict(zip(KEY, key), **row)); can.append(extra[0]); raw.append(extra[1])
        if verbose: print(season, "breaks so far:", len(rows))
        del t
    B = pd.DataFrame(rows).merge(keys, on=KEY, how="left")
    lo, hi = SETTINGS["turn_window"]
    tlo, thi = SETTINGS["total_window"]
    B["in_window"] = B.turn_deg.between(lo, hi) & B.total_deg.between(tlo, thi)
    return B, np.stack(can), np.stack(raw), drops


if __name__ == "__main__":
    B, can, raw, drops = detect_all()
    B.to_csv(OUT_DIR / "stepC_breaks.csv", index=False)
    np.savez_compressed(OUT_DIR / "stepC_windows.npz", canonical=can, raw=raw)
    pd.Series(drops, name="routes").rename_axis("reason").to_csv(OUT_DIR / "stepC0_drop_reasons.csv")
    print("apexes:", len(B), "| players:", B.nfl_id.nunique(), "| in turn window:", int(B.in_window.sum()), "| dropped:", drops)
