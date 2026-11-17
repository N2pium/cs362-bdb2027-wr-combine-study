"""Builds notebooks/stepR1_route_drill_audit.ipynb (run: python src/build_stepR1_notebook.py)."""
import nbformat as nbf
from pathlib import Path

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = []

cells.append(md("""# Step R1 - Measurement audit of Combine route drills
**Project:** NFL Big Data Bowl 2027 - Does Combine tracking predict WR performance beyond the 40?

**Plain-language idea.** Step 5 tested tracking from a straight-line sprint. But separation is earned at the break of a route, and the Combine also tracked receivers running routes.
Before using any new number we repeat the lesson of Step 1: **a measurement that does not repeat cannot predict anything.**

**The catch.** Almost every receiver ran each route once, so we cannot compare two tries at the same route. Instead we ask whether a receiver's cuts agree **across different routes**.

**Methods you will meet here**
- **Break detection**: find the moment of hardest turning in a route from the tracking data.
- **Z-scoring within drill and year**: a curl and a post have different typical speeds, and venues differ by year. Scoring each route against others on the same drill in the same year makes them comparable.
- **Split-half reliability across routes**: split each player's routes in two, and see if the half averages agree. Spearman-Brown then estimates the reliability of the full average.

**Rules fixed before running** (in `PLAN.md`): routes, feature definitions, the 0.70 gate and the selection rule. **No skill score is used here.**"""))

cells.append(code("""from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
DATA_DIR = ROOT / "raw_data" / "nfl-big-data-bowl-2027"
OUT_DIR = ROOT / "out"
RNG = np.random.default_rng(362)
ROUTES = ["SLANT_ROUTE_LEFT", "CURL_ROUTE_RIGHT", "DAGGER_ROUTE_LEFT", "COMEBACK_ROUTE_RIGHT", "POST_CORNER_ROUTE_LEFT", "POST_CORNER_ROUTE_RIGHT",
          "SLOT_SAIL_ROUTE_RIGHT", "SLOT_STRIKE_ROUTE_LEFT", "SPEED_OUT_ROUTE_LEFT", "SPEED_OUT_LEFT"]
FEATS = ["route_peak_speed", "peak_turn", "max_decel", "speed_retained", "reaccel"]

cr = pd.read_csv(DATA_DIR / "combine_results.csv").set_index("nfl_id")
wr = cr[cr.combine_position == "WR"]
ct = pd.read_csv(DATA_DIR / "combine_tracking.csv")
t = ct[(ct.entity_type == "PLAYER") & ct.nfl_id.isin(wr.index) & ct.drill_name.isin(ROUTES)].copy()
t["ts"] = pd.to_datetime(t.time)
t = t.sort_values(["event_id", "nfl_id", "ts"])
print("route traces:", t.groupby(["event_id", "nfl_id"]).ngroups, "| WRs:", t.nfl_id.nunique())"""))

cells.append(md("""## R1a. Find the break, then measure around it
The data arrive at 10 frames per second, so 0.2 s is 2 frames. **Turn rate** is the angle between the path over the previous 0.3 s and the next 0.3 s. The break is the frame of hardest turning, skipping the first second (the release) and anything under 1.5 yd/s, so a player standing around cannot count.
Our first detector used the `dir` column and a 3 yd/s floor. The plots in R1b showed it landing on the release or missing the cut, so it was replaced before any reliability number was computed.

From the break we measure how the receiver handles it: how hard they slow down (`max_decel`), how much speed they keep (`speed_retained`), how sharply they turn (`peak_turn`), and how hard they accelerate out (`reaccel`). `route_peak_speed` is included to see whether the route drills simply repeat the 40."""))

cells.append(code("""def trace_features(g):
    s, xy = g.s.to_numpy(), g[["x", "y"]].to_numpy()
    N = len(s)
    if N < 20: return None
    turn, rate = np.full(N, np.nan), np.full(N, np.nan)
    u, v = xy[3:-3] - xy[:-6], xy[6:] - xy[3:-3]             # path before and after each frame, 0.3 s each way
    cos = (u * v).sum(axis=1) / np.maximum(np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1), 1e-9)
    turn[3:-3] = np.degrees(np.arccos(np.clip(cos, -1, 1))) / 0.6
    rate[2:-2] = (s[4:] - s[:-4]) / 0.4
    ok = (s >= 1.5) & (np.arange(N) >= 10) & (np.arange(N) < N - 5) & ~np.isnan(turn)
    if not ok.any(): return None
    b = int(np.argmax(np.where(ok, turn, -1)))
    win = lambda lo, hi: np.arange(max(b + lo, 0), min(b + hi + 1, N))
    entry = s[win(-10, -2)].max()
    w_low = win(-3, 5); low_i = w_low[np.argmin(s[w_low])]
    after = np.arange(low_i, min(low_i + 11, N))
    return {"break_i": b, "route_peak_speed": s.max(), "peak_turn": turn[b], "max_decel": -np.nanmin(rate[win(-8, 2)]), "speed_retained": s[low_i] / entry,
            "reaccel": np.nanmax(rate[after]) if np.isfinite(rate[after]).any() else np.nan}

rows = []
for (ev, pid), g in t.groupby(["event_id", "nfl_id"]):
    f = trace_features(g)
    if f: rows.append({"event_id": ev, "nfl_id": pid, "drill_name": g.drill_name.iloc[0], "draft_year": g.draft_year.iloc[0], "attempt": g.attempt.iloc[0], **f})
R = pd.DataFrame(rows)
print("routes with a break:", len(R), "of", t.groupby(["event_id", "nfl_id"]).ngroups)
print(R.groupby("drill_name")[FEATS].median().round(2).to_string())"""))

cells.append(md("""## R1b. Does the detector find real breaks?
Look before trusting. Each panel is one real route, and the orange dot is the detected break. If dots land on real cuts, the features mean what we say they mean."""))

cells.append(code("""rs = np.random.default_rng(5)
show = [R[R.drill_name == r].iloc[rs.integers((R.drill_name == r).sum())] for r in ROUTES[:8]]
fig, axes = plt.subplots(2, 4, figsize=(12, 6), facecolor="#fcfcfb")
for ax, r in zip(axes.flat, show):
    g = t[(t.event_id == r.event_id) & (t.nfl_id == r.nfl_id)]
    ax.plot(g.x, g.y, color="#2a78d6", lw=2); ax.plot(g.x.iloc[0], g.y.iloc[0], "o", color="#52514e", ms=5)
    ax.plot(g.x.iloc[r.break_i], g.y.iloc[r.break_i], "o", color="#eb6834", ms=9)
    ax.set_title(r.drill_name.replace("_ROUTE", "").lower(), fontsize=9, loc="left"); ax.set_aspect("equal", "datalim"); ax.tick_params(labelsize=7)
fig.suptitle("Grey dot = start, orange dot = detected break", x=0.01, ha="left", fontsize=10)
plt.tight_layout(); plt.savefig(OUT_DIR / "route_break_examples.png", dpi=120); plt.show()"""))

cells.append(md("""## R1c. Build player scores
The medians in R1a and the plots in R1b show that only three routes have a real hard cut: **comeback, curl and slot strike**, where speed falls to 20-40% of entry speed.
On the others receivers round a curve and keep 84-99% of their speed, so there is no break to measure. So break features use only those three routes (minimum 2 per player). `route_peak_speed` needs no break, so it uses all ten (minimum 4).
Each feature is z-scored within drill and draft year, then averaged per player."""))

cells.append(code("""HARD = ["COMEBACK_ROUTE_RIGHT", "CURL_ROUTE_RIGHT", "SLOT_STRIKE_ROUTE_LEFT"]
BREAK = ["peak_turn", "max_decel", "speed_retained", "reaccel"]
Zr = R.copy()
Zr[FEATS] = Zr.groupby(["drill_name", "draft_year"])[FEATS].transform(lambda c: (c - c.mean()) / c.std())
H = Zr[Zr.drill_name.isin(HARD)]

def scores(frame, feat, min_routes):
    g = frame.dropna(subset=[feat]).groupby("nfl_id")[feat]
    return g.mean()[g.size() >= min_routes]

per = pd.DataFrame({f: scores(H, f, 2) for f in BREAK}).join(scores(Zr, "route_peak_speed", 4), how="outer")[FEATS]
per.to_csv(OUT_DIR / "route_drill_features.csv")
print("WRs with a score:", per.notna().sum().to_dict())
print("hard-cut routes per WR:", H.groupby("nfl_id").size().value_counts().sort_index().to_dict())"""))

cells.append(md("""## R1d. Reliability across routes
Split each player's routes at random into two halves and correlate the half means. Average over 500 splits, then apply Spearman-Brown. The bootstrap resamples players for a 95% interval.
**Gate: 0.70**, the same bar as Step 1. With three routes each half holds only one or two routes, so this is a rough estimate. The last rows show break features on all ten routes for comparison; **they cannot pass the gate**."""))

cells.append(code("""def spearman_brown(frame, feat, min_routes, rng, pick=None, splits=500):
    f = frame.dropna(subset=[feat])
    ids = f.groupby("nfl_id").size(); ids = ids[ids >= min_routes].index.to_numpy()
    f = f[f.nfl_id.isin(ids)]
    v, ri = f[feat].to_numpy(), np.searchsorted(ids, f.nfl_id.to_numpy())
    if pick == "boot": wt = np.bincount(rng.integers(len(ids), size=len(ids)), minlength=len(ids))
    rs_ = []
    for _ in range(splits):
        h = rng.random(len(v)) < 0.5
        na, nb = np.bincount(ri, h, len(ids)), np.bincount(ri, ~h, len(ids))
        use = (na > 0) & (nb > 0)
        A, B = np.bincount(ri, v * h, len(ids))[use] / na[use], np.bincount(ri, v * ~h, len(ids))[use] / nb[use]
        if pick == "boot":
            A, B = np.repeat(A, wt[use]), np.repeat(B, wt[use])
        rs_.append(np.corrcoef(A, B)[0, 1])
    r = np.mean(rs_)
    return r, 2 * r / (1 + r), len(ids)

rows = []
for f, frame, mn, eligible in [(b, H, 2, True) for b in BREAK] + [("route_peak_speed", Zr, 4, True)] + [(b, Zr, 4, False) for b in BREAK]:
    r, sb, n_ = spearman_brown(frame, f, mn, RNG)
    boots = [spearman_brown(frame, f, mn, RNG, "boot", 20)[1] for _ in range(300)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    rows.append({"feature": f, "routes": "hard 3" if frame is H else "all 10", "players": n_, "split_half_r": r, "spearman_brown": sb, "ci_lo": lo, "ci_hi": hi,
                 "eligible": eligible, "passes_0.70": eligible and sb >= 0.70})
rel = pd.DataFrame(rows).round(3)
rel.to_csv(OUT_DIR / "route_reliability_table.csv", index=False)
rel"""))

cells.append(md("""## R1e. Same route, run twice
A few receivers repeated a route. This is the closest thing to Step 1's rep-to-rep check, but on single routes, so expect it to be lower than the averaged score above. It is reported, not used as the gate."""))

cells.append(code("""def rep_pairs(frame):
    o = frame.sort_values(["nfl_id", "drill_name", "event_id"]).copy()
    o["rep"] = o.groupby(["nfl_id", "drill_name"]).cumcount()
    return o[o.rep == 0].merge(o[o.rep == 1], on=["nfl_id", "drill_name"], suffixes=("_1", "_2"))
ph, pa = rep_pairs(H), rep_pairs(Zr)
print("repeat pairs, hard-cut routes:", len(ph), "| all routes:", len(pa))
pd.DataFrame({"hard 3": {f: ph[f + "_1"].corr(ph[f + "_2"]) for f in BREAK}, "all 10": {f: pa[f + "_1"].corr(pa[f + "_2"]) for f in FEATS}}).round(3)"""))

cells.append(md("""## R1f. Is this new information, or the 40 again?
Correlation with Combine numbers already in the models. A feature that nearly copies the 40 cannot add much, however reliable it is."""))

cells.append(code("""feat40 = pd.read_csv(OUT_DIR / "forty_attempt_features.csv")
trk = feat40[feat40.qc_ok].groupby("nfl_id")[["peak_speed", "t10to30"]].mean()
J = per[FEATS].join(wr[["forty", "combine_height", "combine_weight"]]).join(trk)
print("WRs with an official forty:", int(J.forty.notna().sum()))
ov = J.corr().loc[FEATS, ["forty", "peak_speed", "t10to30", "combine_height", "combine_weight"]].round(3)
print(ov.to_string()); print("\\ncorrelations among route features:"); print(J[FEATS].corr().round(2).to_string())
passed = rel[rel["passes_0.70"]].feature.tolist()
keep = sorted(passed, key=lambda f: abs(ov.loc[f, "forty"]))[:2]
print("\\npassed gate:", passed, "| go forward (at most 2, least like the 40):", keep)"""))

cells.append(md("""## What this step decided
- **No feature passed the 0.70 gate, so by the rule fixed in advance the route-drill extension stops here.** Nothing goes to Stage 3.
- **Reliability across routes:** break features on the three hard-cut routes scored -0.04 to 0.28. `route_peak_speed` on all ten routes was the best at 0.50 (95% interval 0.34 to 0.62), still short. Break features on all ten routes (comparison only) were 0.12 to 0.45.
- **What this means:** a receiver's cut on one route says almost nothing about their cut on another, so these numbers are not a stable trait. An unreliable measure cannot predict skill, so testing them would only add noise.
- **Why, as far as we can tell (not proven):** drills depend on where the ball is thrown, each route was run once, there are only three hard cuts per player, and 10 Hz tracking is coarse for a cut lasting a fraction of a second.
- **A clue about effort:** `route_peak_speed` barely relates to the 40 (r = -0.10), though both measure speed. Receivers may not be running route drills at full speed, but this is only a guess.
- **Same-route repeats:** only 20 pairs on hard-cut routes, too few to read. `route_peak_speed` on single repeated routes reached r = 0.55 (81 pairs), the one sign of something stable.
- **Detector:** the first version was wrong, and the plots caught it. Two rule changes (detector, hard-cut routes only) were made before any reliability number existed and are logged in `PLAN.md`.
- **Scope of this null:** it is a failure of these five features on these routes, not proof that route running is unmeasurable. Step 5's result is unchanged.
- Saved: `out/route_drill_features.csv`, `out/route_reliability_table.csv`, `out/route_break_examples.png`."""))

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}})
out_dir = Path(__file__).resolve().parent.parent / "notebooks"
out_dir.mkdir(exist_ok=True)
(out_dir / "stepR1_route_drill_audit.ipynb").write_text(nbf.writes(nb), encoding="utf-8")
print("wrote notebook with", len(cells), "cells")
