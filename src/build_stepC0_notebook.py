"""Builds notebooks/stepC0_break_feasibility.ipynb (run: python src/build_stepC0_notebook.py)."""
import nbformat as nbf
from pathlib import Path

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = []

cells.append(md(r"""# Step C0 - Can we find route breaks in game tracking? (Extension C, Stage 0)
**Project:** NFL Big Data Bowl 2027. Extension C asks whether some receivers corner better than their size, 40 time and entry speed predict ("Cornering Execution Over Expected").
Step 5 and Extension R stand as reported; this is a new study.

**This notebook is feasibility only.** No model is fit, and **no separation or Combine tracking data is opened**. It answers one question: are there enough clean route breaks per receiver to make a reliability test meaningful later?

**Steps**
1. Smooth each receiver's path and get speed, heading and acceleration from it.
2. Find the break (the "apex") of each route.
3. Put every break into one shared frame so they can be compared.
4. Count breaks per receiver, look at them, and propose the angle window and the minimum breaks per player.

## The math
**Smoothing.** A Savitzky-Golay filter fits a small quadratic to each coordinate over a 5-frame window (0.5 s) centred on frame $t$:
$x(t+\tau) \approx c_0 + c_1\tau + c_2\tau^2$. The smoothed position is $c_0$, the velocity is $c_1$ and the acceleration is $2c_2$, all from the same fit.

**Heading.** The data measure angles clockwise from $+y$, so $v_x = s\sin(\text{dir})$, $v_y = s\cos(\text{dir})$ and
$$\text{heading} = \operatorname{atan2}(v_x, v_y).$$
A turn is a wrapped difference, so 359° to 1° is +2°, not -358°:
$$\Delta_{wrap} = ((\Delta + 180) \bmod 360) - 180.$$

**Acceleration along and across the path.** With velocity $\mathbf v$ and acceleration $\mathbf a$:
$$a_{tan} = \frac{\mathbf v\cdot\mathbf a}{|\mathbf v|}, \qquad a_{nrm} = \frac{v_x a_y - v_y a_x}{|\mathbf v|}.$$
$a_{tan}$ is braking or speeding up; $a_{nrm}$ is turning. Curvature $=a_{nrm}/|\mathbf v|^2$ is **not** used to find breaks: it divides by speed again and explodes when a receiver nearly stops.

**Turn at a frame.** With $\mathbf u = \mathbf p(t) - \mathbf p(t-0.3)$ (path just covered) and $\mathbf w = \mathbf p(t+0.3) - \mathbf p(t)$ (path about to be covered):
$$\text{turn}(t) = \operatorname{atan2}(u_x w_y - u_y w_x,\ \mathbf u\cdot\mathbf w).$$
It uses positions only, so it stays stable at low speed. It measures how **sharp** the path is at one instant, not how big the whole cut is: a 90 degree out reads about 20 to 25.

**Total direction change.** The size of the whole cut is the same formula with $\mathbf u = \mathbf p(t_0-0.7) - \mathbf p(t_0-1.0)$ and $\mathbf w = \mathbf p(t_0+1.0) - \mathbf p(t_0+0.7)$: the direction of travel at the start of the window against the direction at its end.

**Canonical frame.** For a break at $t_0$: move $\mathbf p(t_0)$ to $(0,0)$; rotate so the approach $\mathbf p(t_0) - \mathbf p(t_0-0.5)$ points along $+y$; mirror left turns so every break turns toward $+x$.
With unit approach vector $\hat{\mathbf u}$ and $\mathbf d = \mathbf p - \mathbf p(t_0)$: $Y = \mathbf d\cdot\hat{\mathbf u}$, $X = d_x\hat u_y - d_y\hat u_x$, and $X \to -X$ for a left turn."""))

cells.append(code("""import sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
import stepC_kinematics as K
OUT_DIR = ROOT / "out"
RNG = np.random.default_rng(362)
print("detector settings:", K.SETTINGS)"""))

cells.append(md("""## C0a. Sample and detection
The sample follows Step 0: regular season, lined up at WR or SLOT_WR, Combine WR cohort, a route recorded. `src/stepC0_cache_tracking.py` cached the matching tracking rows (kept local, never committed).

**Break rule.** The apex is the frame with the largest turn among frames that
- have smoothed speed of at least 1.5 yd/s,
- lie between `ball_snap` and `pass_forward`,
- have their full window, 1.0 s before to 1.0 s after, starting at or after the snap and ending before the ball arrives (first of `pass_arrived`, any `pass_outcome_*`, `dropped_pass`, `pass_tipped`, `autoevent_passinterrupted`).

Routes with no forward pass (sacks, scrambles) have no window and drop out."""))

cells.append(code("""if not (OUT_DIR / "stepC_breaks.csv").exists():      # resumable: detection runs once (about 2 minutes)
    B, can, raw, drops = K.detect_all()
    B.to_csv(OUT_DIR / "stepC_breaks.csv", index=False)
    np.savez_compressed(OUT_DIR / "stepC_windows.npz", canonical=can, raw=raw)
    pd.Series(drops, name="routes").rename_axis("reason").to_csv(OUT_DIR / "stepC0_drop_reasons.csv")
B = pd.read_csv(OUT_DIR / "stepC_breaks.csv")
W = np.load(OUT_DIR / "stepC_windows.npz")
keys = pd.read_csv(K.CACHE / "route_keys.csv")
drops = pd.read_csv(OUT_DIR / "stepC0_drop_reasons.csv")
print("sample routes:", len(keys), "| receivers:", keys.nfl_id.nunique())
print("routes with a usable apex:", len(B), "| receivers:", B.nfl_id.nunique())
print(drops.to_string(index=False))"""))

cells.append(md("""## C0b. Is the smoothing sensible?
One route, raw against smoothed. The speed and heading we compute from positions should agree with the sensor's own `s` and `dir` columns when the receiver is moving. `dir` is only a cross-check here; it is noisy below 0.5 yd/s."""))

cells.append(code("""t = K.load_tracking(2024)
r = B[(B.season == 2024) & B.in_window].sample(1, random_state=362).iloc[0]
g = t[(t.game_id == r.game_id) & (t.play_id == r.play_id) & (t.nfl_id == r.nfl_id)]
k = K.smooth_kinematics(g.x.to_numpy(float), g.y.to_numpy(float), 0.1)
sec = (np.arange(len(g)) - r.snap_i) * 0.1
fig, ax = plt.subplots(1, 3, figsize=(13, 3.6), facecolor="#fcfcfb")
ax[0].plot(g.x, g.y, ".", color="#9a9995", ms=4, label="raw"); ax[0].plot(k["xs"], k["ys"], color="#2a78d6", lw=1.5, label="smoothed")
ax[0].plot(k["xs"][r.t0], k["ys"][r.t0], "o", color="#eb6834", ms=8, label="apex"); ax[0].set_aspect("equal", "datalim"); ax[0].legend(fontsize=8); ax[0].set_title("path (yards)", loc="left", fontsize=10)
ax[1].plot(sec, g.s, color="#9a9995", label="sensor s"); ax[1].plot(sec, k["speed"], color="#2a78d6", label="from smoothed x, y"); ax[1].axvline(r.t0_after_snap, color="#eb6834", lw=1)
ax[1].set_title("speed (yd/s) vs seconds after snap", loc="left", fontsize=10); ax[1].legend(fontsize=8)
ax[2].plot(sec, g["dir"], color="#9a9995", label="sensor dir"); ax[2].plot(sec, k["heading"], color="#2a78d6", label="from smoothed x, y"); ax[2].axvline(r.t0_after_snap, color="#eb6834", lw=1)
ax[2].set_title("heading (degrees clockwise from +y)", loc="left", fontsize=10); ax[2].legend(fontsize=8)
plt.tight_layout(); plt.savefig(OUT_DIR / "stepC0_smoothing_check.png", dpi=120); plt.show()

moving = B.speed_t0 > 2
print("turn across the apex, our heading vs sensor dir (apex speed > 2 yd/s): median absolute gap",
      round((B.heading_change - B.dir_change).abs()[moving].median(), 2), "degrees")"""))

cells.append(md("""## C0c. What the plots changed
The first run used the rule exactly as first written and picked 29,426 apexes. Pages of those apexes on raw paths showed two failures:
1. **Release, not break.** About a quarter of windows started before the snap: the "break" was the receiver's first step off the line, and the entry state 1.0 s earlier was a set stance.
2. **Edge of the allowed frames.** In about a third of routes the hardest turn came after the throw or less than 1.0 s before the ball arrived. The detector then stopped at the last allowed frame, on the way into a cut it could not see whole.

Two settings were fixed from those plots, **before any model, reliability or outcome number existed**, and are logged in `PLAN.md`:
- the window must start at or after the snap (`entry_after_snap`);
- the apex must be a local peak of the turn, not the edge of the allowed frames (`require_local_max`); otherwise the route is dropped.

The smoothing window stayed at 5 frames. **Cost:** hitches and curls are mostly thrown before or at the break, so many of their breaks cannot be used."""))

cells.append(md("""## C0d. Breaks by route and turn angle
Rows are the route the receiver was charted as running. Columns are the turn at the apex (degrees between the 0.3 s before and the 0.3 s after)."""))

cells.append(code("""bins = [0, 5, 10, 15, 20, 25, 30, 45, 60, 90, 180]
tab = pd.crosstab(B.route_ran, pd.cut(B.turn_deg, bins), margins=True)
tab.to_csv(OUT_DIR / "stepC0_counts_route_turn.csv")
print("TURN AT THE APEX (sharpness)"); print(tab.to_string())
tab2 = pd.crosstab(B.route_ran, pd.cut(B.total_deg, [0, 15, 30, 45, 65, 90, 135, 180]), margins=True)
tab2.to_csv(OUT_DIR / "stepC0_counts_route_total.csv")
print(); print("TOTAL DIRECTION CHANGE over the 2 s window (size)"); print(tab2.to_string())
print(); print("median total change for each band of turn:")
print(B.groupby(pd.cut(B.turn_deg, [0, 5, 10, 15, 20, 25, 30, 45, 90]), observed=True).total_deg.median().round(0).to_string())
sharp, size = B.turn_deg.between(*K.SETTINGS["turn_window"]), B.total_deg.between(*K.SETTINGS["total_window"])
print(); print("sharp and right size (kept):", int((sharp & size).sum()), "| sharp but total change outside 45-135:", int((sharp & ~size).sum()),
      "| right size but turn under 15 (gradual bend):", int((~sharp & size).sum()))"""))

cells.append(md("""Routes that are supposed to break (IN, OUT, SLANT) pile up at a turn of 15 to 30 degrees, which is a total direction change of roughly 65 to 90. Routes that are not (GO, POST, CROSS, CORNER) pile up under 15: there the "apex" is just the bendiest point of a curve.

**Angle window: a break must pass two tests.**
1. **Sharp:** turn at the apex of 15 to 90 degrees. The lower bound sits where IN and OUT counts jump (232 and 264 in 10-15, then 601 and 604 in 15-20) and GO counts fall away.
2. **Right size:** total direction change of 45 to 135 degrees. Added after review of the first proposal (sharpness only): of its 5,747 breaks, 354 were sharp wiggles that returned to the original line (the false positives a low threshold invites) and 182 were reversals of more than 135 degrees. The total-change test alone is too loose the other way: it would admit about 2,300 gradual bends with no real apex to anchor the frame on.

Both tests were set from these counts and the plots, before any model existed. The pages below show detected apexes on raw paths, picked at random from inside and outside the window."""))

cells.append(code("""def apex_page(sel, title, fname, seed=362, n=40):
    pick = sel.sample(min(n, len(sel)), random_state=seed)
    tr = {s: K.load_tracking(s).set_index(K.KEY).sort_index() for s in sorted(pick.season.unique())}
    fig, axes = plt.subplots(5, 8, figsize=(18, 11.5), facecolor="#fcfcfb")
    for ax, (_, r) in zip(axes.flat, pick.iterrows()):
        g = tr[r.season].loc[(r.game_id, r.play_id, r.nfl_id)]
        x, y = g.x.to_numpy(), g.y.to_numpy()
        ax.plot(x, y, color="#c9c8c4", lw=1)
        ax.plot(x[r.snap_i:r.pf_i + 1], y[r.snap_i:r.pf_i + 1], color="#2a78d6", lw=1.4)
        ax.plot(x[r.t0 - 10:r.t0 + 11], y[r.t0 - 10:r.t0 + 11], color="#1f1f1d", lw=2.6, alpha=0.65)
        ax.plot(x[r.snap_i], y[r.snap_i], "o", color="#52514e", ms=4); ax.plot(x[r.pf_i], y[r.pf_i], "s", color="#2e8b57", ms=4)
        ax.plot(x[r.t0], y[r.t0], "o", color="#eb6834", ms=7)
        ax.set_title(f"{r.route_ran.lower()}  turn {r.turn_deg:.0f}  total {r.total_deg:.0f}  {r.t0_after_snap:.1f} s", fontsize=7, loc="left")
        ax.set_aspect("equal", "datalim"); ax.set_xticks([]); ax.set_yticks([])
    for ax in axes.flat[len(pick):]: ax.axis("off")
    fig.suptitle(title, x=0.01, ha="left", fontsize=10)
    plt.tight_layout(); plt.savefig(OUT_DIR / fname, dpi=110); plt.show()

legend = "grey dot = snap, green square = throw, blue = snap to throw, dark = 2 s window, orange = apex"
apex_page(B[B.in_window], "Random apexes inside the window (turn 15-90, total change 45-135): " + legend, "stepC0_apex_examples.png")
apex_page(B[~B.in_window], "Random apexes OUTSIDE the window: " + legend, "stepC0_apex_rejected.png")"""))

cells.append(md("""## C0e. The canonical frame
Every break in the window, moved so the apex is at (0, 0), the approach runs up the page and the turn goes right. This is the picture Stage 1's "ghost" model has to describe: where the receiver is 0.5 s and 1.0 s after the apex."""))

cells.append(code("""Bw = B[B.in_window]; C = W["canonical"][Bw.index.to_numpy()]
routes = ["IN", "OUT", "SLANT", "HITCH", "CROSS", "GO", "POST", "CORNER"]
fig, axes = plt.subplots(2, 4, figsize=(13, 6.6), facecolor="#fcfcfb", sharex=True, sharey=True)
for ax, rt in zip(axes.flat, routes):
    idx = np.flatnonzero((Bw.route_ran == rt).to_numpy())
    for j in RNG.choice(idx, min(150, len(idx)), replace=False): ax.plot(C[j, :, 0], C[j, :, 1], color="#2a78d6", lw=0.5, alpha=0.25)
    ax.plot(C[idx, 15, 0], C[idx, 15, 1], ".", color="#eb6834", ms=2, alpha=0.4); ax.plot(C[idx, 20, 0], C[idx, 20, 1], ".", color="#1f1f1d", ms=2, alpha=0.4)
    ax.set_title(f"{rt.lower()}  (n = {len(idx)})", fontsize=9, loc="left"); ax.set_aspect("equal"); ax.axhline(0, color="#c9c8c4", lw=0.5); ax.axvline(0, color="#c9c8c4", lw=0.5)
fig.suptitle("Canonical frame, yards. Orange = position 0.5 s after the apex, black = 1.0 s after", x=0.01, ha="left", fontsize=10)
plt.tight_layout(); plt.savefig(OUT_DIR / "stepC0_canonical_paths.png", dpi=120); plt.show()
Bw = Bw.assign(exit_deg=np.degrees(np.arctan2(Bw.x10, Bw.y10)))
print("exit direction 1.0 s after the apex (degrees right of the approach), percent of each route's breaks:")
print((pd.crosstab(Bw.route_ran, pd.cut(Bw.exit_deg, [-30, 15, 30, 45, 60, 75, 90, 180]), normalize="index") * 100).round(0).to_string())
print(Bw[["t0_after_snap", "turn_deg", "total_deg", "entry_speed", "entry_heading", "x05", "y05", "x10", "y10"]].describe().round(2).to_string())"""))

cells.append(md("""## C0f. Breaks per receiver
Stage 2 will split each receiver's **games** in half and ask whether the two halves agree. That needs enough breaks in each half, and enough receivers for the correlation to mean something."""))

cells.append(code("""per = Bw.groupby("nfl_id").agg(breaks=("turn_deg", "size"), games=("game_id", "nunique"), seasons=("season", "nunique"),
                               median_turn=("turn_deg", "median")).sort_values("breaks", ascending=False)
per.round(1).to_csv(OUT_DIR / "stepC0_breaks_per_player.csv")
print("breaks in window:", len(Bw), "| receivers with at least one:", len(per))
print("breaks per receiver:", per.breaks.describe().round(1).to_dict())
thr = pd.DataFrame({"min_breaks": [10, 15, 20, 30, 40, 50]})
thr["receivers"] = [int((per.breaks >= m).sum()) for m in thr.min_breaks]
thr["breaks_kept"] = [int(per.breaks[per.breaks >= m].sum()) for m in thr.min_breaks]
thr["fewest_games"] = [int(per.games[per.breaks >= m].min()) for m in thr.min_breaks]
print(thr.to_string(index=False))
MIN = K.SETTINGS["min_breaks"]; elig = per[per.breaks >= MIN]
print(f"\\nat >= {MIN} breaks:", len(elig), "receivers,", int(elig.breaks.sum()), "breaks | games per receiver:", elig.games.describe().round(1).to_dict())
print("by route:", Bw[Bw.nfl_id.isin(elig.index)].route_ran.value_counts().to_dict())
print("turn side before mirroring:", Bw[Bw.nfl_id.isin(elig.index)].turn_side.value_counts().to_dict())

fig, ax = plt.subplots(figsize=(7, 3.4), facecolor="#fcfcfb")
ax.hist(per.breaks, bins=np.arange(0, per.breaks.max() + 10, 10), color="#2a78d6"); ax.axvline(MIN, color="#eb6834", lw=1.5)
ax.set_xlabel("breaks in the angle window"); ax.set_ylabel("receivers"); ax.set_title(f"Breaks per receiver (orange line = proposed minimum, {MIN})", loc="left", fontsize=10)
plt.tight_layout(); plt.savefig(OUT_DIR / "stepC0_breaks_per_player.png", dpi=120); plt.show()"""))

cells.append(md(r"""## C0g. Proposals and gate
**Minimum breaks per player: 20.** Each half then holds about 10 breaks or more, and it matches the 20-route minimum used in Step 5. It is set from the counts above only.

**Gate, stated before Stage 1: at least 40 receivers with at least 20 breaks.** Why 40: Stage 2 passes a metric at Spearman-Brown 0.70, which is a split-half correlation of $r = 0.54$.
The standard error of a correlation is about $(1-r^2)/\sqrt{n-1}$, and Spearman-Brown $=2r/(1+r)$ stretches it by $2/(1+r)^2$.
At $n = 40$ the 95% interval on a true 0.70 is roughly 0.51 to 0.89: still able to tell "about 0.7" from "about 0.3". Much below 40 it could not."""))

cells.append(code("""def sb_interval(n, sb=0.70):
    r = sb / (2 - sb); se = (1 - r**2) / np.sqrt(n - 1) * 2 / (1 + r)**2
    return round(float(sb - 1.96 * se), 2), round(float(sb + 1.96 * se), 2)

n_elig = len(elig)
print("rough 95% interval on a true Spearman-Brown of 0.70: n = 40 ->", sb_interval(40), "| n =", n_elig, "->", sb_interval(n_elig))
print(f"GATE (>= 40 receivers with >= {MIN} breaks): {n_elig} receivers ->", "PASS" if n_elig >= 40 else "FAIL")"""))

cells.append(md("""**Limits to carry forward**
- The breaks measured are the ones a quarterback waited for. Throws released before or at the break (most hitches and curls) cannot be used, so this is not a random sample of a receiver's cuts.
- The turn is charted by our detector, not by the league. GO, POST, CROSS and CORNER routes make up about a quarter of kept breaks.
- The angle window is itself measured from the path, including the second after the apex. A receiver whose cut comes out under 45 degrees drops out of the sample instead of scoring badly. Any angle window has this cost.
- Within each route the exit direction has one peak with a tail toward sharper exits, not two separate clusters (table in C0e).
- Entry speed 1.0 s before the apex has a median near 4.5 yd/s and a maximum near 9.2. The Stage 1 diagnostic sweep was written as 6.5 to 9.5 yd/s, which sits in the top quarter of the data and beyond it.
- Nothing here used separation, Combine tracking, or any reliability result."""))

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}})
out = Path(__file__).resolve().parent.parent / "notebooks" / "stepC0_break_feasibility.ipynb"
nbf.write(nb, out)
print("wrote", out)
