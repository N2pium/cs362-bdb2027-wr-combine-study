"""Builds notebooks/step0_data_audit.ipynb (run: python src/build_step0_notebook.py)."""
import nbformat as nbf
from pathlib import Path

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = []

cells.append(md("""# Step 0 - Data audit
**Project:** NFL Big Data Bowl 2027 - Does Combine tracking predict WR performance beyond the 40?

Before modelling anything we check three things, because mistakes here silently ruin everything later:
1. **Do the tables join cleanly?** (no duplicate keys, no orphan ids)
2. **Why is the outcome missing sometimes?** Missing data that is *not random* biases the answer.
3. **What exactly is our analysis sample, and is it big enough?** We fix the rules now, before seeing any model results.

Run top to bottom. Data is not included (competition rules): set `DATA_DIR` in the first cell."""))

cells.append(code("""from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
DATA_DIR = ROOT / "raw_data" / "nfl-big-data-bowl-2027"
OUT_DIR = ROOT / "out"; OUT_DIR.mkdir(exist_ok=True)
assert (DATA_DIR / "player_play.csv").exists(), f"put the Kaggle CSVs in {DATA_DIR}"
pl = pd.read_csv(DATA_DIR / "players.csv")
cr = pd.read_csv(DATA_DIR / "combine_results.csv")
games = pd.read_csv(DATA_DIR / "games.csv")
pp = pd.read_csv(DATA_DIR / "player_play.csv")
print("player_play:", pp.shape)"""))

cells.append(md("""## 0a. Do the joins work?
A **primary key** must be unique: if `(game_id, play_id, nfl_id)` appeared twice, joining would double-count rows.
An **orphan** is a key with no match in the other table; orphans silently disappear in inner joins."""))

cells.append(code("""checks = {
    "duplicate (game, play, player) rows in player_play": int(pp.duplicated(["game_id", "play_id", "nfl_id"]).sum()),
    "combine ids missing from players.csv": int((~cr.nfl_id.isin(pl.nfl_id)).sum()),
    "duplicate ids in combine_results": int(cr.nfl_id.duplicated().sum()),
    "player_play games missing from games.csv": int((~pp.game_id.isin(games.game_id)).sum()),
    "draft_year disagrees (combine vs players)": int((cr.merge(pl[['nfl_id','draft_year']], on='nfl_id', suffixes=('', '_p')).eval('draft_year != draft_year_p')).sum()),
}
pd.Series(checks, name="count (0 = good)")"""))

cells.append(md("""## 0b. Who is a "WR" and what rows do we have?
We define the cohort by **`combine_position == 'WR'`** because the Combine drills a player did depend on the group he was tested with.
Check this against the NFL roster position and the position he lined up at on each snap."""))

cells.append(code("""wr_ids = set(cr[cr.combine_position == "WR"].nfl_id)
print("Combine WRs:", len(wr_ids))
print("their NFL roster positions:", pl[pl.nfl_id.isin(wr_ids)].nfl_position.value_counts().to_dict())
w = pp[pp.nfl_id.isin(wr_ids)].merge(games[["game_id", "season", "season_type", "week", "home_team_abbr", "visitor_team_abbr"]], on="game_id")
w = w.merge(pl[["nfl_id", "draft_year"]], on="nfl_id")
print("rows:", len(w), "| players with rows:", w.nfl_id.nunique())
print(pd.crosstab(w.season, w.season_type, margins=True))
print("lined_up_position:", w.lined_up_position.value_counts().to_dict())
print("every WR row is a pass play? pass_result missing:", int(w.pass_result.isna().sum()))"""))

cells.append(md("""## 0c. Why is the outcome missing?
Our outcome is **`separation_at_pass_forward`**: distance (yards) to the nearest defender at the instant the QB throws.
If no pass is thrown there is no such instant. Check exactly which rows are missing.

**Why this matters:** if missing rows were random, dropping them would be harmless. If missingness depends on how the receiver played, dropping them biases the sample."""))

cells.append(code("""w["sep_null"] = w.separation_at_pass_forward.isna()
print("overall missing share:", w.sep_null.mean().round(3))
print("\\npass_result codes: C=complete I=incomplete IN=interception S=sack R=scramble")
print(w.groupby("pass_result").sep_null.agg(missing_share="mean", rows="size").round(3))
print("\\nmissing among targeted rows:", w[w.target.astype(bool)].sep_null.mean())"""))

cells.append(md("""**Reading 0c:** separation is missing on **exactly** the sacks and scrambles (no forward pass), and never otherwise. So the missingness has a known mechanical cause.

**But it is not random.** A "coverage sack" happens when nobody gets open. So the plays where receivers did worst are more likely to be dropped.
Our outcome is therefore *separation on routes where the QB threw the ball*, and the writeup must say that. We cannot recover separation on plays that had no throw."""))

cells.append(code("""# How big is the issue, by route? (sack/scramble share differs a little by route)
(w.groupby("route_ran").sep_null.agg(missing_share="mean", rows="size").sort_values("rows", ascending=False).head(10).round(3))"""))

cells.append(md("""## 0d. Are the context columns complete?
Stage 1 will predict separation from pre-snap context. We use only things known **before the snap** (never `target`, yards or EPA, which are results).
Check how much each context column is missing among rows where the outcome exists."""))

cells.append(code("""ctx = ["route_ran", "cushion", "lined_up_position", "team_coverage_man_zone", "team_coverage_type", "down", "yards_to_go",
       "receiver_alignment", "offense_formation", "in_motion_at_ball_snap", "play_direction", "yardline_number",
       "pre_snap_home_score", "pre_snap_visitor_score", "pre_snap_home_team_win_probability"]
have = w[~w.sep_null]
have[ctx].isna().mean().round(3).sort_values(ascending=False).to_frame("missing share")"""))

cells.append(md("""## 0e. Analysis sample - rules fixed now
Decisions made from this audit (none use model results):
1. **Regular season only** (`season_type == 'REG'`). Preseason lineups are not comparable (many backups, different game plans).
   Playoffs are few. Preseason/playoffs become a sensitivity check.
2. **Aligned as a receiver** (`lined_up_position` in `WR`, `SLOT_WR`). Drops TE/RB/FB alignments (different routes and roles).
3. **A pass was thrown** (`separation_at_pass_forward` present).
4. **Missing context columns are kept** and filled with a "missing" category or the median plus a missing flag in Stage 2 (dropping them would shed ~10% of rows).
5. **Team-relative game state:** convert home/visitor score and win probability to the player's own team's perspective.
6. **Field position as yards to the end zone.** `yardline_number` alone cannot tell a team's own 45 from the opponent's 45, so we use `yardline_side` and `possession_team`
   to get `yards_to_end_zone` (1 to 99). `yardline_side` is blank only at the 50, where both sides give the same answer."""))

cells.append(code("""s = w[(w.season_type == "REG") & w.lined_up_position.isin(["WR", "SLOT_WR"]) & ~w.sep_null].copy()
is_home = s.team_abbr == s.home_team_abbr
s["score_diff"] = np.where(is_home, s.pre_snap_home_score - s.pre_snap_visitor_score, s.pre_snap_visitor_score - s.pre_snap_home_score)
s["team_win_prob"] = np.where(is_home, s.pre_snap_home_team_win_probability, s.pre_snap_visitor_team_win_probability)
s["yards_to_end_zone"] = np.where(s.yardline_side == s.possession_team, 100 - s.yardline_number, s.yardline_number)   # side is blank only at the 50
keep = ["game_id", "play_id", "nfl_id", "draft_year", "season", "week", "team_abbr", "lined_up_position", "route_ran", "cushion",
        "team_coverage_man_zone", "team_coverage_type", "down", "yards_to_go", "receiver_alignment", "offense_formation",
        "in_motion_at_ball_snap", "play_direction", "yards_to_end_zone", "quarter", "score_diff", "team_win_prob",
        "separation_at_pass_forward"]
s[keep].to_csv(OUT_DIR / "wr_routes.csv", index=False)
print("analysis rows:", len(s), "| players:", s.nfl_id.nunique(), "| removed from", len(w), "WR rows")
print("rows by season:", s.season.value_counts().sort_index().to_dict(), "| weeks seen:", s.week.min(), "-", s.week.max())
s.separation_at_pass_forward.describe().round(2)"""))

cells.append(md("""## 0f. Is there enough data per player and per class?
A player with 10 routes has a very noisy average; Stage 2 will shrink him toward the mean, but a tiny sample still carries little information.
Also check the **held-out 2025 class** is big enough to test on. (The 2025 class has only one season of play, so its scores are noisier.)"""))

cells.append(code("""feat = pd.read_csv(OUT_DIR / "forty_attempt_features.csv")
f = feat[feat.qc_ok].groupby("nfl_id")[["peak_speed", "t10to30"]].mean()
n_routes = s.groupby("nfl_id").size().rename("n_routes")
P = (n_routes.to_frame().join(cr.set_index("nfl_id")[["draft_year", "forty", "combine_height", "combine_weight"]])
              .join(f))
P["has_baseline"] = P[["forty", "combine_height", "combine_weight"]].notna().all(axis=1)
P["has_tracking"] = P[["peak_speed", "t10to30"]].notna().all(axis=1)
P["complete"] = P.has_baseline & P.has_tracking
rows = []
for k in (1, 20, 50, 100):
    q = P[P.n_routes >= k]
    rows.append({"min routes": k, "players": len(q), "with forty+size": int(q.has_baseline.sum()),
                 "with tracking too": int(q.complete.sum()),
                 **{f"complete {y}": int(q[q.draft_year == y].complete.sum()) for y in (2023, 2024, 2025)}})
pd.DataFrame(rows)"""))

cells.append(code("""P.n_routes.describe(percentiles=[.1, .25, .5, .75, .9]).round(0).to_frame("routes per player")"""))

cells.append(md("""## 0g. Reporting the drop rate (our chosen way to handle the missing outcome)
We do not try to repair the missing routes. We **measure** how many each receiver loses and check whether that tracks his Combine numbers.
A receiver's **drop rate** = (sacks + scrambles) / (pass plays he ran a route on). It mixes the receiver, the QB and the offensive line, so it is descriptive only."""))

cells.append(code("""from scipy import stats
elig = w[(w.season_type == "REG") & w.lined_up_position.isin(["WR", "SLOT_WR"])]
d = elig.groupby("nfl_id").agg(pass_plays=("sep_null", "size"), dropped=("sep_null", "sum"),
                               sacks=("pass_result", lambda x: (x == "S").sum()), scrambles=("pass_result", lambda x: (x == "R").sum()))
d["drop_rate"] = d.dropped / d.pass_plays
d.to_csv(OUT_DIR / "wr_drop_rate.csv")
print("overall drop rate:", round(elig.sep_null.mean(), 3), "| sacks:", int(d.sacks.sum()), "scrambles:", int(d.scrambles.sum()))
big = d[d.pass_plays >= 100]
print("players with >=100 pass plays:", len(big), "| drop rate min/median/max:", big.drop_rate.min().round(3), big.drop_rate.median().round(3), big.drop_rate.max().round(3))
# heterogeneity vs a single common rate (chi-square). A big value means rates differ across players, but teammates share a QB/line, so this is NOT a receiver effect by itself.
pbar = elig.sep_null.mean()
chi2 = (((big.dropped - big.pass_plays * pbar) ** 2) / (big.pass_plays * pbar * (1 - pbar))).sum()
print(f"heterogeneity chi2 = {chi2:.0f} on {len(big)-1} df")
f2 = feat[feat.qc_ok].groupby("nfl_id")[["peak_speed", "t10to30"]].mean()
q = big.join(cr.set_index("nfl_id")[["forty", "combine_weight"]]).join(f2).dropna()
print(f"\\nSpearman correlation of drop rate with Combine measures (n={len(q)}):")
pd.DataFrame({c: dict(zip(["rho", "p"], stats.spearmanr(q.drop_rate, q[c]))) for c in ["forty", "peak_speed", "t10to30", "combine_weight"]}).T.round(3)"""))

cells.append(md("""**Reading 0g:** drop rates range widely across receivers, more than chance alone gives, but that mixes in QB and offensive-line effects we cannot separate.
None of the Combine measures is significantly related to the drop rate (n is small, so a modest link could be missed). So the missing outcome does not obviously
line up with the thing we are testing. The limitation stays in the writeup either way."""))

cells.append(md("""## What this step decided
- **Joins are clean** (see 0a), so no row duplication or orphan problems.
- **Analysis sample:** regular-season routes by Combine WRs aligned as WR/SLOT_WR with a thrown pass, saved to `out/wr_routes.csv`.
- **The outcome is "separation when the QB threw the ball"**; sacks and scrambles (no forward pass) cannot be scored and are not random. State this in the writeup.
- **Sample size is the binding constraint.** 83 players have regular-season routes; 73 have a complete Combine record (forty, size, both tracking features);
  69 of those have at least 20 routes (2023: 26, 2024: 24, 2025: 19). A single held-out 2025 class of ~19 players is too small to judge a model,
  so the plan changes to **leave-one-draft-class-out** (train on two classes, test on the third, rotate), with every class reported separately.
  Step 4 (simulation) will quantify what effect size n ~ 70 can detect.
- **Survivorship:** 24 of the 107 Combine WRs (14 of them from 2025) have no regular-season routes in the data, so the study only covers receivers who got on the field.
- Open: how to set the minimum-routes rule. Decide from the shrinkage reliability in Step 3, **not** from model results."""))

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}})
out_dir = Path(__file__).resolve().parent.parent / "notebooks"
out_dir.mkdir(exist_ok=True)
(out_dir / "step0_data_audit.ipynb").write_text(nbf.writes(nb), encoding="utf-8")
print("wrote notebook with", len(cells), "cells")
