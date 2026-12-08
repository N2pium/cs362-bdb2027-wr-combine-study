"""Step 6: external checks (run: python src/step6_external_checks.py). Rules in PLAN.md, Step 6.

Descriptive only. Nothing here can change the Step 5 result.
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "raw_data" / "nfl-big-data-bowl-2027"
OUT_DIR = ROOT / "out"
SEED, BOOT, MIN_ROUTES = 362, 2000, 20


def spearman_ci(a, b):
    """Spearman correlation with a percentile interval from resampling players."""
    d = np.c_[a, b].astype(float)
    r = lambda m: np.corrcoef(pd.DataFrame(m).rank().to_numpy().T)[0, 1]
    rng = np.random.default_rng(SEED)
    boot = [r(d[rng.integers(len(d), size=len(d))]) for _ in range(BOOT)]
    return r(d), *np.percentile(boot, [2.5, 97.5])


def main():
    cr = pd.read_csv(DATA_DIR / "combine_results.csv").set_index("nfl_id")
    feat = pd.read_csv(OUT_DIR / "forty_attempt_features.csv")
    track = feat[feat.qc_ok].groupby("nfl_id")[["peak_speed", "t10to30"]].mean()
    wr = cr[cr.combine_position == "WR"].join(track)
    rows = []

    for col in ["peak_speed", "t10to30", "forty", "combine_height", "combine_weight"]:
        g = wr[["ngs_athleticism_score", col]].dropna()
        r, lo, hi = spearman_ci(g.ngs_athleticism_score, g[col])
        rows.append(("6a NGS athleticism score", col, len(g), r, lo, hi))

    skill = pd.read_csv(OUT_DIR / "wr_skill_scores.csv").set_index("nfl_id")
    routes = pd.read_csv(OUT_DIR / "wr_routes_resid.csv")
    P = routes.groupby("nfl_id").agg(n=("resid", "size"), draft_year=("draft_year", "first"))
    P = P.join(cr[["combine_height", "combine_weight", "forty"]]).join(track).dropna()
    P = P[P.n >= MIN_ROUTES]
    assert len(P) == 69, "Step 5 sample changed"
    skill_col = next(c for c in skill.columns if c in ("skill", "skill_score", "shrunk_skill"))
    careers = pd.read_csv(DATA_DIR / "player_career_successes.csv").set_index("nfl_id")
    P = P.join(skill[skill_col]).join(careers)
    for col in ["career_games_started", "career_offensive_snaps"]:
        g = P[[skill_col, col, "draft_year"]].dropna()
        ranked = g.groupby("draft_year")[[skill_col, col]].rank(pct=True)
        r, lo, hi = spearman_ci(ranked[skill_col], ranked[col])
        rows.append(("6b skill score, within draft class", col, len(g), r, lo, hi))

    out = pd.DataFrame(rows, columns=["check", "compared_with", "players", "spearman", "lo95", "hi95"]).round(3)
    out.to_csv(OUT_DIR / "step6_external_checks.csv", index=False)
    print(out.to_string(index=False))
    print("players with a Pro Bowl ballot flag:", int((P.pro_bowl_original_ballot > 0).sum()), "of", len(P))
    print("players with no career row:", int(P.career_games_started.isna().sum()))


if __name__ == "__main__":
    main()
