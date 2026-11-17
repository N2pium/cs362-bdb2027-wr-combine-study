"""Extension C, Stage 0: cache game tracking for the WR route sample (run: python src/stepC0_cache_tracking.py).

Reads one season at a time in chunks, keeps only (game, play, player) keys in the Step 0 sample
(season_type REG, lined_up_position in {WR, SLOT_WR}, Combine WR cohort, route_ran present) and writes
out/cache_stepC/tracking_wr_<season>.parquet. Resumable: a season whose file exists is skipped.

The cache holds raw tracking rows (CC BY-NC), so out/cache_stepC/ is git-ignored and must stay local.
No separation column is read anywhere in this script.
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "raw_data" / "nfl-big-data-bowl-2027"
CACHE = ROOT / "out" / "cache_stepC"
TRACK_COLS = ["game_id", "play_id", "nfl_id", "time", "x", "y", "s", "a", "dis", "o", "dir", "event"]
DTYPES = {"game_id": "int64", "play_id": "int32", "nfl_id": "int32", "x": "float32", "y": "float32", "s": "float32",
          "a": "float32", "dis": "float32", "o": "float32", "dir": "float32", "event": "object", "time": "object"}


def sample_keys():
    """Route-level sample keys with pre-snap labels only (no outcome columns)."""
    pp = pd.read_csv(DATA_DIR / "player_play.csv",
                     usecols=["game_id", "play_id", "nfl_id", "lined_up_position", "route_ran", "play_direction"])
    games = pd.read_csv(DATA_DIR / "games.csv", usecols=["game_id", "season", "season_type", "week"])
    cr = pd.read_csv(DATA_DIR / "combine_results.csv", usecols=["nfl_id", "combine_position"])
    wr_ids = cr.loc[cr.combine_position == "WR", "nfl_id"]
    pp = pp[pp.lined_up_position.isin(["WR", "SLOT_WR"]) & pp.nfl_id.isin(wr_ids) & pp.route_ran.notna()]
    pp = pp.merge(games[games.season_type == "REG"], on="game_id")
    return pp.drop(columns="season_type").reset_index(drop=True)


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    keys = sample_keys()
    keys.to_csv(CACHE / "route_keys.csv", index=False)
    print("sample routes:", len(keys), "| players:", keys.nfl_id.nunique())
    for season in (2023, 2024, 2025):
        dst = CACHE / f"tracking_wr_{season}.parquet"
        if dst.exists():
            print(season, "cached, skipping"); continue
        k = keys.loc[keys.season == season, ["game_id", "play_id", "nfl_id"]].astype({"play_id": "int32", "nfl_id": "int32"})
        parts, seen = [], 0
        for chunk in pd.read_csv(DATA_DIR / f"game_tracking_{season}.csv", usecols=TRACK_COLS, dtype=DTYPES, chunksize=1_000_000):
            seen += len(chunk)
            parts.append(chunk.merge(k, on=["game_id", "play_id", "nfl_id"]))
        out = pd.concat(parts, ignore_index=True)
        tmp = dst.with_suffix(".tmp")
        out.to_parquet(tmp, index=False); tmp.replace(dst)
        print(season, "rows read", seen, "| kept", len(out), "| routes with tracking",
              out.groupby(["game_id", "play_id", "nfl_id"]).ngroups, "of", len(k))


if __name__ == "__main__":
    main()
