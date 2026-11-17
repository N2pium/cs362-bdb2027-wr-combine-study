"""Extension C, Stage 2: Cornering Execution Over Expected (CEOE) and its split-half reliability.

Uses the tempered K = 3 ghost from Stage 1b. Each break is scored by the fold model that never saw its player;
the stored Cholesky factors are already multiplied by that fold's temperature. Rules are in PLAN.md (Extension C,
Stage 2). Exploratory: the ghost was changed after a failed gate. No separation or Combine tracking data is read.
"""
import numpy as np
import pandas as pd
import stepC1_ghost as G

SEED, MIN_BREAKS, SPLITS, BOOTS, GATE = 362, 20, 500, 2000, 0.70
METRICS = ["drive_05", "drift_05", "drive_10", "drift_10"]


def break_scores(B, r, horizon):
    """Per-break CEOE at one horizon from held-out mixture parameters r (pi, mu, L in yards)."""
    y = B[list(G.HORIZONS[horizon])].to_numpy(float)
    pi, mu, L = r["pi"].astype(float), r["mu"].astype(float), r["L"].astype(float)
    S = L @ np.swapaxes(L, -1, -2)                                             # component covariances (tau already inside L)
    m = (pi[..., None] * mu).sum(1)                                            # mixture mean
    Smix = (pi[..., None, None] * (S + mu[..., :, None] * mu[..., None, :])).sum(1) - m[:, :, None] * m[:, None, :]

    def project(center, cov):
        res = y - center
        u = center / np.linalg.norm(center, axis=1, keepdims=True)             # drive axis: expected exit direction
        n = np.c_[-u[:, 1], u[:, 0]]                                           # drift axis: 90 degrees toward the approach side
        var = lambda a: np.einsum("ni,nij,nj->n", a, cov, a)
        return (res * u).sum(1) / np.sqrt(var(u)), (res * n).sum(1) / np.sqrt(var(n))

    drive, drift = project(m, Smix)
    k = pi.argmax(1); i = np.arange(len(k))
    drive_d, drift_d = project(mu[i, k], S[i, k])                              # sensitivity: dominant component only
    return {f"drive_{horizon}": drive, f"drift_{horizon}": drift, f"drive_{horizon}_dom": drive_d, f"drift_{horizon}_dom": drift_d,
            f"level_{horizon}": r["hdr"].astype(float), f"fold_{horizon}": r["fold"]}


def score_breaks():
    B, res = G.run(verbose=False, temper=True)
    for h in G.HORIZONS:
        r = res[(h, 3)]
        assert np.array_equal(r["fold"], G.player_folds(B.nfl_id.to_numpy(), G.CFG["folds"], G.SEED)), "fold assignment changed"
        assert B.groupby("nfl_id")[[]].size().size == pd.Series(r["fold"]).groupby(B.nfl_id.to_numpy()).nunique().eq(1).sum(), "a player spans folds"
        B = B.assign(**break_scores(B, r, h))
    return B


def half_means(D, col, splits=SPLITS, seed=SEED):
    """Split every player's games into two random halves, `splits` times. Returns two (splits, players) arrays of half means."""
    g = D.groupby(["nfl_id", "game_id"])[col].agg(["sum", "size"]).reset_index()
    pid, players = pd.factorize(g.nfl_id)
    n_games = np.bincount(pid)
    start = np.r_[0, np.cumsum(n_games)[:-1]][pid]
    rng = np.random.default_rng(seed)
    A, Bm = np.zeros((splits, len(players))), np.zeros((splits, len(players)))
    for s in range(splits):
        key = rng.random(len(g))
        rank = np.empty(len(g), int); order = np.lexsort((key, pid)); rank[order] = np.arange(len(g))
        rank -= start                                                          # rank of each game within its player, random order
        extra = rng.random(len(players)) < 0.5                                 # odd counts: which half gets the extra game
        cut = n_games // 2 + (extra & (n_games % 2 == 1))
        h = rank < cut[pid]
        A[s] = np.bincount(pid, g["sum"] * h, len(players)) / np.bincount(pid, g["size"] * h, len(players))
        Bm[s] = np.bincount(pid, g["sum"] * ~h, len(players)) / np.bincount(pid, g["size"] * ~h, len(players))
    return A, Bm, players


def spearman_brown(A, Bm, idx=None):
    if idx is not None: A, Bm = A[:, idx], Bm[:, idx]
    a, b = A - A.mean(1, keepdims=True), Bm - Bm.mean(1, keepdims=True)
    r = ((a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1))).mean()
    return r, 2 * r / (1 + r)


def reliability(D, col, boots=BOOTS, seed=SEED):
    A, Bm, players = half_means(D, col)
    r, sb = spearman_brown(A, Bm)
    rng = np.random.default_rng(seed)
    bs = np.array([spearman_brown(A, Bm, rng.integers(len(players), size=len(players)))[1] for _ in range(boots)])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {"players": len(players), "split_half_r": r, "spearman_brown": sb, "ci_lo": lo, "ci_hi": hi}, (A[0], Bm[0])


if __name__ == "__main__":
    B = score_breaks()
    n = B.groupby("nfl_id").size(); D = B[B.nfl_id.isin(n[n >= MIN_BREAKS].index)]
    for m in METRICS + [m + "_dom" for m in METRICS]:
        print(m, {k: round(float(v), 3) for k, v in reliability(D, m)[0].items()})
