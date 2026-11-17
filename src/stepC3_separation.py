"""Extension C, Stage 3: does game CEOE (drive, 0.5 s) predict the separation residual?

Rules: PLAN.md, Extension C, "Stage 3 - AMENDED PROTOCOL". Exploratory.
Order matters: simulate() reads only key columns of out/wr_routes_resid.csv (who ran routes in which game).
real_test() is the only function that reads the residuals themselves.
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "out"
CACHE = OUT_DIR / "cache_stepC"
SEED, MIN_BREAKS = 362, 20
T2, S2 = 0.0124, 4.051                       # Step 3: true-skill variance and per-route noise of the separation residual
R_X_HALF = 0.542                             # Stage 2: split-half correlation of drive at 0.5 s
SPLITS, PERMS = 500, 9999
SIM = {"splits": 60, "perms": 199, "runs_null": 1000, "runs_planted": 400, "rhos": [0.0, 0.25, 0.35, 0.45, 0.6, 0.8, 1.0],
       "fp_limit": 0.064, "lopo_splits": 10}
SIZE = ["combine_height", "combine_weight", "forty"]


def player_games(with_resid, cohort="52"):
    """One row per (player, game): break sums (drive 0.5 s, drive 1.0 s, slot, entry speed), break count, residual sum, routes."""
    b = pd.read_csv(CACHE / "break_ceoe.csv", usecols=["nfl_id", "game_id", "drive_05", "drive_10", "lined_up_position", "entry_speed"] + SIZE)
    b["slot"] = (b.lined_up_position == "SLOT_WR").astype(float)
    nb = b.groupby("nfl_id").size()
    r = pd.read_csv(OUT_DIR / "wr_routes_resid.csv", usecols=["game_id", "nfl_id"] + (["resid"] if with_resid else []))
    if not with_resid: r["resid"] = 0.0
    keep = set(nb[nb >= (MIN_BREAKS if cohort == "52" else 1)].index) & set(r.nfl_id)
    b, r = b[b.nfl_id.isin(keep)], r[r.nfl_id.isin(keep)]
    bg = b.groupby(["nfl_id", "game_id"]).agg(b05=("drive_05", "sum"), b10=("drive_10", "sum"), slot=("slot", "sum"), esp=("entry_speed", "sum"), bn=("drive_05", "size"))
    rg = r.groupby(["nfl_id", "game_id"]).resid.agg(rsum="sum", rn="size")
    pg = bg.join(rg, how="outer").fillna(0.0).reset_index()
    pg["pid"] = pd.factorize(pg.nfl_id, sort=True)[0]
    size = b.groupby("nfl_id")[SIZE].first().sort_index()
    size = ((size - size.mean()) / size.std()).to_numpy()
    info = {"players": len(keep), "player_games": len(pg), "breaks": int(pg.bn.sum()), "routes": int(pg.rn.sum()),
            "median_routes_per_player": float(pg.groupby("pid").rn.sum().median())}
    return pg, size, info


def half_masks(pid, splits, seed):
    """(splits, games) boolean: True = the game is in half A. Each player's games are split evenly at random."""
    P = pid.max() + 1; n_games = np.bincount(pid); start = np.r_[0, np.cumsum(n_games)[:-1]][pid]
    rng = np.random.default_rng(seed); H = np.zeros((splits, len(pid)), bool)
    for s in range(splits):
        key = rng.random(len(pid)); rank = np.empty(len(pid), int)
        rank[np.lexsort((key, pid))] = np.arange(len(pid)); rank -= start
        extra = rng.random(P) < 0.5
        H[s] = rank < (n_games // 2 + (extra & (n_games % 2 == 1)))[pid]
    return H


def half_sums(pid, H, v):
    """Sum of a per-game quantity within each half: (splits, players, 2)."""
    P = pid.max() + 1
    return np.stack([np.stack([np.bincount(pid, v * h, P) for h in (H[s], ~H[s])], -1) for s in range(len(H))])


def variance_parts(X, BN):
    """Like Step 3: persistent variance (covariance of half means) and effective per-break noise (from half differences)."""
    ok = (BN > 0).all(-1)
    a, b = X[..., 0], X[..., 1]
    t2 = np.mean([np.cov(a[s][ok[s]], b[s][ok[s]])[0, 1] for s in range(len(a))])
    with np.errstate(divide="ignore", invalid="ignore"):
        s2 = np.nanmean(np.where(ok, (a - b) ** 2 / (1 / BN[..., 0] + 1 / BN[..., 1]), np.nan))
    return float(t2), float(s2)


def shrink(X, BN, k):
    """Empirical-Bayes shrinkage of a half mean toward 0: n / (n + k). A half with no breaks gets 0."""
    return np.where(BN > 0, np.nan_to_num(X) * BN / (BN + k), 0.0)


class Frame:
    """Everything about the splits that does not depend on the outcome or on which player owns which drive value:
    weights, the M0 design, and the matrices that remove M0 (or only the intercept) from a column."""

    def __init__(self, pg, size, splits, seed):
        self.pid = pid = pg.pid.to_numpy(); self.P = P = pid.max() + 1
        self.H = H = half_masks(pid, splits, seed)
        self.rn = pg.rn.to_numpy()
        self.BN, self.N = half_sums(pid, H, pg.bn.to_numpy()), half_sums(pid, H, self.rn)
        with np.errstate(divide="ignore", invalid="ignore"):
            slot, esp = half_sums(pid, H, pg.slot.to_numpy()) / self.BN, half_sums(pid, H, pg.esp.to_numpy()) / self.BN
        slot, esp = (np.where(self.BN > 0, v, np.nanmean(v)) for v in (slot, esp))
        No = self.N[..., ::-1]                                               # routes in the opposite (target) half
        self.W = np.where(No > 0, 1.0 / (T2 + S2 / np.maximum(No, 1)), 0.0).transpose(0, 2, 1)       # (S, 2, P)
        ones = np.ones_like(slot)
        Z = np.stack([ones] + [np.broadcast_to(size[:, j][None, :, None], ones.shape) for j in range(size.shape[1])] + [slot, esp], -1)
        self.Z = Z.transpose(0, 2, 1, 3)                                     # (S, 2, P, 6): direction j uses predictor half j
        self.M_full, self.M_biv = self._annihilator(self.Z), self._annihilator(self.Z[..., :1])

    def _annihilator(self, Z):
        ZW = Z * self.W[..., None]
        A = np.linalg.inv(np.einsum("sjpa,sjpb->sjab", ZW, Z))
        return (np.eye(self.P) - np.einsum("sjpa,sjab,sjqb->sjpq", Z, A, ZW)).astype(np.float32)

    def halves(self, v):
        return half_sums(self.pid, self.H, v)

    def target(self, rsum):
        """Mean residual in the opposite half, laid out per direction: (S, 2, P)."""
        with np.errstate(divide="ignore", invalid="ignore"): Y = self.halves(rsum) / self.N
        return np.nan_to_num(Y[..., ::-1]).transpose(0, 2, 1)

    def slope(self, M, x, Yo):
        """Coefficient of x after removing the columns behind M, averaged over directions and splits.
        x: (..., S, 2, P). Leading axes are permutations."""
        xt = np.einsum("sjpq,...sjq->...sjp", M, x.astype(np.float32))
        return ((self.W * xt * Yo).sum(-1) / (self.W * xt * xt).sum(-1)).mean((-1, -2))

    def test(self, Xs, Yo, perms, seed, chunk=50):
        """Observed slopes and one-sided permutation p values for M1 (primary) and for the bivariate version."""
        x = Xs.transpose(0, 2, 1)                                            # (S, 2, P)
        obs = {"primary": float(self.slope(self.M_full, x, Yo)), "bivariate": float(self.slope(self.M_biv, x, Yo))}
        rng = np.random.default_rng(seed); null = {"primary": [], "bivariate": []}
        for i in range(0, perms, chunk):
            pm = np.array([rng.permutation(self.P) for _ in range(min(chunk, perms - i))])
            xp = x[:, :, pm].transpose(2, 0, 1, 3)                           # (chunk, S, 2, P)
            null["primary"].append(self.slope(self.M_full, xp, Yo)); null["bivariate"].append(self.slope(self.M_biv, xp, Yo))
        null = {k: np.concatenate(v) for k, v in null.items()}
        p = {k: float((1 + (null[k] >= obs[k]).sum()) / (perms + 1)) for k in obs}
        return obs, p, null

    def lopo(self, Xs, Yo, n_splits=None):
        """Leave-one-player-out: weighted MSE of M0 minus M1, and plug-in Gaussian ELPD of M1 minus M0. Positive = M1 better."""
        S = n_splits or len(self.H); out = []
        Z, W, x, Y = self.Z[:S], self.W[:S], Xs.transpose(0, 2, 1)[:S], Yo[:S]
        for D in (Z, np.concatenate([Z, x[..., None]], -1)):
            DW = D * W[..., None]; A = np.linalg.inv(np.einsum("sjpa,sjpb->sjab", DW, D))
            fit = np.einsum("sjpa,sjab,sjqb,sjq->sjp", D, A, DW, Y)
            lev = np.einsum("sjpa,sjab,sjpb->sjp", D, A, DW)
            e, eloo = Y - fit, (Y - fit) / (1 - lev)
            phi = (W * e * e).sum(-1, keepdims=True) / (self.P - D.shape[-1])
            mse = (W * eloo ** 2).sum(-1) / W.sum(-1)
            elpd = (-0.5 * np.log(2 * np.pi * phi / np.maximum(W, 1e-12)) - 0.5 * W * eloo ** 2 / phi).sum(-1)
            out.append((mse.mean(), elpd.mean()))
        return float(out[0][0] - out[1][0]), float(out[1][1] - out[0][1])

    def cross_r(self, Xs, Yo):
        """Weighted correlation of opposite-half drive with the target-half mean residual, averaged over directions and splits."""
        x = Xs.transpose(0, 2, 1); sw = self.W.sum(-1, keepdims=True)
        xc, yc = x - (self.W * x).sum(-1, keepdims=True) / sw, Yo - (self.W * Yo).sum(-1, keepdims=True) / sw
        return float(((self.W * xc * yc).sum(-1) / np.sqrt((self.W * xc * xc).sum(-1) * (self.W * yc * yc).sum(-1))).mean())

    def y_half_r(self, rsum):
        with np.errstate(divide="ignore", invalid="ignore"): Y = self.halves(rsum) / self.N
        return float(np.mean([np.corrcoef(Y[s, :, 0], Y[s, :, 1])[0, 1] for s in range(len(Y))]))


def drive_parts(pg, fr, col="b05"):
    """Half means of a drive column, its variance parts and the shrinkage constant k (no outcome involved)."""
    with np.errstate(divide="ignore", invalid="ignore"): X = fr.halves(pg[col].to_numpy()) / fr.BN
    t2c, s2c = variance_parts(X, fr.BN)
    return X, t2c, s2c, s2c / t2c


def simulate(verbose=True):
    """False-positive rate and power on fake residuals. Reads no real residual."""
    dst = OUT_DIR / "stepC3_sim_amended.csv"
    pg, size, info = player_games(with_resid=False)
    _, t2c, s2c, k = drive_parts(pg, Frame(pg, size, SPLITS, SEED))            # variance parts from the real 500 splits
    info.update({"drive_t2": t2c, "drive_s2": s2c, "k": k})
    if dst.exists(): return pd.read_csv(dst), info
    fr = Frame(pg, size, SIM["splits"], SEED + 1)
    pid, bn, rn, P = fr.pid, pg.bn.to_numpy(), fr.rn, fr.P
    Xreal = shrink(fr.halves(pg.b05.to_numpy()) / np.maximum(fr.BN, 1), fr.BN, k)
    rng = np.random.default_rng(SEED); rows = []
    worlds = [("real drive values, no effect", None, SIM["runs_null"])] + \
             [(f"simulated drive, rho = {r}", r, SIM["runs_null"] if r == 0 else SIM["runs_planted"]) for r in SIM["rhos"]]
    for name, rho, runs in worlds:
        rec = {m: np.zeros(runs) for m in ("p_primary", "p_bivariate", "b_primary", "b_bivariate", "dmse", "delpd")}
        for i in range(runs):
            if rho is None:
                Xs, theta = Xreal, rng.normal(0, np.sqrt(T2), P)
            else:
                c = rng.normal(0, np.sqrt(t2c), P)
                bsum = np.where(bn > 0, rng.normal(bn * c[pid], np.sqrt(s2c * np.maximum(bn, 1e-12))), 0.0)
                Xs = shrink(fr.halves(bsum) / np.maximum(fr.BN, 1), fr.BN, k)
                theta = np.sqrt(T2) * (rho * c / np.sqrt(t2c) + np.sqrt(1 - rho ** 2) * rng.normal(0, 1, P))
            rsum = np.where(rn > 0, rng.normal(rn * theta[pid], np.sqrt(S2 * np.maximum(rn, 1e-12))), 0.0)
            Yo = fr.target(rsum)
            obs, p, _ = fr.test(Xs, Yo, SIM["perms"], int(rng.integers(1 << 31)), chunk=100)
            rec["p_primary"][i], rec["p_bivariate"][i], rec["b_primary"][i], rec["b_bivariate"][i] = p["primary"], p["bivariate"], obs["primary"], obs["bivariate"]
            rec["dmse"][i], rec["delpd"][i] = fr.lopo(Xs, Yo, SIM["lopo_splits"])
        rows.append({"world": name, "rho": rho, "runs": runs, "reject_primary": float((rec["p_primary"] < 0.05).mean()),
                     "reject_bivariate": float((rec["p_bivariate"] < 0.05).mean()), "mean_slope_primary": float(rec["b_primary"].mean()),
                     "mean_slope_bivariate": float(rec["b_bivariate"].mean()), "mean_lopo_dMSE": float(rec["dmse"].mean()),
                     "share_lopo_dMSE_positive": float((rec["dmse"] > 0).mean()), "mean_lopo_dELPD": float(rec["delpd"].mean())})
        if verbose: print(rows[-1], flush=True)
        pd.DataFrame(rows).to_csv(dst.with_suffix(".partial.csv"), index=False)
    out = pd.DataFrame(rows); out.to_csv(dst, index=False); dst.with_suffix(".partial.csv").unlink()
    return out, info


def real_test(cohort="52", composite=False):
    """The real analysis. This is the only place the separation residuals are read."""
    pg, size, info = player_games(with_resid=True, cohort=cohort)
    fr = Frame(pg, size, SPLITS, SEED)
    if composite: pg = pg.assign(b05=0.5 * (pg.b05 + pg.b10))
    X, t2c, s2c, k = drive_parts(pg, fr)
    Xs, Yo = shrink(X, fr.BN, k), fr.target(pg.rsum.to_numpy())
    obs, p, null = fr.test(Xs, Yo, PERMS, SEED)
    dmse, delpd = fr.lopo(Xs, Yo)
    r_cross, r_y = fr.cross_r(Xs, Yo), fr.y_half_r(pg.rsum.to_numpy())
    out = {"players": info["players"], "k": k, "slope_primary": obs["primary"], "p_primary": p["primary"],
           "slope_bivariate": obs["bivariate"], "p_bivariate": p["bivariate"], "r_cross": r_cross, "r_y_half": r_y,
           "r_disattenuated": r_cross / np.sqrt(R_X_HALF * r_y) if r_y > 0 else np.nan, "lopo_dMSE": dmse, "lopo_dELPD": delpd}
    per = pg.groupby("nfl_id").agg(breaks=("bn", "sum"), routes=("rn", "sum"), drive=("b05", "sum"), resid=("rsum", "sum"))
    per["drive"], per["resid"] = per.drive / per.breaks, per.resid / per.routes
    return out, null, per


if __name__ == "__main__":
    res, info = simulate(); print(info); print(res.to_string(index=False))
