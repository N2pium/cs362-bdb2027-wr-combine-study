"""Extension C, Stage 4: Combine cornering vs game drive CEOE (0.5 s), Bayesian measurement-error model.

Rules: PLAN.md, Extension C, Stage 4 (committed rules + the decisions logged before any join, commit 861e765).
Order: Combine-only checks -> prior predictive -> fake-data recovery (gate) -> real fit (reads game drive; only real_fit()).
Everything before real_fit() reads only player ids, break COUNTS and covariates from the game side, never drive values.
"""
import gc
from pathlib import Path
import numpy as np
import pandas as pd
import pymc as pm
import nutpie
import stepC4_combine as C

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out"
SEED = 362
S2_DRIVE = 0.904          # per-break noise variance of drive_05 (Stage 3, measured from drive alone)
T2_DRIVE = 0.0412         # lasting player variance of drive_05 (Stage 3); used only to set fake-data truth
PRIMARY = ("CURL_ROUTE_RIGHT", "SLOT_STRIKE_ROUTE_LEFT")
ALL3 = C.DRILLS
# Committed priors were all N(0, 1) / half-N(1); the prior predictive put 23% of rep z beyond |3| and player drive
# means out to +-3.7 (real: z SD 1 by construction, drive player SD ~0.2-0.3). Tightened from the prior predictive only;
# logged in PLAN.md.
PRIORS = {"b": 0.5, "gamma": 0.3, "gamma_entry": 0.5, "sigma": 1.0, "sd_trait": 0.5, "mu_G": 0.5}
# Committed 1,000 + 1,000 left rho with R-hat >= 1.01 in 77-89% of fake fits (ESS ~230); user approved 2,000 + 5,000,
# target_accept 0.99 only if a fit has divergences > 0.
SAMPLER = {"chains": 4, "tune": 2000, "draws": 5000, "target_accept": 0.9}
KEY = ("rho", "sd_C", "sd_G", "b", "gamma", "gamma_entry", "sigma", "mu_G")
FAKE = {"rhos": (0.0, 0.3, 0.6), "fits": 100, "rep_trait_share": 0.2, "coverage": (0.90, 0.99)}


# ---------- data -------------------------------------------------------------------------------------------
def players(cohort="all"):
    """Game-side player table WITHOUT drive values: break count and Combine measurables."""
    b = pd.read_csv(OUT / "cache_stepC" / "break_ceoe.csv", usecols=["nfl_id", "forty", "combine_weight", "combine_height"])
    P = b.groupby("nfl_id").agg(n_breaks=("forty", "size"), forty=("forty", "first"), weight=("combine_weight", "first"),
                                height=("combine_height", "first"))
    if cohort == "52": P = P[P.n_breaks >= 20]
    return P


def reps(drills, P):
    """Kept Combine reps for the given drills and players, with z-scored retention and standardized covariates."""
    R = pd.read_csv(OUT / "cache_stepC" / "combine_rep_metrics.csv")
    R["z"] = R.groupby(["drill_name", "draft_year"]).retention.transform(lambda v: (v - v.mean()) / v.std(ddof=1))   # all players
    R["entry_z"] = R.groupby("drill_name").speed_entry.transform(lambda v: (v - v.mean()) / v.std(ddof=1))
    R = R[R.drill_name.isin(drills) & R.nfl_id.isin(P.index)].copy()
    X = P.loc[P.index.isin(R.nfl_id), ["height", "weight", "forty"]]
    X = (X - X.mean()) / X.std(ddof=1)
    return R, X


def adjusted(R, X):
    """Rep z-score minus what height, weight, forty and entry speed predict (OLS within each drill)."""
    out = []
    for d, g in R.groupby("drill_name"):
        A = np.c_[np.ones(len(g)), X.loc[g.nfl_id].to_numpy(), g.entry_z.to_numpy()]
        beta = np.linalg.lstsq(A, g.z.to_numpy(), rcond=None)[0]
        out.append(g.assign(z_adj=g.z.to_numpy() - A @ beta))
    return pd.concat(out)


# ---------- Combine-only checks -----------------------------------------------------------------------------
def icc1(M):
    """ICC(1) for a players x drills matrix (one-way random effects)."""
    n, k = M.shape
    msb = k * ((M.mean(1) - M.mean()) ** 2).sum() / (n - 1)
    msw = ((M - M.mean(1, keepdims=True)) ** 2).sum() / (n * (k - 1))
    return (msb - msw) / (msb + (k - 1) * msw)


def combine_checks(cohort="all", boots=2000):
    P = players(cohort)
    rng = np.random.default_rng(SEED); res = {}
    R3, X3 = reps(ALL3, P); A3 = adjusted(R3, X3)
    W = A3.groupby(["nfl_id", "drill_name"]).z_adj.mean().unstack().dropna()
    M = W.to_numpy(); bs = [icc1(M[rng.integers(len(M), size=len(M))]) for _ in range(boots)]
    res["icc_3drill"] = {"players": len(M), "icc1": icc1(M), "lo": np.percentile(bs, 2.5), "hi": np.percentile(bs, 97.5)}
    R2, X2 = reps(PRIMARY, P); A2 = adjusted(R2, X2)
    W2 = A2.groupby(["nfl_id", "drill_name"]).z_adj.mean().unstack().dropna().to_numpy()
    r = np.corrcoef(W2.T)[0, 1]
    bs = [np.corrcoef(W2[i].T)[0, 1] for i in (rng.integers(len(W2), size=len(W2)) for _ in range(boots))]
    res["r_curl_slot"] = {"players": len(W2), "r": r, "lo": np.percentile(bs, 2.5), "hi": np.percentile(bs, 97.5)}
    pm_ = R2.groupby("nfl_id").agg(z=("z", "mean"), entry=("speed_entry", "mean"), turn=("turn_deg", "mean"))
    pm_ = pm_.join(P[["height", "weight", "forty"]])
    res["corr_with"] = pm_.corr().loc[["height", "weight", "forty", "entry", "turn"], "z"].to_dict()
    res["rep_counts"] = {"players": R2.nfl_id.nunique(), "reps": len(R2), **R2.drill_name.value_counts().to_dict()}
    return res


# ---------- model -------------------------------------------------------------------------------------------
def design(drills, cohort="all"):
    P = players(cohort); R, X = reps(drills, P)
    ids = X.index.to_numpy(); pid = pd.Index(ids).get_indexer(R.nfl_id)
    dnames = list(drills); did = pd.Index(dnames).get_indexer(R.drill_name)
    return {"ids": ids, "pid": pid, "did": did, "drills": dnames, "X": X.to_numpy(), "entry": R.entry_z.to_numpy(),
            "z": R.z.to_numpy(), "n": P.loc[ids, "n_breaks"].to_numpy(float), "ybar": np.zeros(len(ids))}


def build(D, cv=False, rho_free=True):
    """cv=True: game drive enters through a weighted log-likelihood (weight 0 = held-out player), for model comparison.
    rho_free=False: the two traits are independent (rho = 0)."""
    with pm.Model() as m:
        z_obs = pm.Data("z_obs", D["z"]); y_obs = pm.Data("y_obs", D["ybar"])
        raw = pm.Normal("raw", 0.0, 1.0, shape=(len(D["ids"]), 2))                 # non-centered
        if rho_free:
            chol, corr, sds = pm.LKJCholeskyCov("chol", n=2, eta=2.0, sd_dist=pm.HalfNormal.dist(PRIORS["sd_trait"], shape=2), compute_corr=True)
            pm.Deterministic("rho", corr[0, 1])
            theta = pm.Deterministic("theta", raw @ chol.T)
        else:
            sds = pm.HalfNormal("sds", PRIORS["sd_trait"], shape=2)
            theta = pm.Deterministic("theta", raw * sds)
        pm.Deterministic("sd_C", sds[0]); pm.Deterministic("sd_G", sds[1])
        b = pm.Normal("b", 0.0, PRIORS["b"], shape=len(D["drills"])); gam = pm.Normal("gamma", 0.0, PRIORS["gamma"], shape=3)
        ge = pm.Normal("gamma_entry", 0.0, PRIORS["gamma_entry"]); sig = pm.HalfNormal("sigma", PRIORS["sigma"], shape=len(D["drills"]))
        mu_G = pm.Normal("mu_G", 0.0, PRIORS["mu_G"])
        mu_z = b[D["did"]] + pm.math.dot(D["X"], gam)[D["pid"]] + ge * D["entry"] + theta[D["pid"], 0]
        pm.Normal("z", mu_z, sig[D["did"]], observed=z_obs)
        se = np.sqrt(S2_DRIVE / D["n"])
        if cv:
            w = pm.Data("w_y", np.ones(len(D["ids"])))
            pm.Potential("y_lp", (w * pm.logp(pm.Normal.dist(mu_G + theta[:, 1], se), y_obs)).sum())
        else:
            pm.Normal("y", mu_G + theta[:, 1], se, observed=y_obs)
        # Combine reliability implied by the model: trait share of one rep, and of a player's mean over his reps
        pm.Deterministic("rep_reliability", sds[0] ** 2 / (sds[0] ** 2 + (sig ** 2).mean()))
    return m


def hdi(v, prob):
    """Shortest interval holding `prob` of the draws."""
    v = np.sort(v); k = int(np.floor(prob * len(v))); i = int(np.argmin(v[k:] - v[:len(v) - k]))
    return float(v[i]), float(v[i + k])


def summarize(idata):
    import arviz as az
    post = idata["posterior"]
    rho = np.asarray(post["rho"]).ravel()
    ss = idata["sample_stats"]; div = int(np.asarray(ss["diverging"]).sum())
    mx = lambda a: float(np.nanmax(np.asarray(a))); mn = lambda a: float(np.nanmin(np.asarray(a)))
    rhat = max(mx(az.rhat(idata, var_names=[v])[v]) for v in KEY)
    bulk = min(mn(az.ess(idata, var_names=[v], method="bulk")[v]) for v in KEY)
    tail = min(mn(az.ess(idata, var_names=[v], method="tail")[v]) for v in KEY)
    h90, h95 = hdi(rho, 0.90), hdi(rho, 0.95)
    return {"rho_mean": float(rho.mean()), "rho_sd": float(rho.std(ddof=1)), "rho_median": float(np.median(rho)),
            "rho_hdi90_lo": h90[0], "rho_hdi90_hi": h90[1], "rho_hdi95_lo": h95[0], "rho_hdi95_hi": h95[1],
            "rho_lo": float(np.percentile(rho, 2.5)), "rho_hi": float(np.percentile(rho, 97.5)),
            "p_rho_pos": float((rho > 0).mean()), "divergences": div, "max_rhat": rhat, "min_ess_bulk": bulk, "min_ess_tail": tail,
            "sd_C": float(np.median(np.asarray(post["sd_C"]))), "sd_G": float(np.median(np.asarray(post["sd_G"]))),
            "rep_reliability": float(np.median(np.asarray(post["rep_reliability"])))}


def sample(compiled, seed, target_accept=None):
    kw = dict(SAMPLER); ta = target_accept or kw.pop("target_accept"); kw.pop("target_accept", None)
    return nutpie.sample(compiled, seed=seed, target_accept=ta, progress_bar=False, **kw)


def fit(compiled, seed):
    """Sampler rule: target_accept 0.9; refit at 0.99 only if the first fit has divergences > 0."""
    idata = sample(compiled, seed); s = summarize(idata); s["target_accept"] = SAMPLER["target_accept"]
    if s["divergences"] > 0:
        idata = sample(compiled, seed, target_accept=0.99); s = summarize(idata); s["target_accept"] = 0.99
    return idata, s


def prior_predictive(D, draws=500):
    with build(D):
        pp = pm.sample_prior_predictive(draws=draws, random_seed=SEED)
    z = np.asarray(pp["prior_predictive"]["z"]).ravel(); y = np.asarray(pp["prior_predictive"]["y"]).ravel()
    rho = np.asarray(pp["prior"]["rho"]).ravel()
    q = lambda v: {k: float(np.percentile(v, p)) for k, p in (("p1", 1), ("p50", 50), ("p99", 99))}
    return {"z": {**q(z), "share_abs_gt3": float((np.abs(z) > 3).mean())}, "drive_mean": q(y), "rho_prior": q(rho)}


def fake_data(drills=PRIMARY, cohort="all", tag="primary"):
    """Planted rho on the real player / rep / break structure. Resumable: one row per fit appended to a csv."""
    D = design(drills, cohort); f = OUT / f"stepC4_fake_{tag}.csv"
    done = pd.read_csv(f) if f.exists() else pd.DataFrame(columns=["rho_true", "fit"])
    compiled = nutpie.compile_pymc_model(build(D), var_names=list(KEY) + ["rep_reliability"])   # no per-player draws: memory
    sdC = np.sqrt(FAKE["rep_trait_share"]); sig = np.sqrt(1 - FAKE["rep_trait_share"]); sdG = np.sqrt(T2_DRIVE)
    for rho in FAKE["rhos"]:
        for j in range(FAKE["fits"]):
            if ((done.rho_true == rho) & (done.fit == j)).any(): continue
            rng = np.random.default_rng([SEED, int(rho * 100), j])
            c = rng.standard_normal(len(D["ids"])); e = rng.standard_normal(len(D["ids"]))
            thC = sdC * c; thG = sdG * (rho * c + np.sqrt(1 - rho ** 2) * e)
            z = thC[D["pid"]] + sig * rng.standard_normal(len(D["pid"]))
            y = thG + rng.standard_normal(len(thG)) * np.sqrt(S2_DRIVE / D["n"])
            idata, s = fit(compiled.with_data(z_obs=z, y_obs=y), seed=int(rng.integers(1 << 31)))
            row = pd.DataFrame([{"rho_true": rho, "fit": j, **s, "covered": s["rho_lo"] <= rho <= s["rho_hi"],
                                 "width": s["rho_hi"] - s["rho_lo"]}])
            row.to_csv(f, mode="a", header=not f.exists(), index=False)
            del idata; gc.collect()
            done = pd.concat([done, row])
    return pd.read_csv(f), D


def real_fit(drills=PRIMARY, cohort="all"):
    """THE ONLY FUNCTION THAT READS GAME DRIVE VALUES. Run only after the fake-data gate passes and is reported."""
    D = design(drills, cohort)
    b = pd.read_csv(OUT / "cache_stepC" / "break_ceoe.csv", usecols=["nfl_id", "drive_05"])
    D["ybar"] = b.groupby("nfl_id").drive_05.mean().loc[D["ids"]].to_numpy()
    compiled = nutpie.compile_pymc_model(build(D))
    idata, s = fit(compiled, SEED)
    s["players"] = len(D["ids"]); s["reps"] = len(D["z"])
    return s, idata, D


def compare(D, folds=10):
    """Held-out ELPD of game drive, free rho vs rho = 0. Held-out players keep their Combine reps; their game drive is
    predicted through rho. Leaves out whole players (10 folds) and whole draft classes. Reported, not deciding.
    D must carry the real ybar (from real_fit)."""
    yr = pd.read_csv(OUT / "cache_stepC" / "combine_rep_metrics.csv").groupby("nfl_id").draft_year.first()
    rng = np.random.default_rng(SEED)
    splits = {"players": rng.permutation(len(D["ids"])) % folds, "draft_class": pd.factorize(yr.loc[D["ids"]].to_numpy())[0]}
    se = np.sqrt(S2_DRIVE / D["n"]); out = {}
    comp = {free: nutpie.compile_pymc_model(build(D, cv=True, rho_free=free)) for free in (True, False)}
    kw = dict(SAMPLER); kw.pop("target_accept")
    for scheme, g in splits.items():
        for free, c in comp.items():
            lp = np.zeros(len(D["ids"]))
            for k in np.unique(g):
                held = g == k
                idata = nutpie.sample(c.with_data(w_y=(~held).astype(float)), seed=SEED + int(k), target_accept=0.9,
                                      progress_bar=False, **kw)
                th = np.asarray(idata["posterior"]["theta"])[..., 1].reshape(-1, len(D["ids"]))
                mu = np.asarray(idata["posterior"]["mu_G"]).reshape(-1, 1) + th
                ll = -0.5 * ((D["ybar"] - mu) / se) ** 2 - np.log(se * np.sqrt(2 * np.pi))
                lp[held] = (np.logaddexp.reduce(ll, axis=0) - np.log(len(ll)))[held]
            out[(scheme, free)] = lp
    rows = []
    for scheme in splits:
        a, b = out[(scheme, True)], out[(scheme, False)]; d = a - b
        rows.append({"left_out": scheme, "folds": len(np.unique(splits[scheme])), "elpd_rho_free": a.sum(), "elpd_rho_0": b.sum(),
                     "delta": d.sum(), "se_delta": d.std(ddof=1) * np.sqrt(len(d))})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    import json
    print(json.dumps(combine_checks(), indent=1, default=float))
    D = design(PRIMARY); print("players", len(D["ids"]), "reps", len(D["z"]))
    print(json.dumps(prior_predictive(D), indent=1))
