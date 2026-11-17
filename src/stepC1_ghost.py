"""Extension C, Stage 1: the "ghost" baseline (run: python src/stepC1_ghost.py).

A Mixture Density Network predicts where an average rookie WR is 0.5 s and 1.0 s after a route break, in the
canonical frame, from pre-break information only. Cross-fit in 5 folds grouped by player. Every setting below is
fixed in PLAN.md (Extension C, Stage 1) before any fit. No separation data and no Combine tracking are read.

Row-level results go to out/cache_stepC/ (git-ignored). Resumable: a finished (horizon, K) fit is reused.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.distributions import Categorical, MixtureSameFamily, MultivariateNormal

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "raw_data" / "nfl-big-data-bowl-2027"
OUT_DIR = ROOT / "out"
CACHE = OUT_DIR / "cache_stepC"
SEED = 362
torch.set_num_threads(4)

CFG = {"hidden": 32, "lr": 3e-3, "weight_decay": 1e-4, "batch": 256, "max_epochs": 300, "patience": 25,
       "inner_val_share": 0.20, "folds": 5, "eps": 1e-3, "mc_draws": 2000, "nll_margin": 0.02}
ROUTES = ["CORNER", "CROSS", "FLAT", "GO", "HITCH", "IN", "OUT", "POST", "SCREEN", "SLANT"]
CONT = ["combine_height", "combine_weight", "forty", "entry_speed", "entry_vx", "entry_vy"]
HORIZONS = {"05": ("x05", "y05"), "10": ("x10", "y10")}


def load_breaks():
    """Breaks in the angle window with the pre-break inputs attached. Reads no outcome column."""
    B = pd.read_csv(OUT_DIR / "stepC_breaks.csv")
    B = B[B.in_window].copy()
    cr = pd.read_csv(DATA_DIR / "combine_results.csv", usecols=["nfl_id", "combine_position", "combine_height", "combine_weight", "forty"])
    B = B.merge(cr[cr.combine_position == "WR"].drop(columns="combine_position"), on="nfl_id", how="left")
    n0, p0 = len(B), B.nfl_id.nunique()
    B = B.dropna(subset=["combine_height", "combine_weight", "forty"]).reset_index(drop=True)
    rad = np.radians(B.entry_heading)
    B["entry_vx"], B["entry_vy"] = B.entry_speed * np.sin(rad), B.entry_speed * np.cos(rad)
    B.attrs["dropped"] = {"breaks": n0 - len(B), "players": p0 - B.nfl_id.nunique()}
    return B


def design(B):
    """Input matrix: continuous columns first (z-scored later, inside the fold), then one-hots."""
    onehot = np.stack([(B.route_ran == r).to_numpy(float) for r in ROUTES], axis=1)
    side = (B.turn_side == "R").to_numpy(float)[:, None]
    return np.hstack([B[CONT].to_numpy(float), onehot, side]).astype(np.float32)


def player_folds(ids, k, seed):
    """Assign whole players to k folds at random."""
    u = np.unique(ids); rng = np.random.default_rng(seed); rng.shuffle(u)
    return pd.Series(np.arange(len(u)) % k, index=u).reindex(ids).to_numpy()


class MDN(nn.Module):
    def __init__(self, d, K, hidden):
        super().__init__()
        self.K = K
        self.body = nn.Sequential(nn.Linear(d, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh())
        self.logits, self.loc = nn.Linear(hidden, K), nn.Linear(hidden, 2 * K)
        self.diag, self.off = nn.Linear(hidden, 2 * K), nn.Linear(hidden, K)

    def params(self, x):
        h = self.body(x); n = x.shape[0]
        loc = self.loc(h).view(n, self.K, 2)
        d = nn.functional.softplus(self.diag(h)).view(n, self.K, 2) + CFG["eps"]
        L = torch.zeros(n, self.K, 2, 2)
        L[..., 0, 0], L[..., 1, 1], L[..., 1, 0] = d[..., 0], d[..., 1], self.off(h)
        return self.logits(h), loc, L


def mixture(logits, loc, L):
    return MixtureSameFamily(Categorical(logits=logits), MultivariateNormal(loc, scale_tril=L))


TAU_GRID = np.arange(0.70, 1.6001, 0.005)


def fit_one(Xtr, Ytr, gtr, K, seed, temper=False):
    """Fit on training players with early stopping on an inner validation split grouped by player.
    temper=True (Stage 1b): a further 20% of training players are held back as a calibration set and one
    temperature tau is chosen on them; the network never trains or stops on those players."""
    torch.manual_seed(seed)
    part = player_folds(gtr, int(round(1 / CFG["inner_val_share"])), seed + 1)
    inner, calib = part == 0, (part == 1) & temper
    fit = ~inner & ~calib
    Xa, Ya, Xv, Yv = (torch.from_numpy(a) for a in (Xtr[fit], Ytr[fit], Xtr[inner], Ytr[inner]))
    net = MDN(Xtr.shape[1], K, CFG["hidden"])
    opt = torch.optim.Adam(net.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])
    gen = torch.Generator().manual_seed(seed)
    best, best_state, wait, epochs = np.inf, None, 0, 0
    for epoch in range(CFG["max_epochs"]):
        net.train()
        perm = torch.randperm(len(Xa), generator=gen)
        for i in range(0, len(Xa), CFG["batch"]):
            b = perm[i:i + CFG["batch"]]
            loss = -mixture(*net.params(Xa[b])).log_prob(Ya[b]).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad(): v = float(-mixture(*net.params(Xv)).log_prob(Yv).mean())
        epochs = epoch + 1
        if v < best - 1e-5: best, best_state, wait = v, {k: t.clone() for k, t in net.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= CFG["patience"]: break
    net.load_state_dict(best_state); net.eval()
    tau = 1.0
    if temper:
        with torch.no_grad():
            logits, loc, L = net.params(torch.from_numpy(Xtr[calib])); Yc = torch.from_numpy(Ytr[calib])
            nll = [float(-mixture(logits, loc, L * float(t)).log_prob(Yc).mean()) for t in TAU_GRID]
        tau = float(TAU_GRID[int(np.argmin(nll))])
    return net, epochs, tau


def scaler(Xtr, Ytr):
    nc = len(CONT)
    return {"xm": Xtr[:, :nc].mean(0), "xs": Xtr[:, :nc].std(0), "ym": Ytr.mean(0), "ys": Ytr.std(0)}


def predict_yards(net, sc, X, tau=1.0):
    """Mixture parameters in yards for raw inputs X: weights (n, K), means (n, K, 2), Cholesky factors (n, K, 2, 2)."""
    Xz = X.copy(); nc = len(CONT)
    Xz[:, :nc] = (Xz[:, :nc] - sc["xm"]) / sc["xs"]
    with torch.no_grad(): logits, loc, L = net.params(torch.from_numpy(Xz.astype(np.float32)))
    ys, ym = torch.from_numpy(sc["ys"].astype(np.float32)), torch.from_numpy(sc["ym"].astype(np.float32))
    return torch.softmax(logits, -1), loc * ys + ym, L * ys.view(1, 1, 2, 1) * tau


def hdr_level(pi, mu, L, y, draws, seed):
    """Smallest highest-density region that contains y, as a probability (0 = at the mode, 1 = far tail).
    Monte Carlo: the share of draws from the predicted distribution whose density is higher than y's."""
    torch.manual_seed(seed)
    dist = mixture(torch.log(pi), mu, L)
    lp_y = dist.log_prob(y)
    out = torch.zeros(len(y))
    for _ in range(draws // 500):
        out += (dist.log_prob(dist.sample((500,))) > lp_y).float().sum(0)
    return (out / draws).numpy(), (-lp_y).numpy()


def crossfit(B, horizon, K, verbose=True, temper=False):
    """5-fold cross-fit grouped by player. Returns per-break held-out mixture parameters, NLL and HDR level."""
    tag = f"ghost_h{horizon}_K{K}" + ("_T" if temper else "")
    dst = CACHE / f"{tag}.npz"
    if dst.exists(): return dict(np.load(dst))
    X, Y, ids = design(B), B[list(HORIZONS[horizon])].to_numpy(np.float32), B.nfl_id.to_numpy()
    fold = player_folds(ids, CFG["folds"], SEED)
    n = len(B)
    res = {"pi": np.zeros((n, K), np.float32), "mu": np.zeros((n, K, 2), np.float32), "L": np.zeros((n, K, 2, 2), np.float32),
           "nll": np.zeros(n, np.float32), "hdr": np.zeros(n, np.float32), "fold": fold, "epochs": np.zeros(CFG["folds"], int), "tau": np.ones(CFG["folds"])}
    for f in range(CFG["folds"]):
        tr, te = fold != f, fold == f
        sc = scaler(X[tr], Y[tr])
        Xz = X[tr].copy(); Xz[:, :len(CONT)] = (Xz[:, :len(CONT)] - sc["xm"]) / sc["xs"]
        net, ep, tau = fit_one(Xz, (Y[tr] - sc["ym"]) / sc["ys"], ids[tr], K, SEED, temper)
        pi, mu, L = predict_yards(net, sc, X[te], tau)
        hdr, nll = hdr_level(pi, mu, L, torch.from_numpy(Y[te]), CFG["mc_draws"], SEED)
        res["pi"][te], res["mu"][te], res["L"][te], res["nll"][te], res["hdr"][te], res["epochs"][f], res["tau"][f] = pi.numpy(), mu.numpy(), L.numpy(), nll, hdr, ep, tau
        torch.save({"state": net.state_dict(), "scaler": sc, "tau": tau}, CACHE / f"{tag}_fold{f}.pt")
        if verbose: print(f"  horizon {horizon} K={K} fold {f}: {int(tr.sum())} train / {int(te.sum())} held-out breaks, {ep} epochs, tau {tau:.3f}, held-out NLL {nll.mean():.3f}")
    np.savez_compressed(dst, **res)
    return res


def fold_models(horizon, K, d, temper=False):
    out = []
    for f in range(CFG["folds"]):
        ck = torch.load(CACHE / (f"ghost_h{horizon}_K{K}" + ("_T" if temper else "") + f"_fold{f}.pt"), weights_only=False)
        net = MDN(d, K, CFG["hidden"]); net.load_state_dict(ck["state"]); net.eval()
        out.append((net, ck["scaler"]))
    return out


def mixture_mean(pi, mu):
    return (pi.unsqueeze(-1) * mu).sum(1)


def speed_sweep(B, horizon, K, route, n_grid=9):
    """Diagnostic: predicted mean position as entry speed moves across its 10th-90th percentile for one route.
    Entry heading follows its median among real breaks near each speed, so the grid stays inside the data."""
    g = B[B.route_ran == route]
    speeds = np.quantile(g.entry_speed, np.linspace(0.10, 0.90, n_grid))
    rows = []
    for s in speeds:
        near = g.iloc[np.argsort(np.abs(g.entry_speed.to_numpy() - s))[:max(30, len(g) // 10)]]
        rows.append({"combine_height": B.combine_height.median(), "combine_weight": B.combine_weight.median(), "forty": B.forty.median(),
                     "entry_speed": s, "entry_heading": near.entry_heading.median(), "route_ran": route, "turn_side": "R"})
    G = pd.DataFrame(rows)
    rad = np.radians(G.entry_heading); G["entry_vx"], G["entry_vy"] = G.entry_speed * np.sin(rad), G.entry_speed * np.cos(rad)
    X = design(G)
    m = torch.stack([mixture_mean(*predict_yards(net, sc, X)[:2]) for net, sc in fold_models(horizon, K, X.shape[1])]).mean(0).numpy()
    G["mean_x"], G["mean_y"] = m[:, 0], m[:, 1]
    G["exit_deg"], G["dist"] = np.degrees(np.arctan2(m[:, 0], m[:, 1])), np.hypot(m[:, 0], m[:, 1])
    return G[["route_ran", "entry_speed", "entry_heading", "mean_x", "mean_y", "exit_deg", "dist"]]


def player_bootstrap_gap(d, ids, reps=2000, seed=SEED):
    """Standard error of a mean per-break gap, resampling whole players."""
    s = pd.DataFrame({"d": d, "id": ids}).groupby("id").d.agg(["sum", "size"])
    rng = np.random.default_rng(seed); pick = rng.integers(len(s), size=(reps, len(s)))
    return float((s["sum"].to_numpy()[pick].sum(1) / s["size"].to_numpy()[pick].sum(1)).std())


def run(verbose=True, temper=False):
    CACHE.mkdir(parents=True, exist_ok=True)
    B = load_breaks()
    res = {(h, K): crossfit(B, h, K, verbose, temper) for h in HORIZONS for K in (3, 1)}
    return B, res


def collapse_check(r):
    """Is any Gaussian component shrinking toward a point? Works on held-out predicted parameters only."""
    S = r["L"] @ np.swapaxes(r["L"], -1, -2)
    tight = np.sqrt(np.linalg.eigvalsh(S)[..., 0])                       # SD along each component's tightest axis
    mu = (r["pi"][..., None] * r["mu"]).sum(1)
    Smix = (r["pi"][..., None, None] * (S + r["mu"][..., :, None] * r["mu"][..., None, :])).sum(1) - mu[:, :, None] * mu[:, None, :]
    tot = np.sqrt(np.linalg.eigvalsh(Smix)[:, 0])
    return {"smallest Cholesky diagonal (yd)": float(min(r["L"][..., 0, 0].min(), r["L"][..., 1, 1].min())),
            "tightest total SD: min (yd)": float(tot.min()), "tightest total SD: median (yd)": float(np.median(tot)),
            "breaks with a component under 0.05 yd and weight over 5%": int(((tight < 0.05) & (r["pi"] > 0.05)).any(1).sum())}


if __name__ == "__main__":
    import sys
    B, res = run(temper="--temper" in sys.argv)
    print("breaks:", len(B), "| players:", B.nfl_id.nunique(), "| dropped for missing size or forty:", B.attrs["dropped"])
    for (h, K), r in res.items():
        print(f"horizon {h} K={K}: held-out NLL {r['nll'].mean():.4f} | 50% region holds {np.mean(r['hdr'] <= 0.5):.3f} | 90% region holds {np.mean(r['hdr'] <= 0.9):.3f}")
