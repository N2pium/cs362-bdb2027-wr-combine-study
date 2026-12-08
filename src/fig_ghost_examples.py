"""Demo figure: ghost-receiver predictions on real route breaks (run: python src/fig_ghost_examples.py).

Uses the held-out, temperature-scaled K = 3 predictions (each break is scored by a model that never saw its player).
Selection rule, so the examples are not hand-picked: for each route, the break whose actual positions are the most
TYPICAL for the ghost (median of its two region levels closest to the route's median). No player is named.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from stepC1_ghost import CACHE, OUT_DIR, load_breaks, mixture

ROUTES = ["IN", "OUT", "SLANT", "CROSS"]
HORIZONS = {"05": (5, "#2a78d6", "0.5 s after"), "10": (10, "#e07b24", "1.0 s after")}
APEX = 10  # frame index of the break inside each 21-frame window


def region(res, i, xs, ys, mass=(0.9, 0.5), draws=20000):
    """Density on a grid and the density thresholds of the highest-density regions."""
    torch.manual_seed(362)
    one = lambda a: torch.from_numpy(a[i:i + 1].astype(np.float32))
    dist = mixture(torch.log(one(res["pi"])), one(res["mu"]), one(res["L"]))
    grid = torch.from_numpy(np.stack(np.meshgrid(xs, ys), -1).reshape(-1, 1, 2).astype(np.float32))
    with torch.no_grad():
        dens = torch.exp(dist.log_prob(grid)).numpy().reshape(len(ys), len(xs))
        sample_dens = torch.exp(dist.log_prob(dist.sample((draws,)))).numpy().ravel()
    return dens, [float(np.quantile(sample_dens, 1 - m)) for m in mass]


def main():
    all_breaks = pd.read_csv(OUT_DIR / "stepC_breaks.csv")
    paths = np.load(OUT_DIR / "stepC_windows.npz")["canonical"]
    B = load_breaks()
    keys = ["game_id", "play_id", "nfl_id"]
    row_of = all_breaks.assign(row=np.arange(len(all_breaks))).set_index(keys).row
    paths = paths[row_of.loc[pd.MultiIndex.from_frame(B[keys])].to_numpy()]
    res = {h: np.load(CACHE / f"ghost_h{h}_K3_T.npz") for h in HORIZONS}
    assert all(len(res[h]["hdr"]) == len(B) for h in HORIZONS), "cache does not match the break table"
    assert np.allclose(paths[:, APEX + 5], B[["x05", "y05"]], atol=1e-4), "paths are misaligned"
    level = (res["05"]["hdr"] + res["10"]["hdr"]) / 2

    fig, axes = plt.subplots(1, len(ROUTES), figsize=(14, 4.8), facecolor="white", sharex=True, sharey=True)
    xs, ys = np.linspace(-3, 9, 241), np.linspace(-4, 9, 261)
    for ax, route in zip(axes, ROUTES):
        idx = np.flatnonzero(B.route_ran.to_numpy() == route)
        i = idx[np.argmin(np.abs(level[idx] - np.median(level[idx])))]
        for h, (step, color, label) in HORIZONS.items():
            dens, (t90, t50) = region(res[h], i, xs, ys)
            ax.contourf(xs, ys, dens, levels=[t90, t50, dens.max() + 1], colors=[color, color], alpha=0.22)
            ax.contour(xs, ys, dens, levels=[t90, t50], colors=color, linewidths=1)
            ax.plot(*paths[i, APEX + step], "o", ms=9, color=color, mec="black", zorder=5, label=f"actual, {label}")
        ax.plot(paths[i, :, 0], paths[i, :, 1], color="black", lw=2, zorder=4, label="real path")
        ax.plot(0, 0, "s", ms=8, color="black", zorder=5, label="break point")
        ax.set_title(f"{route} route", fontsize=13)
        ax.set_aspect("equal")
        ax.set_xlim(-3, 9); ax.set_ylim(-4, 9)
    axes[0].set_ylabel("yards along the approach")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=11)
    fig.suptitle("Ghost receiver: shaded = where the model expects an average rookie to be (50% and 90% regions)", fontsize=13)
    fig.supxlabel("yards across", y=0.09, fontsize=11)
    fig.tight_layout(rect=(0, 0.09, 1, 0.95))
    fig.savefig(OUT_DIR / "ghost_examples.png", dpi=150)
    print("saved", OUT_DIR / "ghost_examples.png")


if __name__ == "__main__":
    main()
