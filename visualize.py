"""
Draws where each method looked on the energy-latency landscape.

Background colour = Energy (darker = lower energy).
Grey region      = infeasible (Latency > L_MAX).
Black curve      = the constraint boundary, Latency = L_MAX.
Red X            = true constrained optimum (found by brute force).
Gold star        = best feasible point the method actually found.

Run:  python visualize.py        (needs benchmark.py in the same folder)
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import benchmark as b

RANDOM_SEED, BO_SEED = 1000, 2000


def best_feasible(points):
    best = None
    for x, y in points:
        if b.latency(x, y) <= b.L_MAX and (best is None or b.energy(x, y) < b.energy(*best)):
            best = (x, y)
    return best


def landscape(ax, vmin, vmax):
    g = np.linspace(0, 1, 400)
    X, Y = np.meshgrid(g, g)
    E, L = b.energy(X, Y), b.latency(X, Y)
    im = ax.imshow(E, extent=(0, 1, 0, 1), origin="lower", cmap="viridis_r",
                   vmin=vmin, vmax=vmax, aspect="equal")
    ax.contourf(X, Y, L, levels=[b.L_MAX, 1e9], colors=["#d9d9d9"], alpha=0.75)  # infeasible
    ax.contour(X, Y, L, levels=[b.L_MAX], colors="black", linewidths=1.6)
    # true optimum, found by brute force on a fine grid
    Em = np.where(L <= b.L_MAX, E, np.inf)
    i = np.unravel_index(np.argmin(Em), Em.shape)
    ax.plot(X[i], Y[i], "x", color="red", ms=11, mew=2.5, zorder=6)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xlabel("x"); ax.set_ylabel("y")
    return im


def mark_best(ax, pts):
    bp = best_feasible(pts)
    if bp is not None:
        ax.plot(*bp, marker="*", color="gold", mec="black", ms=17, zorder=7)
        return b.energy(*bp)
    return float("nan")


def main():
    rnd = b.random_points(np.random.default_rng(RANDOM_SEED))
    grd = b.grid_points()
    bo = b.bayes_opt_points(np.random.default_rng(BO_SEED))

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.6), constrained_layout=True)
    vmin, vmax = 100, 135

    # 1) random search
    im = landscape(axes[0], vmin, vmax)
    axes[0].scatter(rnd[:, 0], rnd[:, 1], c="white", edgecolors="black", s=42, zorder=5)
    e = mark_best(axes[0], rnd)
    axes[0].set_title(f"Random search ({b.BUDGET} points)\nbest feasible E = {e:.2f}  (regret {e - b.OPT:.2f})")

    # 2) grid search
    landscape(axes[1], vmin, vmax)
    for v in np.arange(0, 1.0001, 1 / 6): axes[1].axvline(v, color="white", lw=0.4, alpha=0.6)
    for v in np.arange(0, 1.0001, 1 / 5): axes[1].axhline(v, color="white", lw=0.4, alpha=0.6)
    axes[1].scatter(grd[:, 0], grd[:, 1], c="white", edgecolors="black", s=42, zorder=5)
    e = mark_best(axes[1], grd)
    axes[1].set_title(f"Grid search (6x5 cell midpoints)\nbest feasible E = {e:.2f}  (regret {e - b.OPT:.2f})")

    # 3) Bayesian optimisation: hollow = random start, numbered = guided picks
    landscape(axes[2], vmin, vmax)
    init, guided = bo[:b.N_INIT], bo[b.N_INIT:]
    axes[2].scatter(init[:, 0], init[:, 1], facecolors="none", edgecolors="black", s=46, zorder=5)
    axes[2].plot(guided[:, 0], guided[:, 1], "-", color="black", lw=0.7, alpha=0.35, zorder=4)
    axes[2].scatter(guided[:, 0], guided[:, 1], c=np.arange(1, len(guided) + 1),
                    cmap="autumn_r", edgecolors="black", s=46, zorder=5)
    for k in (0, len(guided) - 1):
        axes[2].annotate(str(k + 1), guided[k], xytext=(5, 5), textcoords="offset points",
                         fontsize=8, weight="bold", zorder=8,
                         bbox=dict(fc="white", ec="none", alpha=0.8, pad=0.8))
    axes[2].text(0.02, 0.02, "guided picks: yellow = early, red = late\nhollow = random starts", transform=axes[2].transAxes,
                 fontsize=8, bbox=dict(fc="white", ec="none", alpha=0.85))
    e = mark_best(axes[2], bo)
    axes[2].set_title(f"Constrained Bayesian optimisation\n(10 random starts, 20 guided)  best E = {e:.2f}  (regret {e - b.OPT:.3f})")

    cb = fig.colorbar(im, ax=axes, shrink=0.85, pad=0.01)
    cb.set_label("Energy (darker = lower)")

    # legend, drawn once
    from matplotlib.lines import Line2D
    handles = [
        Line2D([], [], marker="o", color="w", mfc="white", mec="black", ms=8, label="point evaluated"),
        Line2D([], [], marker="*", color="w", mfc="gold", mec="black", ms=14, label="best feasible found"),
        Line2D([], [], marker="x", color="red", ls="", ms=9, mew=2.5, label="true optimum"),
        Line2D([], [], color="black", lw=1.6, label=f"constraint: Latency = {b.L_MAX:g}"),
        plt.Rectangle((0, 0), 1, 1, fc="#d9d9d9", ec="none", label="infeasible (Latency > limit)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.45, -0.06))
    fig.suptitle("Where each method looks on the energy-latency landscape (one seed shown; see convergence.png for 30 seeds)", fontsize=13)
    fig.savefig("search_paths.png", dpi=150, bbox_inches="tight")
    print("Saved search_paths.png")


if __name__ == "__main__":
    main()
