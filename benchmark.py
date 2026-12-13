"""
Fair comparison of Random Search, Grid Search and Constrained Bayesian
Optimization on the toy energy-latency problem:

    minimise Energy(x, y)   subject to   Latency(x, y) <= L_MAX,   x, y in [0, 1]

Run:  python benchmark.py
"""
import numpy as np
from scipy.special import ndtr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------- problem
L_MAX = 50.0
BUDGET = 30          
N_INIT = 10
N_SEEDS = 30
LENGTH_SCALE, SIGMA_F, JITTER = 0.3, 1.0, 1e-6


def latency(x, y):
    return 80 - 35 * x - 20 * y + 10 * x * y


def energy(x, y):
    return 100 + 30 * x**2 + 20 * y**2 - 15 * x * y


def true_optimum(l_max=L_MAX, n=2001):
    g = np.linspace(0, 1, n)
    X, Y = np.meshgrid(g, g)
    e = np.where(latency(X, Y) <= l_max, energy(X, Y), np.inf)
    return float(e.min())


OPT = true_optimum()


def best_so_far(points):
    """Best feasible energy after each evaluation (inf if none feasible yet)."""
    best, out = np.inf, []
    for x, y in points:
        if latency(x, y) <= L_MAX:
            best = min(best, energy(x, y))
        out.append(best)
    return np.array(out)


# ---------------------------------------------------------------- methods
def random_points(rng):
    return rng.uniform(0, 1, size=(BUDGET, 2))


def random_search(rng):
    return best_so_far(random_points(rng))


def grid_points(rows=6, cols=5):
    assert rows * cols == BUDGET
    xs = (np.arange(rows) + 0.5) / rows
    ys = (np.arange(cols) + 0.5) / cols
    return np.array([(x, y) for x in xs for y in ys])


def grid_search(rows=6, cols=5):
    return best_so_far(grid_points(rows, cols))


def kernel(A, B):
    d2 = ((A[:, None, :] - B[None, :, :]) ** 2).sum(-1)
    return SIGMA_F**2 * np.exp(-d2 / (2 * LENGTH_SCALE**2))


def bayes_opt_points(rng, n_candidates=5000):
    X = rng.uniform(0, 1, size=(N_INIT, 2))
    YE = energy(X[:, 0], X[:, 1])
    YL = latency(X[:, 0], X[:, 1])

    for _ in range(BUDGET - N_INIT):
        mE, sE = YE.mean(), (YE.std() or 1.0)
        mL, sL = YL.mean(), (YL.std() or 1.0)
        K = kernel(X, X) + JITTER * np.eye(len(X))
        Kinv = np.linalg.inv(K)
        aE = Kinv @ ((YE - mE) / sE)
        aL = Kinv @ ((YL - mL) / sL)

        C = rng.uniform(0, 1, size=(n_candidates, 2))
        Ks = kernel(C, X)
        var = np.maximum(SIGMA_F**2 - np.einsum("ij,jk,ik->i", Ks, Kinv, Ks), 0.0)

        muE = mE + sE * (Ks @ aE)
        muL = mL + sL * (Ks @ aL)
        sigE = sE * np.sqrt(var)
        sigL = sL * np.sqrt(var)

        p_feas = np.where(sigL > 0, ndtr((L_MAX - muL) / np.maximum(sigL, 1e-12)),
                          (muL <= L_MAX).astype(float))
        feasible = YL <= L_MAX
        if feasible.any():
            best = YE[feasible].min()
            z = (best - muE) / np.maximum(sigE, 1e-12)
            pdf = np.exp(-z * z / 2) / np.sqrt(2 * np.pi)
            ei = np.where(sigE > 0, (best - muE) * ndtr(z) + sigE * pdf,
                          np.maximum(best - muE, 0.0))
            score = ei * p_feas                    
        else:
            score = p_feas                        

        x, y = C[np.argmax(score)]
        X = np.vstack([X, [x, y]])
        YE = np.append(YE, energy(x, y))
        YL = np.append(YL, latency(x, y))

    return X


def bayes_opt(rng, n_candidates=5000):
    return best_so_far(bayes_opt_points(rng, n_candidates))


# ---------------------------------------------------------------- experiment
def main():
    rand = np.empty((N_SEEDS, BUDGET))
    bo = np.empty((N_SEEDS, BUDGET))
    for s in range(N_SEEDS):
        rand[s] = random_search(np.random.default_rng(1000 + s))
        bo[s] = bayes_opt(np.random.default_rng(2000 + s))
    grid = grid_search()

    print(f"Constraint: Latency <= {L_MAX}.  True optimum energy = {OPT:.4f}")
    print(f"Budget = {BUDGET} evaluations per run, {N_SEEDS} seeds.\n")
    print(f"{'Method':<22}{'median regret':>15}{'mean regret':>14}{'worst':>10}{'no-feasible runs':>19}")
    for name, arr in (("Random search", rand), ("Bayesian opt (cEI)", bo)):
        final = arr[:, -1] - OPT
        bad = np.isinf(final).sum()
        ok = final[np.isfinite(final)]
        print(f"{name:<22}{np.median(ok):>15.4f}{ok.mean():>14.4f}{ok.max():>10.4f}{bad:>19d}")
    print(f"{'Grid search (6x5)':<22}{grid[-1] - OPT:>15.4f}{'(deterministic)':>14}")

    xs = np.arange(1, BUDGET + 1)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for arr, label, color in ((rand, "Random search", "#888888"),
                              (bo, "Constrained Bayesian opt.", "#1F3864")):
        reg = np.where(np.isfinite(arr), arr - OPT, np.nan)
        med = np.nanmedian(reg, axis=0)
        q1, q3 = np.nanpercentile(reg, 25, axis=0), np.nanpercentile(reg, 75, axis=0)
        ax.plot(xs, med, label=label, color=color, lw=2)
        ax.fill_between(xs, q1, q3, color=color, alpha=0.18)
    ax.axhline(grid[-1] - OPT, ls="--", color="#dc2626", label="Grid search (final, 30 pts)")
    ax.axvline(N_INIT, ls=":", color="k", lw=0.8)
    ax.text(N_INIT + 0.3, 0.80, "BO guided\nsearch starts", fontsize=8, transform=ax.get_xaxis_transform())
    ax.set_yscale("log")
    ax.set_xlabel("Number of evaluations")
    ax.set_ylabel("Regret: best feasible energy - true optimum")
    ax.set_title(f"Energy-latency toy problem (L <= {L_MAX:g}), {N_SEEDS} seeds")
    ax.legend()
    fig.tight_layout()
    fig.savefig("convergence.png", dpi=150)
    print("\nSaved convergence.png")


if __name__ == "__main__":
    main()
