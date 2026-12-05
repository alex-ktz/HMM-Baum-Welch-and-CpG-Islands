"""
Generate all Part 1 graphs for the presentation.

Usage (from any folder):
    python make_plots.py                 # make every graph
    python make_plots.py inits params    # make only some of them
    python make_plots.py --fresh         # ignore cached training results and retrain

Graphs (saved in ./plots/):
    convergence          convergence.png             log-likelihood per iteration, one run
    params               emission_probs.png          learned P(H/T | coin)
                         transition_probs.png        learned P(coin -> coin)
    runs                 final_ll_per_run.png        our 10 runs, 150 vs 500 iterations
                         final_ll_per_run_zoom.png   same, zoomed to show tiny differences
    maxiter              max_iter_effect.png         final log-likelihood vs max_iter, 10 seeds
    inits                initializations.png         convergence for different initializations

Training is slow (pure-Python forward/backward), so results are cached in ./plots/cache/.
First full run: ~25 minutes. After that, redrawing takes a few seconds.

This file is NOT part of the graded code: q_em.py must stay free of matplotlib.
"""
import argparse
import contextlib
import io
import os
import sys
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")                      # save files only, never open windows
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from q_em import HMM_EM, read_fasta_sequences

DATA = os.path.join(HERE, "data", "q_coins.seq.fa")
OUT = os.path.join(HERE, "plots")
CACHE = os.path.join(OUT, "cache")

SEEDS = range(10)          # random initializations for the max_iter experiment
MAX_ITER = 500             # longest run in the max_iter experiment
INIT_ITERS = 300           # iterations for the initialization experiment
CONV_SEED = 1              # seed used for the single-run graphs (reaches the best LL)

# Results of our own 10 runs at 150 and 500 iterations (unseeded, from the terminal output)
OUR_RUNS_150 = [-6468.537777053088, -6467.982374355779, -6467.982364429142, -6467.982364428318,
                -6467.982364428316, -6467.98236442832, -6467.982364428318, -6467.982364428318,
                -6467.982364428318, -6467.982364428321]
OUR_RUNS_500 = [-6467.982364428319, -6467.982364428321, -6467.982364428321, -6467.982364428319,
                -6467.982364428321, -6467.982364428321, -6467.982364428319, -6467.982364428321,
                -6467.982364428321, -6467.982364428319]

# ---------------------------------------------------------------- style
TEXT, TEXT2, GRID, BAND = "#191919", "#666666", "#e5e5e5", "#efefef"
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#6a4ce2"]  # fixed order
BLUE, ORANGE = COLORS[0], COLORS[1]
LL_LABEL = r"$\sum_j \log P(X^j \mid \theta)$"


def style(ax, grid="both"):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=8)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.7)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.tight_layout()
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print("  saved", path)


# ---------------------------------------------------------------- training helpers
_SEQS = None


def seqs():
    global _SEQS
    if _SEQS is None:
        _SEQS = read_fasta_sequences(DATA)
    return _SEQS


def train(iters, seed=None, initial=None, transition=None, emission=None):
    """Create an HMM (random init from `seed`), optionally override parameters, train it."""
    if seed is not None:
        np.random.seed(seed)
    with contextlib.redirect_stdout(io.StringIO()):          # silence the init prints
        h = HMM_EM(["S1", "S2"], ["H", "T"])
    if initial is not None:
        h.initial = np.array(initial, float)
    if transition is not None:
        h.transition = np.array(transition, float)
    if emission is not None:
        h.emission = np.array(emission, float)
    h.baum_welch(seqs(), max_iter=iters)
    return dict(ll=np.array(h.log_likelihoods), transition=h.transition.copy(),
                emission=h.emission.copy(), initial=h.initial.copy())


def cached(name, compute, fresh):
    path = os.path.join(CACHE, name + ".npy")
    if os.path.exists(path) and not fresh:
        return np.load(path, allow_pickle=True).item()
    print(f"  training '{name}' (slow, result will be cached)...")
    t0 = time.time()
    res = compute()
    np.save(path, res, allow_pickle=True)
    print(f"  done in {time.time() - t0:.0f}s")
    return res


def seed_runs(fresh):
    """One long run per seed. baum_welch records the LL BEFORE each update, so we run
    MAX_ITER+1 iterations: ll[k] is then the LL of the parameters returned by max_iter=k."""
    def compute():
        out = {}
        for s in SEEDS:
            out[s] = train(MAX_ITER + 1, seed=s)
            print(f"    seed {s}: final LL {out[s]['ll'][-1]:.6f}")
        return out
    return cached("seed_runs", compute, fresh)


INITS = {
    "random (baseline)":     dict(seed=CONV_SEED),
    "initial = [1, 0]":      dict(seed=CONV_SEED, initial=[1.0, 0.0]),
    "good guess":            dict(transition=[[0.9, 0.1], [0.2, 0.8]],
                                  emission=[[0.5, 0.5], [0.9, 0.1]]),
    "uniform emissions":     dict(seed=CONV_SEED, emission=[[0.5, 0.5], [0.5, 0.5]]),
    "everything uniform":    dict(transition=[[0.5, 0.5], [0.5, 0.5]],
                                  emission=[[0.5, 0.5], [0.5, 0.5]]),
    "a zero: P(T | S2) = 0": dict(seed=CONV_SEED, emission=[[0.5, 0.5], [1.0, 0.0]]),
}


def init_runs(fresh):
    def compute():
        out = {}
        for name, kw in INITS.items():
            out[name] = train(INIT_ITERS, **kw)
            print(f"    {name:24s} final LL {out[name]['ll'][-1]:.4f}")
        return out
    return cached("init_runs", compute, fresh)


def fair_first(res):
    """Reorder states as (Fair, Loaded): the fair coin is the row closest to 50/50."""
    fair = int(np.argmin(np.abs(res["emission"][:, 0] - 0.5)))
    order = [fair, 1 - fair]
    return res["emission"][order], res["transition"][np.ix_(order, order)]


# ---------------------------------------------------------------- graphs
def plot_convergence(fresh):
    ll = seed_runs(fresh)[CONV_SEED]["ll"][:150]
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.plot(np.arange(1, len(ll) + 1), ll, color=BLUE, lw=2)
    ax.set_xlabel("Iteration", color=TEXT, fontsize=9)
    ax.set_ylabel(LL_LABEL, color=TEXT, fontsize=10)
    ax.set_title("Baum-Welch convergence (one run, 150 iterations)", color=TEXT,
                 fontsize=11, loc="left")
    ax.annotate(f"final {ll[-1]:.2f}", xy=(len(ll), ll[-1]), xytext=(-60, -30),
                textcoords="offset points", fontsize=8, color=TEXT,
                arrowprops=dict(arrowstyle="-", color=TEXT2, lw=0.8))
    style(ax)
    save(fig, "convergence.png")


def plot_params(fresh):
    E, Tm = fair_first(seed_runs(fresh)[CONV_SEED])
    names = ["Fair", "Loaded"]

    # emission bars
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    x, w = np.arange(2), 0.36
    for j, (obs, col) in enumerate([("Heads (H)", BLUE), ("Tails (T)", ORANGE)]):
        bars = ax.bar(x + (j - 0.5) * (w + 0.02), E[:, j], width=w, color=col,
                      label=obs, zorder=3)
        for b, v in zip(bars, E[:, j]):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.1%}",
                    ha="center", va="bottom", fontsize=9, color=TEXT)
    ax.axhline(0.5, color=TEXT2, lw=0.8, ls="--", zorder=2)
    ax.set_xticks(x, names, color=TEXT, fontsize=10)
    ax.set_ylim(0, 1.08)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_ylabel("P(result | coin)", color=TEXT, fontsize=9)
    ax.set_title("Emission probabilities per coin", color=TEXT, fontsize=11, loc="left")
    style(ax, grid="y")
    ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=2)
    save(fig, "emission_probs.png")

    # transition heatmap
    fig, ax = plt.subplots(figsize=(4.6, 3.8))
    im = ax.imshow(Tm, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            v = Tm[i, j]
            ax.text(j, i, f"{v:.1%}", ha="center", va="center", fontsize=13,
                    color="white" if v > 0.55 else TEXT)
    ax.set_xticks([0, 1], names, fontsize=10, color=TEXT)
    ax.set_yticks([0, 1], names, fontsize=10, color=TEXT)
    ax.set_xlabel("To coin (time t+1)", color=TEXT, fontsize=9)
    ax.set_ylabel("From coin (time t)", color=TEXT, fontsize=9)
    ax.set_title("Transition probabilities", color=TEXT, fontsize=11, loc="left")
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=TEXT2, labelsize=8)
    save(fig, "transition_probs.png")


def plot_runs(_fresh):
    runs = np.arange(1, 11)
    best = max(OUR_RUNS_150 + OUR_RUNS_500)

    # plain view
    fig, ax = plt.subplots(figsize=(6, 3.4))
    for off, data, col, lab in [(-0.12, OUR_RUNS_150, BLUE, "max_iter = 150"),
                                (0.12, OUR_RUNS_500, ORANGE, "max_iter = 500")]:
        ax.scatter(runs + off, np.array(data) - best, s=46, color=col, edgecolor="white",
                   linewidth=1.5, zorder=3, label=lab)
    ax.axhline(0, color=TEXT2, lw=1, ls="--", zorder=1)
    ax.annotate("run 1 had not converged yet\n(0.56 below the best)",
                xy=(0.88, OUR_RUNS_150[0] - best), xytext=(2.3, -0.45), fontsize=8,
                color=TEXT, arrowprops=dict(arrowstyle="-", color=TEXT2, lw=0.8))
    ax.set_xticks(runs)
    ax.set_xlabel("Run (different random initialization)", color=TEXT, fontsize=9)
    ax.set_ylabel(f"log-likelihood − best\n(best = {best:.3f})", color=TEXT, fontsize=9)
    ax.set_title("Final log-likelihood per run", color=TEXT, fontsize=11, loc="left")
    ax.set_ylim(-0.65, 0.1)
    style(ax, grid="y")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    save(fig, "final_ll_per_run.png")

    # zoomed (symlog) view
    ref = min(OUR_RUNS_500)
    ulp = np.spacing(abs(ref))                     # float64 resolution near 6468 (~9e-13)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.set_yscale("symlog", linthresh=1e-12, linscale=1.0)
    ax.axhspan(-6 * ulp, 6 * ulp, color=BAND, zorder=0)
    ax.text(0.6, 6.5 * ulp, "float64 rounding noise (±6 ulp ≈ ±5e-12)", fontsize=7,
            color=TEXT2, ha="left", va="bottom")
    for off, data, col, lab in [(-0.13, OUR_RUNS_150, BLUE, "max_iter = 150"),
                                (0.13, OUR_RUNS_500, ORANGE, "max_iter = 500")]:
        ax.scatter(runs + off, np.array(data) - ref, s=46, color=col, edgecolor="white",
                   linewidth=1.5, zorder=3, label=lab)
    ax.axhline(0, color=TEXT2, lw=0.8, ls="--", zorder=1)
    ax.set_xticks(runs)
    ax.set_xlim(0.5, 10.5)
    ax.set_xlabel("Run (different random initialization)", color=TEXT, fontsize=9)
    ax.set_ylabel(f"log-likelihood − ({ref:.12f})\n(symlog scale)", color=TEXT, fontsize=9)
    ax.set_title("Final log-likelihood per run, zoomed to show tiny differences",
                 color=TEXT, fontsize=11, loc="left")
    ax.set_ylim(-1, 1e-10)
    ax.set_yticks([-1, -1e-2, -1e-4, -1e-6, -1e-8, -1e-10, -1e-12, 0, 1e-12, 1e-10])
    style(ax, grid="y")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    save(fig, "final_ll_per_run_zoom.png")


def plot_maxiter(fresh):
    runs = seed_runs(fresh)
    curves = {s: r["ll"][1:] for s, r in runs.items()}      # index k-1 -> max_iter = k
    best = max(c[-1] for c in curves.values())
    stuck = [s for s, c in curves.items() if best - c[-1] > 1.0]
    k = np.arange(1, MAX_ITER + 1)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))

    for s, c in curves.items():
        a1.plot(k, c, color=ORANGE if s in stuck else BLUE, lw=1.6, alpha=0.85)
    a1.set_xscale("log")
    a1.axvline(150, color=TEXT2, lw=0.8, ls="--")
    a1.text(150, 1.01, "150", transform=a1.get_xaxis_transform(), fontsize=8,
            color=TEXT2, ha="center", va="bottom")
    a1.set_xlabel("max_iter (log scale)", color=TEXT, fontsize=9)
    a1.set_ylabel("final " + LL_LABEL, color=TEXT, fontsize=9)
    a1.set_title("A. Final log-likelihood vs. max iterations", color=TEXT, fontsize=10,
                 loc="left", pad=14)
    a1.plot([], [], color=BLUE, lw=2, label=f"reaches best ({len(curves) - len(stuck)} seeds)")
    a1.plot([], [], color=ORANGE, lw=2, label=f"stuck at saddle point ({len(stuck)} seeds)")
    a1.legend(frameon=False, fontsize=8, loc="lower right")
    style(a1)

    floor = np.spacing(abs(best))
    for s, c in curves.items():
        if s not in stuck:
            a2.plot(k, np.maximum(best - c, floor), color=BLUE, lw=1.4, alpha=0.85)
    a2.set_yscale("log")
    a2.axhspan(floor / 2, 8 * floor, color=BAND, zorder=0)
    a2.text(5, 9 * floor, "float64 rounding floor", fontsize=7, color=TEXT2,
            ha="left", va="bottom")
    a2.axvline(150, color=TEXT2, lw=0.8, ls="--")
    a2.text(150, 1.01, "150", transform=a2.get_xaxis_transform(), fontsize=8,
            color=TEXT2, ha="center", va="bottom")
    a2.set_xlim(0, MAX_ITER)
    a2.set_xlabel("max_iter", color=TEXT, fontsize=9)
    a2.set_ylabel("best − final log-likelihood (log scale)", color=TEXT, fontsize=9)
    a2.set_title("B. Distance from the best, zoomed", color=TEXT, fontsize=10, loc="left",
                 pad=14)
    style(a2)

    fig.suptitle("More iterations never lower the likelihood; after convergence they stop helping",
                 color=TEXT, fontsize=11, x=0.01, ha="left")
    save(fig, "max_iter_effect.png")


def plot_inits(fresh):
    res = init_runs(fresh)
    styles = ["-", "--", "-", "-", ":", "-"]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for (name, r), col, ls in zip(res.items(), COLORS, styles):
        ll = r["ll"]
        ax.plot(np.arange(1, len(ll) + 1), ll, color=col, lw=2, ls=ls,
                label=f"{name}  (final {ll[-1]:.1f})")
    ax.set_xscale("log")
    ax.set_ylim(-7000, -6440)
    ax.set_xlim(1, INIT_ITERS)
    ax.set_xlabel("Iteration (log scale)", color=TEXT, fontsize=9)
    ax.set_ylabel(LL_LABEL, color=TEXT, fontsize=10)
    ax.set_title("Baum-Welch convergence for different initializations", color=TEXT,
                 fontsize=11, loc="left")
    style(ax)
    ax.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5))
    save(fig, "initializations.png")


GRAPHS = {
    "convergence": plot_convergence,
    "params": plot_params,
    "runs": plot_runs,
    "maxiter": plot_maxiter,
    "inits": plot_inits,
}

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Generate the Part 1 graphs.")
    p.add_argument("graphs", nargs="*",
                   help=f"which graphs to make: {', '.join(GRAPHS)} (default: all)")
    p.add_argument("--fresh", action="store_true", help="retrain instead of using the cache")
    args = p.parse_args()
    unknown = [g for g in args.graphs if g not in GRAPHS]
    if unknown:
        p.error(f"unknown graph(s) {unknown}; choose from {list(GRAPHS)}")

    os.makedirs(CACHE, exist_ok=True)
    for name in args.graphs or GRAPHS:
        print(f"[{name}]")
        GRAPHS[name](args.fresh)
