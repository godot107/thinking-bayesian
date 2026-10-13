"""Figures for the notebooks and the blog. Each function draws one figure and, given `name`,
saves it to reports/<name>.png (committed, so the README and blog can link to it)."""
from __future__ import annotations

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from . import config, core

matplotlib.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                            "axes.grid": True, "grid.alpha": 0.3, "font.size": 10})
BLUE, ORANGE, GREY, GREEN, RED = "#1f77b4", "#ff7f0e", "#7f7f7f", "#2ca02c", "#d62728"


def save(fig, name):
    if name:
        config.REPORTS.mkdir(parents=True, exist_ok=True)
        fig.savefig(config.REPORTS / f"{name}.png", bbox_inches="tight", dpi=130)
    return fig


# --- pricing -------------------------------------------------------------------------------

def shrinkage_vs_truth(true, est_none, est_partial, n_obs, name=None):
    """Per-product elasticity: no pooling vs partial pooling against the simulated truth."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharex=True, sharey=True)
    lims = [min(true.min(), est_none.min(), est_partial.min()) - 0.3,
            max(true.max(), est_none.max(), est_partial.max()) + 0.3]
    for ax, est, title in ((axes[0], est_none, "No pooling"), (axes[1], est_partial, "Partial pooling")):
        sc = ax.scatter(true, est, c=n_obs, cmap="viridis", s=30)
        ax.plot(lims, lims, color=GREY, ls="--", lw=1)
        rmse = np.sqrt(np.mean((est - true) ** 2))
        ax.set(title=f"{title}  (RMSE {rmse:.2f})", xlabel="true elasticity", xlim=lims, ylim=lims)
    axes[0].set_ylabel("posterior mean")
    fig.colorbar(sc, ax=axes, label="months of data")
    return save(fig, name)


def forest(names, draws_a, draws_b, label_a, label_b, xlabel, name=None, ref=None):
    """Two posteriors per item, sorted by the second: point = median, bar = 90% interval."""
    order = np.argsort(np.median(draws_b, 0))
    y = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(7, max(3, 0.18 * len(order) + 1)))
    for draws, off, col, lab in ((draws_a, -0.18, GREY, label_a), (draws_b, 0.18, BLUE, label_b)):
        lo, hi = core.interval(draws[:, order])
        ax.hlines(y + off, lo, hi, color=col, lw=1.5)
        ax.plot(np.median(draws[:, order], 0), y + off, "o", color=col, ms=3.5, label=lab)
    if ref is not None:
        ax.axvline(ref, color=RED, ls=":", lw=1)
    ax.set_yticks(y, np.asarray(names)[order], fontsize=7)
    ax.set_xlabel(xlabel)
    ax.legend(loc="lower right")
    return save(fig, name)


def margin_curves(grid, p0, cost, beta_draws, margin_fn, name=None):
    """Expected margin over the posterior vs margin at the posterior-mean elasticity."""
    exp = np.array([margin_fn(p, p0, cost, beta_draws).mean() for p in grid])
    plug = margin_fn(grid, p0, cost, beta_draws.mean())
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(grid / p0, plug / plug.max(), color=GREY, label="plug-in (posterior mean β)")
    ax.plot(grid / p0, exp / exp.max(), color=BLUE, label="expected over posterior")
    for curve, col in ((plug, GREY), (exp, BLUE)):
        ax.axvline(grid[curve.argmax()] / p0, color=col, ls="--", lw=1)
    ax.set(xlabel="price / current price", ylabel="margin (scaled to own max)")
    ax.legend()
    return save(fig, name)


# --- A/B -----------------------------------------------------------------------------------

def ab_posteriors(pa, pb, name=None):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    bins = np.linspace(min(pa.min(), pb.min()), max(pa.max(), pb.max()), 80)
    axes[0].hist(pa, bins, alpha=0.6, color=GREY, label="A", density=True)
    axes[0].hist(pb, bins, alpha=0.6, color=BLUE, label="B", density=True)
    axes[0].set(xlabel="conversion rate", title="Posterior of each arm")
    axes[0].legend()
    lift = pb / pa - 1
    axes[1].hist(lift, 80, color=BLUE, alpha=0.7, density=True)
    axes[1].axvline(0, color=RED, lw=1)
    axes[1].set(xlabel="relative lift of B over A", title=f"P(B > A) = {np.mean(pb > pa):.2f}")
    return save(fig, name)


def peeking_curves(curves, name=None):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for (label, c), col in zip(curves.items(), (RED, ORANGE, BLUE, GREEN)):
        ax.plot(np.arange(1, len(c) + 1), c, color=col, label=label)
    ax.axhline(0.05, color=GREY, ls=":", lw=1)
    ax.set(xlabel="day of experiment (one look per day)", ylabel="share of experiments that shipped B")
    ax.legend()
    return save(fig, name)


# --- response rates ------------------------------------------------------------------------

def rates_shrinkage(tab, name=None):
    tab = tab.sort_values("applied")
    y = np.arange(len(tab))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hlines(y, tab["ci90_lo"], tab["ci90_hi"], color=BLUE, lw=1.5)
    ax.plot(tab["raw_rate"], y, "x", color=GREY, label="raw rate")
    ax.plot(tab["post_mean"], y, "o", color=BLUE, ms=4, label="posterior mean (90% interval)")
    if "true_rate" in tab:
        ax.plot(tab["true_rate"], y, "|", color=RED, ms=12, mew=2, label="true rate")
    ax.set_yticks(y, [f"{g} (n={n})" for g, n in zip(tab["group"], tab["applied"])], fontsize=8)
    ax.set_xlabel("response rate")
    ax.legend(fontsize=8)
    return save(fig, name)


# --- edge ----------------------------------------------------------------------------------

def winners_curse(raw_sharpe, post_draws, true_sharpe, name=None):
    order = np.argsort(raw_sharpe)
    y = np.arange(len(order))
    lo, hi = core.interval(post_draws[:, order])
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(raw_sharpe[order], y, "x", color=GREY, label="in-sample Sharpe")
    ax.hlines(y, lo, hi, color=BLUE, lw=1.5)
    ax.plot(np.median(post_draws[:, order], 0), y, "o", color=BLUE, ms=4, label="posterior Sharpe (90%)")
    ax.plot(true_sharpe[order], y, "|", color=RED, ms=12, mew=2, label="true Sharpe")
    ax.axvline(0, color=GREY, lw=0.8)
    ax.set(xlabel="annualised Sharpe ratio", ylabel="strategy (sorted by in-sample Sharpe)")
    ax.set_yticks([])
    ax.legend(fontsize=8)
    return save(fig, name)


# --- MMM -----------------------------------------------------------------------------------

def roi_compare(channels, roi_a, roi_b, truth, label_a, label_b, name=None):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    y = np.arange(len(channels))
    for draws, off, col, lab in ((roi_a, -0.15, BLUE, label_a), (roi_b, 0.15, ORANGE, label_b)):
        lo, hi = core.interval(draws)
        ax.hlines(y + off, lo * 1000, hi * 1000, color=col, lw=2)
        ax.plot(np.median(draws, 0) * 1000, y + off, "o", color=col, label=lab)
    ax.plot(np.asarray(truth) * 1000, y, "|", color=RED, ms=16, mew=2.5, label="true ROI")
    ax.set_yticks(y, channels)
    ax.set_xlabel("ROI (sales units per $1k spend, ×1000)")
    ax.legend(fontsize=8)
    return save(fig, name)


def response_curves(channels, scale, beta, half_sat, observed_max, name=None):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for c, (ch, col) in enumerate(zip(channels, (BLUE, ORANGE, GREEN))):
        spend = np.linspace(0, 1.3 * observed_max[c], 100)
        x = spend / scale[c]
        draws = beta[:, c, None] * x / (x + half_sat[:, c, None])
        lo, hi = core.interval(draws)
        ax.fill_between(spend, lo, hi, color=col, alpha=0.2)
        ax.plot(spend, np.median(draws, 0), color=col, label=ch)
        ax.axvline(observed_max[c], color=col, ls=":", lw=1)
    ax.set(xlabel="steady weekly spend ($k)", ylabel="weekly sales lift (scaled)")
    ax.legend()
    return save(fig, name)


# --- wind ----------------------------------------------------------------------------------

def wind_forecast(train, test, draws, name=None, tail_days=200):
    fig, ax = plt.subplots(figsize=(10, 4))
    hist = train.iloc[-tail_days:]
    ax.plot(hist["date"] if "date" in hist else hist["day"], hist["gwh"], color=GREY, lw=1, label="training data")
    x = test["date"].iloc[1:] if "date" in test else test["day"].iloc[1:]
    lo80, hi80 = np.quantile(draws, [0.1, 0.9], 0)
    ax.fill_between(x, lo80, hi80, color=BLUE, alpha=0.25, label="80% predictive interval")
    ax.plot(x, np.median(draws, 0), color=BLUE, lw=1, label="predictive median")
    ax.plot(x, test["gwh"].iloc[1:], color="black", lw=1, label="actual (held out)")
    ax.set_ylabel("daily wind energy (GWh)")
    ax.legend(fontsize=8, ncol=2)
    return save(fig, name)


def cost_vs_quantile(draws_by_method, actual, cost_fn, best_q, name=None):
    qs = np.linspace(0.05, 0.6, 23)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for (label, d), col in zip(draws_by_method.items(), (BLUE, ORANGE, GREY)):
        cost = [cost_fn(np.quantile(d, q, 0), actual).mean() for q in qs]
        ax.plot(qs, cost, color=col, label=label)
    ax.axvline(best_q, color=RED, ls=":", lw=1, label=f"theory: q = {best_q:.2f}")
    ax.axvline(0.5, color=GREY, ls="--", lw=1, label="median (point forecast)")
    ax.set(xlabel="quantile of the forecast that is scheduled", ylabel="mean daily cost on held-out days")
    ax.legend(fontsize=8)
    return save(fig, name)
