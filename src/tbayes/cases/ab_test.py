"""Case 2: Bayesian A/B readout for a conversion metric (pairs with ab-lab, Trello #89).

Beta-binomial is conjugate, so no MCMC: Beta(a + conversions, b + non-conversions).
Reports what a stakeholder actually asks: P(B beats A), the expected loss of shipping
each arm, and how much the answer moves with the prior.

Honest caveat this case demonstrates (`peeking_sim`): "stop as soon as P(B>A) > 0.95",
checked daily, declares a winner far more often than 5% when there is no difference.
Bayesian updating is coherent under peeking, but a probability-threshold stopping rule
does not control the false-winner rate. An expected-loss threshold controls something
else: how much you lose when you are wrong.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .. import config

PRIORS = {"flat": (1, 1), "jeffreys": (0.5, 0.5), "skeptical_5pct": (5, 95)}


def posterior(n, conversions, prior=(1, 1)):
    a, b = prior
    return a + conversions, b + n - conversions


def summarize(n_a, c_a, n_b, c_b, prior=(1, 1), draws=200_000, seed=config.SEED):
    rng = np.random.default_rng(seed)
    pa = rng.beta(*posterior(n_a, c_a, prior), draws)
    pb = rng.beta(*posterior(n_b, c_b, prior), draws)
    lift = pb / pa - 1
    lo, hi = np.quantile(lift, [0.05, 0.95])
    return {"p_b_better": float(np.mean(pb > pa)),
            "expected_loss_ship_b": float(np.mean(np.maximum(pa - pb, 0))),
            "expected_loss_ship_a": float(np.mean(np.maximum(pb - pa, 0))),
            "lift_median": float(np.median(lift)), "lift_90ci": [float(lo), float(hi)]}


def z_test(n_a, c_a, n_b, c_b):
    """Two-sided pooled two-proportion z-test, for side-by-side comparison."""
    p = (c_a + c_b) / (n_a + n_b)
    se = np.sqrt(p * (1 - p) * (1 / n_a + 1 / n_b))
    z = (c_b / n_b - c_a / n_a) / se if se > 0 else 0.0
    return {"z": float(z), "p_value": float(2 * stats.norm.sf(abs(z)))}


def prior_sensitivity(n_a, c_a, n_b, c_b, priors=PRIORS):
    return pd.DataFrame({name: summarize(n_a, c_a, n_b, c_b, prior, draws=50_000)
                         for name, prior in priors.items()}).T


def peeking_sim(p_a=0.10, p_b=0.10, per_day=200, days=28, n_sims=500, threshold=0.95,
                loss_threshold=None, curve=False, seed=config.SEED):
    """Fraction of experiments that stop and ship B under daily peeking.

    With p_a == p_b this is the false-winner rate. Uses the normal approximation to the
    two Beta posteriors so thousands of looks stay fast. With curve=True, returns the
    cumulative share stopped by each day instead of the final share.
    """
    rng = np.random.default_rng(seed)
    ca = rng.binomial(per_day, p_a, (n_sims, days)).cumsum(1)
    cb = rng.binomial(per_day, p_b, (n_sims, days)).cumsum(1)
    n = per_day * np.arange(1, days + 1)
    aa, ba, ab, bb = 1 + ca, 1 + n - ca, 1 + cb, 1 + n - cb
    ma, mb = aa / (aa + ba), ab / (ab + bb)
    va = ma * (1 - ma) / (aa + ba + 1)
    vb = mb * (1 - mb) / (ab + bb + 1)
    d_mean, d_sd = mb - ma, np.sqrt(va + vb)
    if loss_threshold is None:
        stop = stats.norm.cdf(d_mean / d_sd) > threshold
    else:   # E[max(pA - pB, 0)] for a normal difference
        z = -d_mean / d_sd
        stop = d_sd * (stats.norm.pdf(z) + z * stats.norm.cdf(z)) < loss_threshold
        stop &= d_mean > 0
    if curve:
        return np.maximum.accumulate(stop, axis=1).mean(0)
    return float(np.mean(stop.any(1)))


def load_counts(path):
    """CSV with columns arm,n,conversions (two rows: A and B), e.g. exported from ab-lab."""
    df = pd.read_csv(path).set_index("arm")
    return int(df.loc["A", "n"]), int(df.loc["A", "conversions"]), int(df.loc["B", "n"]), int(df.loc["B", "conversions"])
