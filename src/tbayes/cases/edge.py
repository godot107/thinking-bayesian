"""Case 4: is a trading strategy's edge real, given a short paper-trading record?

Twenty strategies run for 120 days. Pick the best in-sample Sharpe and it looks great,
even when no strategy has an edge: that's selection on noise (the winner's curse). A
hierarchical model pools strategy means toward a common mean, so the "winner" shrinks
unless the evidence is strong, and P(mu > 0) is an honest go/no-go number.

Likelihood is Student-t because daily returns have fat tails (Martin et al. ch.4 robust
regression). Real return series stay private (data/private/, gitignored); never publish
the crypto bot's settings or edge.
"""
from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pandas as pd
import numpyro
import numpyro.distributions as dist

from .. import config, core

ANNUAL = 252


def simulate(n_strat=20, n_days=120, vol=0.01, edges=None, df_t=4, seed=config.SEED):
    """Daily returns; by default every strategy has zero true edge."""
    rng = np.random.default_rng(seed)
    mu = np.zeros(n_strat) if edges is None else np.asarray(edges, float)
    scale = vol / np.sqrt(df_t / (df_t - 2))   # Student-t with sd = vol
    r = mu[:, None] + scale * rng.standard_t(df_t, (n_strat, n_days))
    return r, mu


def sharpe(r):
    return r.mean(-1) / r.std(-1, ddof=1) * np.sqrt(ANNUAL)


def model(r, pooling="partial"):
    n_strat = r.shape[0]
    nu = numpyro.sample("nu", dist.Gamma(2.0, 0.1))           # tail weight, shared
    with numpyro.plate("strategies", n_strat):
        sigma = numpyro.sample("sigma", dist.HalfNormal(0.03))
    if pooling == "partial":
        m = numpyro.sample("m", dist.Normal(0.0, 0.001))      # common daily edge, ~±25%/yr
        tau = numpyro.sample("tau", dist.HalfNormal(0.0005))
        with numpyro.plate("strategies", n_strat):
            z = numpyro.sample("z", dist.Normal(0.0, 1.0))
        mu = numpyro.deterministic("mu", m + tau * z)
    else:
        with numpyro.plate("strategies", n_strat):
            mu = numpyro.sample("mu", dist.Normal(0.0, 0.002))
    # Student-t scale is not the sd: sd = sigma * sqrt(nu / (nu - 2)), infinite for nu <= 2.
    sd = jnp.where(nu > 2, sigma * jnp.sqrt(nu / jnp.maximum(nu - 2, 1e-6)), jnp.inf)
    numpyro.deterministic("sharpe", mu / sd * np.sqrt(ANNUAL))
    numpyro.sample("r", dist.StudentT(nu, mu[:, None], sigma[:, None]), obs=r)


def fit(r, pooling="partial", **mcmc_kw):
    return core.fit(model, r=r, pooling=pooling, **mcmc_kw)


def winner_report(r, mcmc, mu_true=None):
    """The in-sample best strategy: raw Sharpe vs posterior Sharpe and P(edge > 0)."""
    s = mcmc.get_samples()
    raw = sharpe(r)
    w = int(raw.argmax())
    out = {"winner": w, "raw_sharpe": float(raw[w]),
           "posterior_sharpe_median": float(np.median(np.asarray(s["sharpe"])[:, w])),
           "p_edge_positive": float(np.mean(np.asarray(s["mu"])[:, w] > 0))}
    if mu_true is not None:
        out["true_sharpe"] = float(mu_true[w] / r[w].std(ddof=1) * np.sqrt(ANNUAL))
    return out


def load_private(path=None):
    """CSV with columns date,strategy,return (daily simple returns) -> strategies x days."""
    path = path or config.PRIVATE / "strategy_returns.csv"
    wide = pd.read_csv(path).pivot(index="strategy", columns="date", values="return").dropna(axis=1)
    return wide.to_numpy(), list(wide.index)
