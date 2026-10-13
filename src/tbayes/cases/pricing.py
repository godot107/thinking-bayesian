"""Case 1: hierarchical price elasticity, then price by expected margin.

Model (log-log demand, product and time effects, as in retail-pricing's FE model):
    log q_it = alpha_i + gamma_t + beta_i * (log p_it - mean_i log p) + e_it
with beta_i partially pooled toward its category mean, and categories toward a global mean.

What Bayes adds here:
  * Products with few months or little price variation borrow strength from their category
    (shrinkage, McElreath ch.13) instead of getting a wild per-product estimate.
  * The pricing decision averages margin over the posterior. The plug-in formula
    p* = c * beta / (beta + 1) explodes as beta -> -1, so a noisy point estimate can pick
    an absurd price; the expected-margin choice hedges.

What it does NOT fix: price endogeneity. A prior is not an instrument. `simulate(endogeneity>0)`
shows the bias survives the hierarchy; the causal fix (IV, FE) lives in retail-pricing.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist

from .. import config, core

POOLING = ("complete", "none", "partial")


def simulate(n_cat=5, per_cat=8, n_t=24, mu=-2.0, tau_cat=0.5, tau_prod=0.4,
             price_sd=0.12, sigma=0.3, endogeneity=0.0, seed=config.SEED):
    """Product x period panel with known elasticities. Products get 3..n_t observations.

    endogeneity > 0 makes the seller raise prices when the demand shock is high, which
    biases every elasticity estimate toward zero (too inelastic) unless instrumented.
    """
    rng = np.random.default_rng(seed)
    mu_c = mu + tau_cat * rng.standard_normal(n_cat)
    cat_of = np.repeat(np.arange(n_cat), per_cat)
    n_prod = len(cat_of)
    beta = mu_c[cat_of] + tau_prod * rng.standard_normal(n_prod)
    alpha = rng.normal(3.0, 0.7, n_prod)
    gamma = 0.2 * np.sin(2 * np.pi * np.arange(n_t) / 12)
    base_p = rng.lognormal(3.5, 0.6, n_prod)

    rows = []
    for i in range(n_prod):
        n_obs = int(rng.integers(3, n_t + 1))
        ts = np.sort(rng.choice(n_t, n_obs, replace=False))
        shock = sigma * rng.standard_normal(n_obs)
        log_p = np.log(base_p[i]) + price_sd * rng.standard_normal(n_obs) + endogeneity * shock
        x = log_p - np.log(base_p[i])
        log_q = alpha[i] + gamma[ts] + beta[i] * x + shock
        rows.append(pd.DataFrame({"product_id": f"p{i:03d}", "category": f"c{cat_of[i]}",
                                  "t": ts, "log_p": log_p, "log_q": log_q}))
    df = pd.concat(rows, ignore_index=True)
    truth = pd.DataFrame({"product_id": [f"p{i:03d}" for i in range(n_prod)],
                          "beta": beta, "alpha": alpha, "base_price": base_p})
    return df, truth


def load_retail():
    """The Suddharshan retail panel in the same columns as `simulate`."""
    path = next((p for p in config.RETAIL_CSV_CANDIDATES if p.exists()), None)
    if path is None:
        raise SystemExit("retail_price.csv not found. Fetch it with:\n  kaggle datasets download "
                         "-d suddharshan/retail-price-optimization -p data/raw --unzip")
    raw = pd.read_csv(path)
    period = raw["year"] * 12 + raw["month"]   # integer month; avoids pandas 3 to_datetime
    return pd.DataFrame({"product_id": raw["product_id"], "category": raw["product_category_name"],
                         "t": period - period.min(), "log_p": np.log(raw["unit_price"]),
                         "log_q": np.log(raw["qty"])})


def encode(df):
    """Integer indices + within-product demeaned log price (the identifying variation)."""
    prods = pd.Index(sorted(df["product_id"].unique()))
    cats = pd.Index(sorted(df["category"].unique()))
    prod = prods.get_indexer(df["product_id"])
    cat_of_prod = cats.get_indexer(df.groupby("product_id")["category"].first().reindex(prods))
    t_codes, t_index = pd.factorize(df["t"], sort=True)
    x = (df["log_p"] - df.groupby("product_id")["log_p"].transform("mean")).to_numpy()
    data = dict(prod=prod, cat_of_prod=cat_of_prod, t=t_codes, x=x,
                log_q=df["log_q"].to_numpy(), n_t=len(t_index))
    return data, prods, cats


def model(prod, cat_of_prod, t, x, n_t, log_q=None, pooling="partial"):
    n_prod, n_cat = len(cat_of_prod), int(cat_of_prod.max()) + 1
    sigma = numpyro.sample("sigma", dist.HalfNormal(1.0))
    with numpyro.plate("products", n_prod):
        alpha = numpyro.sample("alpha", dist.Normal(3.0, 2.0))
    with numpyro.plate("periods", n_t):
        g_raw = numpyro.sample("g_raw", dist.Normal(0.0, 0.5))
    gamma = g_raw - g_raw.mean()   # sum-to-zero so alpha stays the product level

    # Weakly informative: elasticities are negative-ish, rarely beyond -6.
    if pooling == "complete":
        beta = jnp.full(n_prod, numpyro.sample("mu", dist.Normal(-1.0, 1.5)))
    elif pooling == "none":
        with numpyro.plate("products", n_prod):
            beta = numpyro.sample("beta", dist.Normal(-1.0, 1.5))
    else:   # non-centred two-level hierarchy (avoids funnel divergences, McElreath §13.4)
        mu = numpyro.sample("mu", dist.Normal(-1.0, 1.5))
        tau_cat = numpyro.sample("tau_cat", dist.HalfNormal(0.7))
        tau_prod = numpyro.sample("tau_prod", dist.HalfNormal(0.7))
        with numpyro.plate("categories", n_cat):
            z_c = numpyro.sample("z_c", dist.Normal(0.0, 1.0))
        with numpyro.plate("products", n_prod):
            z_i = numpyro.sample("z_i", dist.Normal(0.0, 1.0))
        mu_c = mu + tau_cat * z_c
        beta = numpyro.deterministic("beta", mu_c[cat_of_prod] + tau_prod * z_i)
    if pooling == "complete":
        numpyro.deterministic("beta", beta)

    with numpyro.plate("obs", len(x)):
        numpyro.sample("log_q", dist.Normal(alpha[prod] + gamma[t] + beta[prod] * x, sigma), obs=log_q)


def fit(df, pooling="partial", **mcmc_kw):
    data, prods, cats = encode(df)
    mcmc = core.fit(model, pooling=pooling, **data, **mcmc_kw)
    return mcmc, prods


def recovery(df, truth, mcmc, prods, prob=0.9):
    """Error and calibration of per-product elasticities against the simulated truth."""
    beta = np.asarray(mcmc.get_samples()["beta"])
    true = truth.set_index("product_id").reindex(prods)["beta"].to_numpy()
    n_obs = df.groupby("product_id").size().reindex(prods).to_numpy()
    err = beta.mean(0) - true
    small = n_obs <= np.median(n_obs)
    return {"rmse": float(np.sqrt(np.mean(err ** 2))),
            "rmse_small_n": float(np.sqrt(np.mean(err[small] ** 2))),
            "rmse_large_n": float(np.sqrt(np.mean(err[~small] ** 2))),
            "mean_bias": float(err.mean()),
            f"coverage@{prob}": core.coverage(beta, true, prob)}


def price_grid(p0, lo=0.7, hi=1.5, n=81):
    """Candidate prices around the reference price. Kept near the observed range on purpose:
    the log-log curve is only trusted where the data lives."""
    return p0 * np.linspace(lo, hi, n)


def margin(p, p0, cost, beta, q0=1.0):
    """(p - c) * q0 * (p/p0)^beta, vectorised over beta draws."""
    return (p - cost) * q0 * (p / p0) ** np.asarray(beta)


def plugin_price(p0, cost, beta_hat, grid):
    """Point-estimate pricing: maximise margin at beta_hat (closed form clipped to the grid)."""
    _, best = core.decide(grid, lambda p: margin(p, p0, cost, beta_hat))
    return float(best)


def bayes_price(p0, cost, beta_draws, grid):
    _, best = core.decide(grid, lambda p: margin(p, p0, cost, beta_draws))
    return float(best)


def decision_regret(truth, mcmc, prods, cost_frac=config.COST_FRAC):
    """Simulation only: true margin lost vs the true optimum, plug-in vs Bayes decision."""
    beta = np.asarray(mcmc.get_samples()["beta"])
    t = truth.set_index("product_id").reindex(prods)
    out = {"plugin": [], "bayes": []}
    for i, (p0, b_true) in enumerate(zip(t["base_price"], t["beta"])):
        cost, grid = cost_frac * p0, price_grid(p0)
        best_true = margin(grid, p0, cost, b_true).max()
        for name, p in (("plugin", plugin_price(p0, cost, beta[:, i].mean(), grid)),
                        ("bayes", bayes_price(p0, cost, beta[:, i], grid))):
            out[name].append(1 - margin(p, p0, cost, b_true) / best_true)
    return {f"mean_regret_{k}": float(np.mean(v)) for k, v in out.items()} | {
        f"p90_regret_{k}": float(np.quantile(v, 0.9)) for k, v in out.items()}
