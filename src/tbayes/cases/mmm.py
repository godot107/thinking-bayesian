"""Case 5: Bayesian marketing mix model (MMM).

Real-world question: "We spend on TV, search and social. What does each channel return, and
how should next quarter's budget be split?"

Weekly sales = baseline (intercept + trend + annual seasonality)
             + sum over channels of beta_c * saturation(adstock_c(spend_c)) + noise
  * adstock: geometric carry-over, the effect of this week's spend spreads into later weeks
    (decay_c ~ Beta). Normalised weights, so a steady spend level maps to itself.
  * saturation: x / (x + K_c), diminishing returns as spend grows.

Why Bayes: ten-ish parameters per channel from ~150 weekly points is weakly identified.
Priors (decay is between 0 and 1, effects are positive, saturation is near the observed
spend range) are what make it estimable, and the posterior says how unsure the ROI is.

Honest limits this case shows:
  * Marketers spend more in peak season. Leave seasonality out of the model and the
    season-planned channel soaks up the season's sales (`controls=False`).
  * MMM is observational. Industry practice calibrates it with lift experiments (geo tests),
    which would enter here as priors on beta. Real MMM data is proprietary; the public
    "demo" datasets (PyMC-Marketing, Robyn, Meridian) are simulated too.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist

from .. import config, core

L_MAX = 8                      # weeks of carry-over modelled
CHANNELS = ("tv", "search", "social")


def fourier(t, period=52.18, order=2):
    return np.column_stack([f(2 * np.pi * k * t / period) for k in range(1, order + 1) for f in (np.sin, np.cos)])


def adstock_np(x, decay, l_max=L_MAX):
    w = decay ** np.arange(l_max)
    w = w / w.sum()
    out = np.zeros_like(x, dtype=float)
    for lag in range(l_max):
        out[lag:] += w[lag] * x[: len(x) - lag]
    return out


def simulate(n_weeks=156, decay=(0.7, 0.2, 0.4), half_sat=(0.6, 0.4, 0.5), beta=(0.25, 0.15, 0.08),
             season_planning=(1.0, 0.0, 0.3), sigma=0.03, seed=config.SEED):
    """Weekly spend and sales with known channel effects (sales in scaled units, ~1).

    season_planning > 0 makes that channel's spend rise in peak season: the confounder.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(n_weeks)
    season = np.sin(2 * np.pi * t / 52.18)
    spend = {}
    for c, plan in zip(CHANNELS, season_planning):
        level = rng.uniform(20, 60)   # $k per week
        s = level * (1 + 0.35 * plan * season) * rng.lognormal(0, 0.25, n_weeks)
        s[rng.random(n_weeks) < 0.08] = 0          # dark weeks help identification
        spend[c] = s
    df = pd.DataFrame({"week": t, **{f"spend_{c}": v for c, v in spend.items()}})
    base = 1.0 + 0.001 * t + 0.15 * season
    contrib = {}
    for c, d, k, b in zip(CHANNELS, decay, half_sat, beta):
        x = adstock_np(spend[c] / spend[c].max(), d)
        contrib[c] = b * x / (x + k)
    df["sales"] = base + sum(contrib.values()) + sigma * rng.standard_normal(n_weeks)
    truth = pd.DataFrame({"channel": CHANNELS, "decay": decay, "half_sat": half_sat, "beta": beta,
                          "roi": [contrib[c].sum() / spend[c].sum() for c in CHANNELS]})
    return df, truth


def design(df, channels=CHANNELS):
    """Lagged, max-scaled spend (T, L, C) plus trend and Fourier controls."""
    scale = np.array([df[f"spend_{c}"].max() for c in channels])
    x = np.column_stack([df[f"spend_{c}"] for c in channels]) / scale
    lagged = np.zeros((len(df), L_MAX, len(channels)))
    for lag in range(L_MAX):
        lagged[lag:, lag, :] = x[: len(x) - lag]
    t = df["week"].to_numpy() - df["week"].min()
    return dict(x_lag=lagged, trend=t / len(t), season=fourier(t), y=df["sales"].to_numpy()), scale


def model(x_lag, trend, season, y=None, controls=True):
    n_ch = x_lag.shape[2]
    y_mean = 1.0 if y is None else float(np.mean(y))
    intercept = numpyro.sample("intercept", dist.Normal(y_mean, 0.5))
    mu = intercept
    if controls:
        mu = mu + numpyro.sample("trend", dist.Normal(0.0, 0.5)) * trend
        gamma = numpyro.sample("gamma", dist.Normal(0.0, 0.3).expand([season.shape[1]]).to_event(1))
        mu = mu + season @ gamma
    with numpyro.plate("channels", n_ch):
        decay = numpyro.sample("decay", dist.Beta(2.0, 2.0))
        half_sat = numpyro.sample("half_sat", dist.LogNormal(np.log(0.5), 0.5))
        beta = numpyro.sample("beta", dist.HalfNormal(0.3))
    w = decay[None, :] ** jnp.arange(x_lag.shape[1])[:, None]       # (L, C)
    w = w / w.sum(0)
    ad = jnp.einsum("tlc,lc->tc", x_lag, w)
    contrib = numpyro.deterministic("contrib", beta * ad / (ad + half_sat))
    sigma = numpyro.sample("sigma", dist.HalfNormal(0.2))
    numpyro.sample("y", dist.Normal(mu + contrib.sum(1), sigma), obs=y)


def fit(df, controls=True, **mcmc_kw):
    data, scale = design(df)
    return core.fit(model, controls=controls, **data, **mcmc_kw), scale


def roi(df, mcmc, channels=CHANNELS):
    """Posterior ROI per channel: modelled incremental sales over the period / spend."""
    contrib = np.asarray(mcmc.get_samples()["contrib"])              # (draws, T, C)
    spend = np.array([df[f"spend_{c}"].sum() for c in channels])
    return contrib.sum(1) / spend


def recovery(df, truth, mcmc):
    r = roi(df, mcmc)
    s = mcmc.get_samples()
    out = {"roi_true": truth["roi"].round(5).tolist(), "roi_mean": r.mean(0).round(5).tolist(),
           "roi_coverage@0.9": core.coverage(r, truth["roi"].to_numpy())}
    for p in ("decay", "beta"):
        out[f"{p}_mean"] = np.asarray(s[p]).mean(0).round(3).tolist()
        out[f"{p}_true"] = truth[p].tolist()
    return out


def response(spend, scale, beta, half_sat):
    """Steady-state weekly sales lift for weekly spend per channel; vectorised over draws."""
    x = np.asarray(spend) / scale
    return (beta * x / (x + half_sat)).sum(-1)


def reallocate(df, mcmc, scale, step=0.05, channels=CHANNELS):
    """Bayes decision: split the current average weekly budget to maximise expected lift.

    Each channel is kept inside the weekly spend range it was observed at, because the
    saturation curve is only trustworthy where there is data.
    """
    s = mcmc.get_samples()
    beta, half_sat = np.asarray(s["beta"]), np.asarray(s["half_sat"])
    spend = df[[f"spend_{c}" for c in channels]]
    current = spend.mean().to_numpy()
    budget = current.sum()
    lo, hi = spend.quantile(0.05).to_numpy(), spend.quantile(0.95).to_numpy()
    shares = [np.array(w) for w in itertools.product(np.arange(0, 1 + 1e-9, step), repeat=len(channels) - 1)
              if sum(w) <= 1 + 1e-9]
    cands = [budget * np.append(w, 1 - w.sum()) for w in shares]
    cands = [c for c in cands if np.all(c >= lo) and np.all(c <= hi)]
    base = response(current, scale, beta, half_sat)
    eu, best = core.decide(np.array(cands), lambda a: response(a, scale, beta, half_sat) - base)
    gain = response(best, scale, beta, half_sat) - base
    return {"current": dict(zip(channels, current.round(1))), "proposed": dict(zip(channels, best.round(1))),
            "expected_weekly_lift": float(gain.mean()), "p_better_than_current": float(np.mean(gain > 0)),
            "lift_90ci": core.interval(gain).tolist()}


def load_csv(path):
    """Own data: columns week (int), sales, spend_tv, spend_search, spend_social."""
    return pd.read_csv(path)
