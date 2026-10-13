"""Case 3: which job-search channels and role types actually get responses?

Each group (e.g. "referral / analytics", "cold apply / data science") has applications and
responses. Raw rates from 4 applications are noise; a hierarchical logit-normal model
shrinks small groups toward the overall rate (McElreath ch.13, the reed-frog tanks).
The decision is where to send the next batch of applications: Thompson sampling
allocates in proportion to the posterior probability that each group is the best.

Real data is personal: put it in data/private/applications.csv (group,applied,responses).
It is gitignored. Only simulated results are published.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import numpyro
import numpyro.distributions as dist
from jax.nn import sigmoid

from .. import config, core


def simulate(n_groups=10, mu=-2.2, sigma=0.6, seed=config.SEED):
    """Groups with very unequal volume, the realistic case (a few channels dominate)."""
    rng = np.random.default_rng(seed)
    theta = 1 / (1 + np.exp(-(mu + sigma * rng.standard_normal(n_groups))))
    applied = rng.choice([3, 5, 8, 12, 20, 40, 80], n_groups)
    responses = rng.binomial(applied, theta)
    df = pd.DataFrame({"group": [f"g{i:02d}" for i in range(n_groups)],
                       "applied": applied, "responses": responses})
    return df, theta


def model(applied, responses=None):
    mu = numpyro.sample("mu", dist.Normal(-2.0, 1.5))       # ~12% response rate a priori
    sigma = numpyro.sample("sigma", dist.HalfNormal(1.0))
    with numpyro.plate("groups", len(applied)):
        z = numpyro.sample("z", dist.Normal(0.0, 1.0))
        theta = numpyro.deterministic("theta", sigmoid(mu + sigma * z))
        numpyro.sample("responses", dist.Binomial(applied, theta), obs=responses)


def fit(df, **mcmc_kw):
    return core.fit(model, applied=df["applied"].to_numpy(), responses=df["responses"].to_numpy(), **mcmc_kw)


def table(df, mcmc):
    theta = np.asarray(mcmc.get_samples()["theta"])
    lo, hi = core.interval(theta)
    best = np.bincount(theta.argmax(1), minlength=theta.shape[1]) / len(theta)
    return df.assign(raw_rate=df["responses"] / df["applied"], post_mean=theta.mean(0),
                     ci90_lo=lo, ci90_hi=hi, p_best=best)


def allocate(mcmc, n_next=10, seed=config.SEED):
    """Thompson sampling: one posterior draw per application, send it to that draw's argmax."""
    theta = np.asarray(mcmc.get_samples()["theta"])
    rng = np.random.default_rng(seed)
    picks = theta[rng.integers(len(theta), size=n_next)].argmax(1)
    return np.bincount(picks, minlength=theta.shape[1])


def shrinkage_gain(df, theta_true, mcmc):
    """Simulation only: squared error of raw rates vs posterior means against the truth."""
    raw = df["responses"] / df["applied"]
    post = np.asarray(mcmc.get_samples()["theta"]).mean(0)
    return {"mse_raw": float(np.mean((raw - theta_true) ** 2)),
            "mse_posterior": float(np.mean((post - theta_true) ** 2))}


def load_private(path=None):
    path = path or config.PRIVATE / "applications.csv"
    return pd.read_csv(path)[["group", "applied", "responses"]]
