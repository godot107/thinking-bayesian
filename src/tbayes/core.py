"""Shared machinery: fit with NUTS, gate on diagnostics, decide by expected utility."""
from __future__ import annotations

import json

import jax
import numpy as np
from numpyro.diagnostics import summary
from numpyro.infer import MCMC, NUTS

from . import config


def fit(model, *, seed=config.SEED, warmup=config.WARMUP, samples=config.SAMPLES,
        chains=config.CHAINS, target_accept=config.TARGET_ACCEPT, **data):
    """Run NUTS and return the MCMC object (samples via .get_samples())."""
    mcmc = MCMC(NUTS(model, target_accept_prob=target_accept), num_warmup=warmup,
                num_samples=samples, num_chains=chains,
                chain_method="parallel" if chains <= jax.local_device_count() else "sequential",
                progress_bar=False)
    mcmc.run(jax.random.PRNGKey(seed), extra_fields=("diverging",), **data)
    return mcmc


def diagnostics(mcmc, max_rhat=config.MAX_RHAT, min_ess=config.MIN_ESS):
    """Worst-case R-hat and bulk ESS over every sampled site, plus the divergence count."""
    s = summary(mcmc.get_samples(group_by_chain=True))
    rhat = max(float(np.nanmax(v["r_hat"])) for v in s.values())
    ess = min(float(np.nanmin(v["n_eff"])) for v in s.values())
    div = int(np.sum(mcmc.get_extra_fields()["diverging"]))
    return {"max_rhat": round(rhat, 4), "min_ess": round(ess, 1), "divergences": div,
            "ok": bool(rhat <= max_rhat and ess >= min_ess and div == 0)}


def interval(draws, prob=0.9, axis=0):
    """Central credible interval."""
    lo = (1 - prob) / 2
    return np.quantile(draws, [lo, 1 - lo], axis=axis)


def coverage(draws, truth, prob=0.9):
    """Share of true values inside their central interval (well calibrated ~= prob)."""
    lo, hi = interval(np.asarray(draws), prob)
    truth = np.asarray(truth)
    return float(np.mean((truth >= lo) & (truth <= hi)))


def decide(actions, utility):
    """Bayes decision: pick the action with the highest posterior expected utility.

    `utility(action)` returns one utility per posterior draw. Averaging utility over draws,
    rather than plugging in a point estimate, is the whole point (McElreath §3.2 on loss).
    """
    actions = np.asarray(actions)
    eu = np.array([float(np.mean(utility(a))) for a in actions])
    return eu, actions[int(np.argmax(eu))]


def write_report(name, payload):
    config.REPORTS.mkdir(parents=True, exist_ok=True)
    path = config.REPORTS / f"{name}.json"
    path.write_text(json.dumps(payload, indent=2, default=float))
    return path
