"""CLI: python -m tbayes <case> [--real ...]. Each run writes reports/<case>-<mode>.json."""
from __future__ import annotations

import argparse

import numpy as np

from . import config, core
from .cases import ab_test, edge, mmm, pricing, response_rates, wind


def _mcmc_kw(a):
    return dict(warmup=a.warmup, samples=a.samples, chains=a.chains)


def run_pricing(a):
    if a.real:
        df = pricing.load_retail()
        out = {}
        for pool in pricing.POOLING:
            m, prods = pricing.fit(df, pooling=pool, **_mcmc_kw(a))
            beta = np.asarray(m.get_samples()["beta"])
            lo, hi = core.interval(beta)
            out[pool] = {"diagnostics": core.diagnostics(m), "beta_mean": dict(zip(prods, beta.mean(0).round(3))),
                         "ci90_width_median": float(np.median(hi - lo)),
                         "p_elastic": dict(zip(prods, (beta < -1).mean(0).round(3)))}
        return "pricing-real", out
    out = {}
    for label, endog in (("exogenous", 0.0), ("endogenous", a.endogeneity)):
        df, truth = pricing.simulate(endogeneity=endog, mu=a.mu)
        for pool in pricing.POOLING:
            m, prods = pricing.fit(df, pooling=pool, **_mcmc_kw(a))
            out[f"{label}/{pool}"] = {"diagnostics": core.diagnostics(m),
                                      **pricing.recovery(df, truth, m, prods),
                                      **pricing.decision_regret(truth, m, prods)}
    return "pricing-sim", out


def run_ab(a):
    counts = ab_test.load_counts(a.counts) if a.counts else (5000, 500, 5000, 545)
    out = {"counts": counts, "bayes": ab_test.summarize(*counts), "frequentist": ab_test.z_test(*counts),
           "prior_sensitivity": ab_test.prior_sensitivity(*counts).to_dict("index"),
           # Share of experiments that stop and ship B under daily peeking, no true difference.
           # For the probability rule that's a false winner; for the loss rule shipping an
           # equal arm costs ~nothing, which is exactly what that rule is designed to allow.
           "peeking_ships_b_when_equal": {
               "p_threshold_0.95": ab_test.peeking_sim(),
               "expected_loss_0.001": ab_test.peeking_sim(loss_threshold=0.001)},
           "peeking_ships_b_10pct_lift": {
               "p_threshold_0.95": ab_test.peeking_sim(p_b=0.11),
               "expected_loss_0.001": ab_test.peeking_sim(p_b=0.11, loss_threshold=0.001)}}
    return f"ab-{'real' if a.counts else 'sim'}", out


def run_rates(a):
    if a.real:
        df = response_rates.load_private(a.csv)
        m = response_rates.fit(df, **_mcmc_kw(a))
        tab = response_rates.table(df, m)
        print(tab.round(3).to_string(index=False))
        # Private: print only, never written to reports/.
        return None, {"allocation_next_10": dict(zip(df["group"], response_rates.allocate(m).tolist()))}
    df, theta = response_rates.simulate()
    m = response_rates.fit(df, **_mcmc_kw(a))
    tab = response_rates.table(df, m).assign(true_rate=theta)
    print(tab.round(3).to_string(index=False))
    return "rates-sim", {"diagnostics": core.diagnostics(m), **response_rates.shrinkage_gain(df, theta, m),
                         "allocation_next_10": response_rates.allocate(m).tolist()}


def run_edge(a):
    if a.real:
        r, names = edge.load_private(a.csv)
        m = edge.fit(r, **_mcmc_kw(a))
        print({"diagnostics": core.diagnostics(m), **edge.winner_report(r, m), "names": names})
        return None, {}   # private: never written to reports/
    out = {}
    for label, edges in (("no_edge", None), ("two_real_edges", [0.0] * 18 + [0.0008, 0.0008])):
        r, mu = edge.simulate(edges=edges)
        for pool in ("none", "partial"):
            m = edge.fit(r, pooling=pool, **_mcmc_kw(a))
            out[f"{label}/{pool}"] = {"diagnostics": core.diagnostics(m), **edge.winner_report(r, m, mu)}
    return "edge-sim", out


def run_mmm(a):
    if a.csv:
        df = mmm.load_csv(a.csv)
        m, scale = mmm.fit(df, **_mcmc_kw(a))
        r = mmm.roi(df, m)
        return "mmm-real", {"diagnostics": core.diagnostics(m), "roi_mean": r.mean(0).tolist(),
                            "roi_90ci": core.interval(r).T.tolist(), "reallocation": mmm.reallocate(df, m, scale)}
    df, truth = mmm.simulate()
    out = {}
    for ctrl in (True, False):
        m, scale = mmm.fit(df, controls=ctrl, **_mcmc_kw(a))
        out["with_season_controls" if ctrl else "no_season_controls"] = {
            "diagnostics": core.diagnostics(m), **mmm.recovery(df, truth, m),
            "reallocation": mmm.reallocate(df, m, scale)}
    return "mmm-sim", out


def run_wind(a):
    if a.fetch:
        wind.fetch()
    if a.real:
        df = wind.load_daily(a.ba)
        label = f"wind-{a.ba.lower()}"
        truth = None
    else:
        df, truth = wind.simulate()
        label = "wind-sim"
    train, test = wind.split(df)
    m = wind.fit(train, **_mcmc_kw(a))
    s = m.get_samples()
    draws, actual = wind.predictive(m, test)
    out = {"days_train": len(train), "days_test": len(test) - 1,
           "test_window": [str(test["date"].iloc[1]), str(test["date"].iloc[-1])] if "date" in test else None,
           "diagnostics": core.diagnostics(m),
           "posterior": {k: [float(np.mean(s[k])), *core.interval(np.asarray(s[k])).tolist()]
                         for k in ("phi", "sigma", "nu", "tau", "delta")},
           "evaluation": wind.evaluate({"bayes": draws, **wind.baselines(train, test)}, actual)}
    if truth:
        out["truth"] = {k: v for k, v in truth.items() if k != "m"}
    return label, out


def main(argv=None):
    p = argparse.ArgumentParser(prog="tbayes")
    p.add_argument("--warmup", type=int, default=config.WARMUP)
    p.add_argument("--samples", type=int, default=config.SAMPLES)
    p.add_argument("--chains", type=int, default=config.CHAINS)
    sub = p.add_subparsers(dest="case", required=True)
    s = sub.add_parser("pricing", help="hierarchical elasticity + expected-margin pricing")
    s.add_argument("--real", action="store_true", help="Suddharshan retail panel instead of simulation")
    s.add_argument("--endogeneity", type=float, default=1.0)
    s.add_argument("--mu", type=float, default=-2.0, help="simulated global elasticity")
    s = sub.add_parser("ab", help="Bayesian A/B readout")
    s.add_argument("--counts", help="CSV arm,n,conversions")
    for name, h in (("rates", "job-search response rates"), ("edge", "strategy edge credibility")):
        s = sub.add_parser(name, help=h)
        s.add_argument("--real", action="store_true", help="read data/private/ (printed, never saved)")
        s.add_argument("--csv")
    s = sub.add_parser("mmm", help="Bayesian marketing mix model + budget reallocation")
    s.add_argument("--csv", help="own weekly data: week,sales,spend_tv,spend_search,spend_social")
    s = sub.add_parser("wind", help="ERCOT next-day wind forecast + scheduling decision")
    s.add_argument("--real", action="store_true", help="EIA-930 data instead of simulation")
    s.add_argument("--fetch", action="store_true", help="download the EIA-930 six-month files first")
    s.add_argument("--ba", default="ERCO", help="balancing authority code (ERCO, SWPP, MISO, CISO...)")
    a = p.parse_args(argv)

    name, out = {"pricing": run_pricing, "ab": run_ab, "rates": run_rates, "edge": run_edge,
                 "mmm": run_mmm, "wind": run_wind}[a.case](a)
    if name:
        print(f"wrote {core.write_report(name, out)}")
    elif out:
        print(out)


if __name__ == "__main__":
    main()
