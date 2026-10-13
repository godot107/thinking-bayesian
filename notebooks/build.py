"""Build the case notebooks from source so they stay in sync with src/, then execute them.

    python notebooks/build.py            # write + execute all
    python notebooks/build.py pricing    # one notebook

Logic lives in src/tbayes; notebooks only call it, show results and tell the story.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent

SETUP = """import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import tbayes                      # sets 4 host devices before JAX starts
import numpy as np, pandas as pd
from tbayes import config, core, plots
pd.set_option("display.precision", 3)
%matplotlib inline"""


def md(s):
    return nbf.v4.new_markdown_cell(s.strip())


def code(s):
    return nbf.v4.new_code_cell(s.strip())


NOTEBOOKS = {}

NOTEBOOKS["01_pricing"] = [
    md("""
# 1. How price-sensitive is each product, and what should it cost?

**Business question.** A retailer sells 52 products in 9 categories. Some have two years of
sales at several prices; others have a handful of months at one price. For each product: how
much does demand drop when price rises (the *elasticity*), and which price maximises margin?

**Why Bayes.** A product with four months of data can't pin down its own elasticity. *Partial
pooling* lets it borrow from its category, and the category from the store
(McElreath, *Statistical Rethinking* ch.13). The price is then chosen by averaging margin over
everything the elasticity could be, not by plugging in one number.

**Model.** `log q = alpha_product + gamma_month + beta_product * (log p - product mean log p) + noise`,
with `beta_product ~ Normal(mu_category, tau_product)` and `mu_category ~ Normal(mu, tau_category)`.
"""),
    code(SETUP + "\nfrom tbayes.cases import pricing"),
    md("""
## Step 1: simulate a store where the truth is known
40 products in 5 categories, each with between 3 and 24 months of data. Before trusting the
model on real data, check that it recovers elasticities we chose ourselves.
"""),
    code("""df, truth = pricing.simulate()
n_obs = df.groupby("product_id").size()
print(f"{len(df)} product-months, {df.product_id.nunique()} products, months per product: "
      f"min {n_obs.min()}, median {int(n_obs.median())}, max {n_obs.max()}")
truth.head()"""),
    code("""fits = {}
for pool in pricing.POOLING:
    m, prods = pricing.fit(df, pooling=pool)
    fits[pool] = m
    print(f"{pool:9s}", core.diagnostics(m))
pd.DataFrame({pool: pricing.recovery(df, truth, m, prods) for pool, m in fits.items()}).T"""),
    md("""
**Reading the table.**
- *Complete pooling* (one elasticity for every product) has tiny intervals that almost never
  contain the truth: confident and wrong.
- *No pooling* covers the truth but is noisy, worst on sparse products.
- *Partial pooling* roughly halves the error, and the gain is largest exactly where data are thin.
"""),
    code("""true = truth.set_index("product_id").reindex(prods)["beta"].to_numpy()
est = {p: np.asarray(fits[p].get_samples()["beta"]).mean(0) for p in ("none", "partial")}
plots.shrinkage_vs_truth(true, est["none"], est["partial"], n_obs.reindex(prods).to_numpy(),
                         name="pricing-shrinkage");"""),
    md("""
## Step 2: does pooling fix biased price data? No.
Real sellers raise prices when demand is already high, so price and the demand shock move
together (*endogeneity*). Simulate that and refit.
"""),
    code("""df_e, truth_e = pricing.simulate(endogeneity=1.0)
m_e, prods_e = pricing.fit(df_e, pooling="partial")
print(core.diagnostics(m_e))
pricing.recovery(df_e, truth_e, m_e, prods_e)"""),
    md("""
Every elasticity is now biased toward zero (`mean_bias` > 0: products look less price-sensitive
than they are) and the intervals stop covering the truth. **A prior is not an instrument.**
The causal fixes (fixed effects, instrumental variables) are in the companion retail-pricing
project. Bayes adds honest uncertainty *on top of* a sound identification strategy; it does not
replace one.
"""),
    md("""
## Step 3: price by expected margin
With constant elasticity the textbook price is `p* = c * beta / (beta + 1)`, which explodes as
`beta` approaches -1. Averaging margin over the posterior hedges against that.
"""),
    code("""regret = pd.DataFrame({pool: pricing.decision_regret(truth, m, prods) for pool, m in fits.items()}).T
regret"""),
    md("""
Regret is the share of the best achievable margin that each pricing rule leaves on the table
(using the true demand curve). The model matters far more than the decision rule here: partial
pooling cuts mean regret from 3–7% to under 1%. With partial pooling the expected-margin rule
trims the worst cases a little more (90th-percentile regret 2.3% → 1.9%). With no pooling it is
slightly *worse*: averaging over a badly calibrated posterior does not rescue a noisy model.
"""),
    md("## Step 4: the real retail panel"),
    code("""real = pricing.load_retail()
print(f"{len(real)} rows, {real.product_id.nunique()} products, {real.category.nunique()} categories")
real_fits = {}
for pool in ("complete", "none", "partial"):
    m, rprods = pricing.fit(real, pooling=pool)
    real_fits[pool] = m
    print(f"{pool:9s}", core.diagnostics(m))
print("pooled elasticity (complete):", float(np.asarray(real_fits["complete"].get_samples()["beta"])[:, 0].mean().round(2)))"""),
    code("""b_none = np.asarray(real_fits["none"].get_samples()["beta"])
b_part = np.asarray(real_fits["partial"].get_samples()["beta"])
plots.forest(list(rprods), b_none, b_part, "no pooling", "partial pooling",
             "price elasticity (90% interval)", name="pricing-real", ref=-1);"""),
    code("""p_elastic = pd.Series((b_part < -1).mean(0), index=rprods, name="P(elastic)")
print("products with P(elastic) between 0.3 and 0.7 (most valuable to price-test):",
      int(((p_elastic > 0.3) & (p_elastic < 0.7)).sum()), "of", len(p_elastic))
p_elastic.sort_values().describe()"""),
    md("""
**What the real data say.**
- The pooled elasticity (about -2.6) matches the fixed-effects estimate from retail-pricing (-2.69).
- Per product, the intervals are wide: most products' elasticity is not pinned down by this
  data. No pooling even produces positive elasticities (demand *rising* with price); partial
  pooling pulls them back toward their category.
- The useful output is not a price list, it is **where to experiment**: products whose
  probability of being elastic is near 50% are where a price test is worth the most.

**Limits.** No cost data (cost is assumed at 60% of median price); observational prices with no
instrument in this model; 676 rows.
"""),
    code("""rid = list(rprods).index(p_elastic.sort_values().index[len(p_elastic) // 2])
p0 = float(np.exp(real[real.product_id == rprods[rid]].log_p.median()))
plots.margin_curves(pricing.price_grid(p0), p0, 0.6 * p0, b_part[:, rid], pricing.margin,
                    name="pricing-margin");"""),
]

NOTEBOOKS["02_ab_test"] = [
    md("""
# 2. Did the new layout win? A Bayesian A/B readout

**Business question.** 5,000 visitors saw layout A and 5,000 saw layout B. A converted at
10.0%, B at 10.9%. Ship B?

**Why Bayes.** Stakeholders ask "how likely is B better, and how much do we lose if we're wrong?"
A p-value answers neither. With a Beta prior and binomial data the posterior is exact (no MCMC).
"""),
    code(SETUP + "\nfrom tbayes.cases import ab_test"),
    code("""counts = (5000, 500, 5000, 545)
print("Bayesian:   ", ab_test.summarize(*counts))
print("Frequentist:", ab_test.z_test(*counts))"""),
    md("""
The frequentist test says *not significant* (p = 0.14). The posterior says B is better with
probability ~0.93, shipping B risks an expected loss of 0.02 percentage points, and keeping A
risks 0.92. Same data, very different-sounding conclusions; the Bayesian one maps onto the
decision directly.
"""),
    code("""rng = np.random.default_rng(config.SEED)
pa = rng.beta(*ab_test.posterior(5000, 500), 200_000)
pb = rng.beta(*ab_test.posterior(5000, 545), 200_000)
plots.ab_posteriors(pa, pb, name="ab-posterior");"""),
    md("## Does the prior matter?"),
    code("ab_test.prior_sensitivity(*counts)"),
    md("""
With 5,000 visitors per arm, no: flat, Jeffreys and a skeptical prior centred on 5% all agree.
If the decision flipped between priors, the honest answer would be "not enough data yet".
"""),
    md("""
## The trap: peeking
Bayesian updating is coherent no matter when you look, which is often sold as "Bayesian tests
let you peek". Simulate 500 experiments where A and B are **identical**, look every day for 28
days, and stop the first time the rule fires.
"""),
    code("""curves = {
    "P(B>A) > 0.95, no true difference": ab_test.peeking_sim(curve=True),
    "expected loss < 0.1pp, no true difference": ab_test.peeking_sim(loss_threshold=0.001, curve=True),
    "P(B>A) > 0.95, B truly +10%": ab_test.peeking_sim(p_b=0.11, curve=True),
}
for k, v in curves.items():
    print(f"{k:45s} shipped B by day 28: {v[-1]:.0%}")
plots.peeking_curves(curves, name="ab-peeking");"""),
    md("""
- The probability rule ships an *identical* B in about a quarter of experiments, five times the
  nominal 5%. Peeking is not free for a probability threshold.
- The expected-loss rule ships B even more often, **by design**: when the arms are equal,
  shipping either costs nothing, so it stops early. It controls *how much you lose*, not *how
  often you call a winner*. Choose the rule that matches the business cost.

**Practice.** Pre-register the stopping rule, as ab-lab does, and report the Bayesian readout
alongside the frequentist one.
"""),
]

NOTEBOOKS["03_response_rates"] = [
    md("""
# 3. Which job-search channels actually get responses?

**Question.** Applications go out through different channels and role families. Referral +
analytics: 3 responses from 12. Cold apply + data science: 16 from 80. Where should the next ten
applications go?

**Why Bayes.** Raw rates from a handful of applications are mostly noise. A hierarchical
logit-normal model shrinks small groups toward the overall rate; then *Thompson sampling*
sends each application to the group that is best under one posterior draw, which keeps
exploring groups that might be good instead of over-trusting a lucky 1-for-2.

The real version reads `data/private/applications.csv` and never saves results; this notebook
uses simulated groups with known true rates.
"""),
    code(SETUP + "\nfrom tbayes.cases import response_rates as rr"),
    code("""df, theta = rr.simulate()
m = rr.fit(df)
print(core.diagnostics(m))
tab = rr.table(df, m).assign(true_rate=theta)
tab"""),
    code("""print(rr.shrinkage_gain(df, theta, m))
plots.rates_shrinkage(tab, name="rates-shrinkage");"""),
    md("""
Groups with 3–8 applications and zero responses get a raw rate of 0%; the model says "probably
around 10%, could be up to 20%". Squared error against the true rates drops by about 70%.
"""),
    code("""alloc = rr.allocate(m, n_next=10)
tab.assign(next_10=alloc)[["group", "applied", "responses", "post_mean", "p_best", "next_10"]]"""),
    md("""
Thompson sampling sends most of the next batch to the group most likely to be best, but not all
of it. Groups with wide intervals still get some traffic, which is how you find out.

**Limits.** "Response" lumps together recruiter screens and interviews; groups must be defined
before looking at the outcomes; seasonality in hiring is ignored.
"""),
]

NOTEBOOKS["04_edge"] = [
    md("""
# 4. Is that trading strategy's edge real?

**Question.** Twenty strategies paper-traded for 120 days. The best shows an annualised Sharpe
ratio above 2. Fund it?

**Why Bayes.** Picking the best of twenty noisy records selects for luck (the *winner's
curse*). A hierarchical model pools the strategies' mean returns toward a common mean, so a
standout only stays a standout if the evidence is strong. Daily returns have fat tails, so the
likelihood is Student-t (Martin, Kumar & Lao ch.4).

Real return series stay private; this notebook is simulated.
"""),
    code(SETUP + "\nfrom tbayes.cases import edge"),
    md("## Scenario A: no strategy has any edge"),
    code("""r, mu = edge.simulate()
raw = edge.sharpe(r)
fits = {pool: edge.fit(r, pooling=pool) for pool in ("none", "partial")}
for pool, m in fits.items():
    print(pool, core.diagnostics(m), edge.winner_report(r, m, mu))"""),
    code("""true_sharpe = mu / r.std(1, ddof=1) * np.sqrt(edge.ANNUAL)
plots.winners_curse(raw, np.asarray(fits["partial"].get_samples()["sharpe"]), true_sharpe,
                    name="edge-winners-curse");"""),
    md("""
The best in-sample Sharpe is about 2 with **zero** true edge. Fitted strategy by strategy, the
posterior even agrees (P(edge > 0) ≈ 0.97), because each record alone looks convincing. Pooled,
the winner shrinks to about 0.2 with P(edge > 0) ≈ 0.69: not fundable.
"""),
    md("## Scenario B: two strategies have a real edge (true Sharpe ≈ 0.9)"),
    code("""r2, mu2 = edge.simulate(edges=[0.0] * 18 + [0.0008, 0.0008])
for pool in ("none", "partial"):
    m = edge.fit(r2, pooling=pool)
    print(pool, core.diagnostics(m), edge.winner_report(r2, m, mu2))"""),
    md("""
**The honest cost.** With a normal hierarchy and a tight prior on the spread of edges, the real
winner is shrunk just as hard (to about 0.2) even though its true Sharpe is about 0.9. Normal
pooling assumes edges are similar; real edges are rare and sparse. A horseshoe prior, which
shrinks noise hard but lets genuine outliers through, is the next step (TODO).

**Practice.** Use P(edge > 0) as one pre-registered gate among several (out-of-sample period,
costs, capacity), never as a reason on its own.
"""),
]

NOTEBOOKS["05_marketing_mix"] = [
    md("""
# 5. What does each marketing channel return, and how should the budget move?

**Business question.** Weekly spend on TV, search and social, and weekly sales, for three years.
What is each channel's return on spend, and should next quarter's budget be re-split?

**Why Bayes.** A marketing mix model has a carry-over rate, a saturation point and an effect size
per channel, plus trend and seasonality, from ~150 weekly points. That is weakly identified;
priors (carry-over between 0 and 1, positive effects, saturation near observed spend) make it
estimable, and the posterior shows how uncertain each ROI really is.

**Model.** `sales = intercept + trend + seasonality + sum_c beta_c * adstock_c / (adstock_c + K_c) + noise`,
where adstock spreads each week's spend over the next 8 weeks with decay `d_c`.

Real MMM data is proprietary; the public demo sets (PyMC-Marketing, Robyn, Meridian) are also
simulated. Here TV spend is deliberately **planned around the peak season**, as it usually is.
"""),
    code(SETUP + "\nfrom tbayes.cases import mmm"),
    code("""df, truth = mmm.simulate()
print(df.describe().loc[["mean", "min", "max"]].round(1))
truth"""),
    code("""fits = {}
for ctrl in (True, False):
    m, scale = mmm.fit(df, controls=ctrl)
    fits[ctrl] = m
    print("season controls" if ctrl else "no controls    ", core.diagnostics(m))
pd.DataFrame({("with" if c else "without") + " season controls": mmm.recovery(df, truth, m)
              for c, m in fits.items()}).T[["roi_true", "roi_mean", "roi_coverage@0.9"]]"""),
    code("""plots.roi_compare(list(mmm.CHANNELS), mmm.roi(df, fits[True]), mmm.roi(df, fits[False]), truth["roi"],
                  "with season controls", "without season controls", name="mmm-roi");"""),
    md("""
Leave seasonality out and TV, whose spend rises with the season, gets credit for the season's
sales: its ROI comes out about 3.6 times too high, and the 90% interval misses the truth.
"""),
    md("## The budget decision"),
    code("""for ctrl, m in fits.items():
    _, scale = mmm.design(df)
    print("with controls:   " if ctrl else "without controls:", mmm.reallocate(df, m, scale))"""),
    md("""
- **With controls:** the best split is a small shift, with P(better than today) ≈ 0.56. The
  honest answer is "the data can't tell; run a lift test".
- **Without controls:** move about 74% more budget into TV, with P(better) ≈ 0.98. The posterior
  is *confidently wrong*, because the model's causal story is wrong.

**Lesson.** A posterior is only as good as the model of why spend varies. Industry practice
anchors channel effects with experiments (geo lift tests) entered as priors (TODO).
"""),
    code("""s = fits[True].get_samples()
_, scale = mmm.design(df)
observed = df[[f"spend_{c}" for c in mmm.CHANNELS]].quantile(0.95).to_numpy()
plots.response_curves(list(mmm.CHANNELS), scale, np.asarray(s["beta"]), np.asarray(s["half_sat"]),
                      observed, name="mmm-response");"""),
    md("""
Response curves with 90% bands; dotted lines mark the top of the observed weekly spend. Beyond
them the curve is extrapolation, which is why reallocation is restricted to the observed range.
"""),
]

NOTEBOOKS["06_wind"] = [
    md("""
# 6. How much of tomorrow's wind should the Texas grid count on?

**Business question.** Each day ERCOT (the Texas grid) and the generators that trade in it must
decide how much of tomorrow's wind energy to schedule. Too little wind is covered at scarcity
prices; too much is curtailed or sold cheap. Say a shortfall costs **4×** a surplus per GWh.

**Why Bayes.** The decision needs the *whole* forecast distribution, not a number. With
asymmetric costs, the cost-minimising schedule is the `c_over / (c_short + c_over)` = 20th
percentile of the predictive distribution (the newsvendor rule). A point forecast schedules
the median, which is the wrong quantile whenever costs are uneven.

**Data.** EIA-930 hourly grid data (public, no API key), ERCOT wind net generation summed to
daily GWh, January 2024 to October 2026.

**Model.** On log daily energy: month levels partially pooled toward an annual mean, a
capacity-growth trend, a day-to-day AR(1) term and Student-t noise.
"""),
    code(SETUP + "\nfrom tbayes.cases import wind"),
    md("## Step 1: check the model on simulated wind with known parameters"),
    code("""sim, truth = wind.simulate()
tr_s, te_s = wind.split(sim)
m_s = wind.fit(tr_s)
s = m_s.get_samples()
print(core.diagnostics(m_s))
pd.DataFrame({k: [truth[k], float(np.mean(s[k])), *core.interval(np.asarray(s[k]))]
              for k in ("phi", "sigma", "nu", "delta")}, index=["true", "posterior mean", "5%", "95%"]).T"""),
    md("## Step 2: the real ERCOT data"),
    code("""wind.fetch(refresh_latest=False)   # pinned: `python -m tbayes wind --real --fetch` refreshes
df = wind.load_daily("ERCO")
print(f"{len(df)} days, {df.date.min()} to {df.date.max()}, mean {df.gwh.mean():.0f} GWh/day")
df.groupby("month").gwh.mean().round(0).rename(index=lambda k: "JFMAMJJASOND"[k]).to_frame().T"""),
    code("""train, test = wind.split(df)
print(f"train {train.date.min()} to {train.date.max()} ({len(train)} days); "
      f"test {test.date.iloc[1]} to {test.date.iloc[-1]} ({len(test) - 1} days, never seen)")
m = wind.fit(train)
print(core.diagnostics(m))
s = m.get_samples()
pd.DataFrame({k: [float(np.mean(s[k])), *core.interval(np.asarray(s[k]))]
              for k in ("phi", "sigma", "nu", "tau", "delta")}, index=["mean", "5%", "95%"]).T"""),
    md("""
- `phi` ≈ 0.5: a windy day is followed by a windier-than-normal day, but the effect halves daily.
- `nu` is large: on the log scale the day-to-day surprises are close to normal.
- `delta` ≈ +4% a year: capacity growth, with an interval that includes zero over this span.
"""),
    code("""draws, actual = wind.predictive(m, test)
methods = {"Bayesian model": draws, **wind.baselines(train, test)}
pd.DataFrame(wind.evaluate(methods, actual)).T"""),
    code("""plots.wind_forecast(train, test, draws, name="wind-forecast");"""),
    code("""plots.cost_vs_quantile(methods, actual, wind.schedule_cost, wind.C_OVER / (wind.C_SHORT + wind.C_OVER),
                       name="wind-cost-quantile");"""),
    md("""
**What this shows, honestly.**
- **The decision rule matters more than the model.** For every forecast, scheduling a low
  quantile instead of the median cuts the cost. The empirical minimum sits nearer the 30th
  percentile than the theoretical 20th; that gap is itself a calibration check, saying the
  predictive distributions are a little too wide or too low in this window.
- The Bayesian model has the best *overall* forecast distribution (lowest CRPS) and beats
  climatology on everything. But plain persistence (tomorrow = today) wins on scheduling cost in
  this summer–autumn window. A forecast that only knows yesterday is weak; real operators use
  numerical weather predictions. Adding forecast wind speeds (Open-Meteo) is the next step.
- Parameters are fit once on the training period, not refit day by day.
"""),
]


def build(names=None, execute=True):
    for name, cells in NOTEBOOKS.items():
        if names and not any(n in name for n in names):
            continue
        nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {
            "name": "python3", "display_name": "Python 3", "language": "python"}})
        path = HERE / f"{name}.ipynb"
        nbf.write(nb, path)
        if execute:
            subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute",
                            "--inplace", "--ExecutePreprocessor.timeout=1800", str(path)], check=True)
        print(f"built {path.name}")


if __name__ == "__main__":
    build(sys.argv[1:] or None)
