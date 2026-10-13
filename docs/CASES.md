# Case workflows and further use cases

## When Bayesian thinking pays off

Bayesian thinking helps in three situations:
- **Many small groups.** Partial pooling borrows strength across them.
- **A decision with asymmetric costs.** Use expected utility over the posterior, not a point estimate.
- **Prior knowledge that is real and defensible.** Write it down as the prior.

When data are plentiful and the decision is symmetric, a careful frequentist estimate gives almost the
same answer.

## Built cases

### 1. Hierarchical pricing (retail-pricing #78, H&M #52)
1. Encode products, categories and periods, and demean log price within each product.
2. Fit three models: complete pooling, no pooling and partial pooling. Check the diagnostics gate.
3. For each product, build a price grid around its observed range. Expected margin is
   E[(p − c) · q0 · (p/p0)^β] over posterior draws, and the price is its argmax.
4. Report P(elastic) = P(β < −1) for each product. Products where this is near 0.5 are where more
   price testing is worth the most.

### 2. A/B readout (ab-lab #89)
1. Export `arm,n,conversions` from the experiment readout.
2. Run `python -m tbayes ab --counts exp001.csv`. It reports P(B > A), expected loss for each arm and
   the lift interval.
3. Run the prior-sensitivity table: flat, Jeffreys, skeptical. If the decision changes with the prior,
   the data aren't enough yet.
4. Decide with the pre-registered rule. ab-lab's rule is frequentist; this case is a secondary readout,
   not a replacement.

### 3. Job-search response rates (resume-builder)
1. Export applications from the Fishing sheet into `data/private/applications.csv` with columns
   `group,applied,responses`. A group is channel × role family, for example `referral/analytics`.
2. Run `python -m tbayes rates --real`. It prints shrunk rates, 90% intervals and P(best).
3. Thompson-sample the next 10 applications across groups. This keeps exploring channels with little
   data instead of trusting a lucky 1-for-2.

### 4. Strategy edge credibility (robinhood-agent, crypto-algo-bot)
1. Export daily paper returns to `data/private/strategy_returns.csv` with columns
   `date,strategy,return`.
2. Run `python -m tbayes edge --real`. It shows the winner's raw Sharpe against its posterior Sharpe,
   and P(edge > 0).
3. Go/no-go: fund only if P(edge > 0) passes a pre-registered bar. This complements the PREREG gates;
   it doesn't replace them. Output stays private.

### 5. Marketing mix model (new domain: marketing analytics)
**Question:** what does each channel return, and how should next quarter's budget be split?
1. Collect weekly sales and spend per channel (`week,sales,spend_tv,spend_search,spend_social`).
2. Run `python -m tbayes mmm --csv data.csv`. It fits adstock (carry-over) and saturation per channel
   with trend and seasonality controls.
3. Read the ROI posteriors. Wide intervals mean the data can't separate the channels: run a lift test.
4. Reallocation: compare candidate splits of the same budget, each inside its observed spend range, by
   posterior expected lift and P(better than current). Move only when P(better) is high **and** the
   model includes the drivers of spend planning (season, promotions, price).

### 6. Wind scheduling (new domain: energy)
**Question:** how much of tomorrow's ERCOT wind should be scheduled day-ahead?
1. `python -m tbayes wind --real --fetch` downloads EIA-930 hourly data and sums it to daily GWh.
2. The model is fit on everything except the last 120 days, which are the test window.
3. One-step-ahead predictive draws come from the posterior, with persistence and climatology as
   baselines.
4. Decision: schedule the c_over / (c_short + c_over) quantile. Score CRPS, interval coverage and
   realised cost. Change `--ba` for SPP, MISO, CAISO and others; set `wind.FUEL = "Solar"` for solar.

## Further use cases (backlog)

| # | Project | Bayesian angle | Decision it informs |
|---|---|---|---|
| 5 | **PdM bearing (energy)** | Bayesian change-point on the vibration RMS trend; remaining-useful-life posterior | When to schedule maintenance (asymmetric cost: failure ≫ early service) |
| 6 | **Financial forecasting engine** | Bayesian structural time series for revenue, with seasonality and a trend-change prior | FP&A plan ranges and P(miss budget), not a single forecast |
| 7 | **hm-recommender** | Beta-binomial smoothing of article conversion; Thompson sampling for cold-start items | Which new articles get exposure slots |
| 8 | **rag-bedrock-compare** | Hierarchical model over queries (query difficulty as a random effect) for backend comparison | Is the managed KB really worse, or is it a few hard queries? |
| 9 | **sleeper-drafter** | Empirical-Bayes shrinkage of rookie and small-sample players toward position priors | Draft value with honest uncertainty; addresses the survival bias found earlier |
| 10 | **congress-signal** | Shrink per-politician "alpha" toward zero; P(alpha > 0) per filer | Which filers' trades to follow, if any |
| 11 | **Markdown timing (retail-pricing v2)** | Bayesian demand-decay curve per article; posterior on sell-through by the end of season | When to mark down and how deep |
| 12 | **Bayesian A/B power planning** | Prior predictive simulation of the experiment before launch | How long to run ab-lab exp002 |
| 13 | **Fantasy start/sit** | Posterior predictive points distribution, not a mean | Floor vs ceiling choice depending on the matchup |

**Suggested next:** #5 (strongest energy-industry story, and it reuses the PdM features), then #6
(NumPyro is already in that stack), then #11 (completes the pricing arc with H&M markdowns).
