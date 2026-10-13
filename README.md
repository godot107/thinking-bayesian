# Thinking Bayesian

Four short case studies in using a posterior to make a decision, built with
[NumPyro](https://num.pyro.ai). The pattern is the same each time:

1. State the decision (set a price, ship a variant, send the next application, fund a strategy).
2. Simulate data where the right answer is known, and check the method recovers it.
3. Fit the posterior, check convergence, and choose the action with the highest **expected
   utility over the posterior**, not the one that is best for a single point estimate.
4. Apply it to real data and say plainly what it cannot do.

## Results so far (simulated, preliminary)

Default sampler settings (4 chains × 1,000 draws). Numbers will move as the TODO items land.

**Pricing:** 40 products in 5 categories, 3–24 months each.

| Model | Elasticity RMSE | RMSE, sparse products | 90% interval coverage | Mean margin regret (Bayes decision) |
|---|---|---|---|---|
| One elasticity for all (complete pooling) | 0.65 | 0.68 | 10% | 7.4% |
| Separate per product (no pooling) | 0.64 | 0.74 | 95% | 3.6% |
| **Partial pooling** | **0.28** | **0.23** | 98% | **0.8%** |

Partial pooling cuts the error by more than half, most of all on the sparse products. **But when the
seller raises prices into demand shocks (endogenous prices), every model is biased toward zero by about
+0.85, pooling included.** A prior is not an instrument; that is what retail-pricing's IV and fixed
effects are for.

On the real retail panel (52 products), complete pooling gives −2.60, close to the fixed-effects
estimate of −2.69 in retail-pricing. Per-product intervals are about 4 units wide, so most individual
elasticities are not pinned down by this data, and the no-pooling model produces positive
("buy more when it costs more") elasticities that partial pooling pulls back.

**A/B test:** 5,000 visitors per arm, 10.0% vs 10.9% conversion.

| Readout | Value |
|---|---|
| Frequentist two-sided p-value | 0.14 ("not significant") |
| P(B beats A) | 0.93 |
| Expected loss if we ship B / ship A | 0.02 pp / 0.92 pp |
| Same, under three priors | unchanged (data dominate) |

Peeking daily for 28 days with **no** true difference, the rule "stop when P(B > A) > 0.95" ships B in
26% of experiments. Bayesian updating doesn't make peeking free for a probability threshold. The
expected-loss rule ships B in 58% of them, which is by design: when the arms are equal, shipping either
costs nothing.

**Response rates:** 10 groups with 3–80 applications each. Shrinkage cuts the squared error of the
rates by 71% compared with raw response rates.

**Edge credibility:** 20 strategies, 120 days, **no** true edge. The best in-sample Sharpe is 2.07.
The hierarchical posterior puts it at 0.24, with P(edge > 0) = 0.69, so the model would not fund it.
The cost: with two strategies that do have a real edge (true Sharpe 0.91), the same prior shrinks the
winner to 0.23. A normal hierarchy over-shrinks rare real winners; a sparse (horseshoe) prior is next.

## Run

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt && .venv/bin/pip install -e .
source .venv/bin/activate && export JAX_PLATFORMS=cpu
pytest -q
python -m tbayes pricing            # or: ab, rates, edge; pricing --real for the retail panel
```

The retail data is downloaded, not committed:
`kaggle datasets download -d suddharshan/retail-price-optimization -p data/raw --unzip`.

## Methodology

- Convergence gate before reading any posterior: R-hat ≤ 1.01, effective sample size ≥ 400, zero
  divergences. Failing runs are reported as failing.
- Hierarchies are non-centred to avoid divergences in the funnel.
- Calibration is checked against simulated truth (interval coverage), not assumed.
- References: McElreath, *Statistical Rethinking* (2nd ed.); Martin, Kumar & Lao, *Bayesian Modeling
  and Computation in Python*.

See [docs/CASES.md](docs/CASES.md) for each case's workflow and the backlog of further use cases.
