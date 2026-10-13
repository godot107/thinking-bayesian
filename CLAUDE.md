# thinking-bayesian

Trello #60 ("Thinking Bayesian"). A NumPyro lab of short case studies. Each case states a decision,
fits a posterior, and decides by expected utility instead of a point estimate. Every case is
**simulated with a known truth first** (the skills-lab rule: grade the method against the real
answer), then applied to real data.

| Case | Module | Question | Real data |
|---|---|---|---|
| Pricing | `cases/pricing.py` | Per-product elasticity with partial pooling; price by posterior expected margin | Suddharshan retail panel (public, shared with kaggle-projects/retail-pricing) |
| A/B test | `cases/ab_test.py` | P(B beats A), expected loss, prior sensitivity, peeking | ab-lab exp001 counts (CSV `arm,n,conversions`) |
| Response rates | `cases/response_rates.py` | Which job-search channel/role groups get responses; where to send the next 10 | `data/private/applications.csv` (**private**) |
| Edge credibility | `cases/edge.py` | Is a strategy's short paper-trading edge real, or the winner's curse? | `data/private/strategy_returns.csv` (**private**) |

## Run

```bash
source .venv/bin/activate            # own venv: pip install -r requirements-dev.txt && pip install -e .
export JAX_PLATFORMS=cpu             # CPU JAX; these models are small, no CUDA jaxlib needed
pytest -q                            # 9 tests, ~15 s (short chains)

python -m tbayes ab                  # simulated counts; --counts file.csv for real ones
python -m tbayes rates               # simulated; --real reads data/private (printed, never saved)
python -m tbayes edge                # simulated; --real likewise private
python -m tbayes pricing             # simulated, exogenous and endogenous prices
python -m tbayes pricing --real      # retail_price.csv (found in data/raw or kaggle-projects)
```

Each run writes `reports/<case>-<mode>.json` (gitignored except .png/.md).

## Design

- **`core.py` is the shared method:** `fit` (NUTS, seeded), `diagnostics` (worst R-hat, min ESS,
  divergences), `coverage`, `decide` (argmax of posterior expected utility), `write_report`.
- **Diagnostics gate:** R-hat <= 1.01, ESS >= 400, 0 divergences (`config.py`). A result that fails it
  is reported with `ok: false`, not hidden. Fix by more samples or reparameterising.
- **Non-centred hierarchies** everywhere (`mu + tau * z`) to avoid funnel divergences.
- **Weakly informative priors** on the natural scale of each problem (elasticity ~ N(-1, 1.5); daily
  edge ~ N(0, 0.001)). Prior sensitivity is a TODO for every case, not optional.
- `numpyro.set_host_device_count(4)` runs in `tbayes/__init__.py`, before JAX initialises.

## Constraints

- **Bayes is not causal identification.** The pricing case shows the endogeneity bias survives
  partial pooling. Causal fixes (FE, IV) live in retail-pricing; the README must say so.
- **Private data never leaves the machine.** `data/` is gitignored; `--real` runs for rates and edge
  print only and never write to `reports/`. Never publish crypto-algo-bot returns, settings or edge.
- **Public repo target** (github.com/godot107/thinking-bayesian): simulated results and public-data
  results only.
- Grounded in textbook-kb: McElreath, *Statistical Rethinking* 2e (ch.3 loss, ch.9 MCMC diagnostics,
  ch.13 multilevel/shrinkage); Martin, Kumar & Lao, *Bayesian Modeling and Computation in Python*
  (ch.4 hierarchical and robust regression).
