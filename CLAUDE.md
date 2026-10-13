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
| Marketing mix | `cases/mmm.py` | What does each ad channel return, and how should the budget be split? | Simulated only (real MMM data is proprietary); `--csv` for own data |
| Wind scheduling | `cases/wind.py` | How much of tomorrow's ERCOT wind should be scheduled, given shortfalls cost 4× surpluses? | EIA-930 hourly grid data (public, no key, ~260 MB in `data/raw/eia930`) |

## Run

```bash
source .venv/bin/activate            # own venv: pip install -r requirements-dev.txt && pip install -e .
export JAX_PLATFORMS=cpu             # CPU JAX; these models are small, no CUDA jaxlib needed
pytest -q                            # 14 tests, ~30 s (short chains)

python -m tbayes ab                  # simulated counts; --counts file.csv for real ones
python -m tbayes rates               # simulated; --real reads data/private (printed, never saved)
python -m tbayes edge                # simulated; --real likewise private
python -m tbayes pricing             # simulated, exogenous and endogenous prices
python -m tbayes pricing --real      # retail_price.csv (found in data/raw or kaggle-projects)
python -m tbayes mmm                 # simulated, with and without seasonality controls
python -m tbayes wind                # simulated
python -m tbayes wind --real --fetch # EIA-930 download (re-downloads the current half-year), ERCOT
python -m tbayes wind --real --ba SWPP   # any balancing authority code
```

Each run writes `reports/<case>-<mode>.json` (gitignored except .png/.md).

```bash
python notebooks/build.py            # regenerate + execute all six notebooks (~10 min); or: build.py wind
```

Notebooks are generated from `notebooks/build.py`. Edit that file, never the `.ipynb`. Figures come from
`src/tbayes/plots.py` and are saved to `reports/*.png`, which are committed because the README and blog
link to them. The blog (`blog/thinking-bayesian.md`) uses absolute raw.githubusercontent URLs for
Medium. If the notebooks are re-run, update the blog's numbers too. The wind notebook pins the data
(`fetch(refresh_latest=False)`).

## Design

- **`core.py` is the shared method:** `fit` (NUTS, seeded), `diagnostics` (worst R-hat, min ESS,
  divergences), `coverage`, `decide` (argmax of posterior expected utility), `write_report`.
- **Diagnostics gate:** R-hat <= 1.01, ESS >= 400, 0 divergences (`config.py`). A result that fails it
  is reported with `ok: false`, not hidden. Fix by more samples or reparameterising.
- **Non-centred hierarchies** everywhere (`mu + tau * z`) to avoid funnel divergences.
- **Weakly informative priors** on the natural scale of each problem (elasticity ~ N(-1, 1.5); daily
  edge ~ N(0, 0.001)). Prior sensitivity is a TODO for every case, not optional.
- **Wind:** EIA renamed the wind column in mid-2024 (it now splits into "with" and "without integrated
  battery storage"), so `wind._fuel_cols` matches columns by pattern and sums them. The forecast is
  evaluated on the last 120 days, which the model never sees, against persistence and climatology.
  Parameters are fit once, not refit as the test window rolls.
- **MMM:** spend is max-scaled per channel, adstock weights are normalised (steady spend maps to
  itself), and reallocation keeps each channel inside its observed 5–95% weekly spend range.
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
