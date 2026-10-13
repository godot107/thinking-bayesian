# TODO

## Next
- [ ] Pricing sim: some runs miss the ESS gate (no pooling, endogenous). Raise samples or
      reparameterise until all six pass, then refresh the README table.
- [ ] Pricing sim: add a scenario with elasticities near −1.3. That is where the plug-in formula is
      unstable and the expected-margin decision should matter most.
- [ ] Pricing real: P(elastic) chart per product, with shrinkage arrows from no-pooling to
      partial-pooling estimates (McElreath fig. 13.1 style). Save to `reports/`.
- [ ] Edge: try a horseshoe prior so rare real edges aren't over-shrunk. Compare both no-edge and
      two-edge scenarios.
- [ ] Prior sensitivity for every case (two alternative priors, report whether the decision changes).
- [ ] Posterior predictive checks for the pricing and edge likelihoods.

- [ ] Wind: add weather inputs (Open-Meteo historical forecasts of hub-height wind speed, free, no key)
      so the model has more than yesterday to go on. Then refit on a rolling window instead of once.
- [ ] Wind: solar version for ERCOT or CAISO (`FUEL = "Solar"`); a battery-dispatch decision on top
      of the price and wind posteriors.
- [ ] MMM: lift-test priors (a simulated geo experiment sets the prior on one channel's beta) and
      show how they tighten the other channels' ROI. Compare with PyMC-Marketing on the same data.
- [ ] MMM: a scenario where spend follows promotions, and the model includes or omits the promo flag.

## Real data
- [ ] A/B: export exp001 counts from ab-lab once the experiment reads out.
- [ ] Response rates: export the Fishing sheet into `data/private/applications.csv`. Decide the
      grouping (channel × role family).
- [ ] Edge: export robinhood-agent paper returns. Keep it private.

## Publish
- [x] Executed notebook per case (`notebooks/build.py`), importing `src/`.
- [x] Blog post draft: `blog/thinking-bayesian.md` (six cases, failures included).
- [ ] Proofread the blog, then publish on Medium after the repo is pushed (images are raw GitHub URLs).
- [ ] Push to github.com/godot107/thinking-bayesian (public: simulated and public-data results only).

## Later
- [ ] Backlog cases in docs/CASES.md, starting with #5 PdM change-point.
