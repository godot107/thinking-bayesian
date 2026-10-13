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

## Real data
- [ ] A/B: export exp001 counts from ab-lab once the experiment reads out.
- [ ] Response rates: export the Fishing sheet into `data/private/applications.csv`. Decide the
      grouping (channel × role family).
- [ ] Edge: export robinhood-agent paper returns. Keep it private.

## Publish
- [ ] Executed notebook per case (build programmatically and nbconvert --execute) that imports `src/`.
- [ ] Blog post: "Four decisions where the posterior beats the point estimate", including the
      endogeneity and peeking caveats.
- [ ] Push to github.com/godot107/thinking-bayesian (public: simulated and public-data results only).

## Later
- [ ] Backlog cases in docs/CASES.md, starting with #5 PdM change-point.
