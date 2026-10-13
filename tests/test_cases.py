"""Fast checks: short chains, small simulations. Real runs use config defaults."""
import numpy as np
import pytest

from tbayes import core
from tbayes.cases import ab_test, edge, pricing, response_rates

FAST = dict(warmup=300, samples=300, chains=2)


def test_decide_picks_expected_utility_max():
    eu, best = core.decide([1, 2, 3], lambda a: np.array([-(a - 2.2) ** 2, -(a - 1.8) ** 2]))
    assert best == 2 and eu.argmax() == 1


def test_coverage_of_exact_posterior():
    rng = np.random.default_rng(0)
    truth = rng.standard_normal(2000)
    centre = truth + rng.standard_normal(2000)           # an observation with unit noise
    draws = centre + rng.standard_normal((1000, 2000))   # its exact posterior under a flat prior
    assert abs(core.coverage(draws, truth) - 0.9) < 0.03


def test_bayes_price_equals_plugin_for_point_posterior():
    p0, cost = 10.0, 6.0
    grid = pricing.price_grid(p0)
    assert pricing.bayes_price(p0, cost, np.full(100, -3.0), grid) == pricing.plugin_price(p0, cost, -3.0, grid)
    # closed form p* = c*b/(b+1) = 9.0 lies inside the grid
    assert abs(pricing.plugin_price(p0, cost, -3.0, grid) - 9.0) < 0.1


def test_partial_pooling_beats_no_pooling_on_simulated_elasticities():
    df, truth = pricing.simulate(n_cat=3, per_cat=6, n_t=12)
    res = {}
    for pool in ("none", "partial"):
        m, prods = pricing.fit(df, pooling=pool, **FAST)
        res[pool] = pricing.recovery(df, truth, m, prods)
    assert res["partial"]["rmse"] < res["none"]["rmse"]


def test_endogeneity_biases_toward_zero_even_with_pooling():
    df, truth = pricing.simulate(n_cat=3, per_cat=6, n_t=12, endogeneity=1.0)
    m, prods = pricing.fit(df, pooling="partial", **FAST)
    assert pricing.recovery(df, truth, m, prods)["mean_bias"] > 0.3   # too inelastic


def test_ab_conjugate_and_symmetry():
    assert ab_test.posterior(100, 10) == (11, 91)
    s = ab_test.summarize(1000, 100, 1000, 100)
    assert abs(s["p_b_better"] - 0.5) < 0.01
    assert ab_test.z_test(1000, 100, 1000, 100)["p_value"] == pytest.approx(1.0)


def test_probability_threshold_peeking_inflates_false_winners():
    assert ab_test.peeking_sim(n_sims=300) > 0.10   # nominal 5% per look, far more overall


def test_response_rate_shrinkage_reduces_error():
    df, theta = response_rates.simulate(n_groups=12)
    m = response_rates.fit(df, **FAST)
    g = response_rates.shrinkage_gain(df, theta, m)
    assert g["mse_posterior"] < g["mse_raw"]
    assert response_rates.allocate(m, n_next=10).sum() == 10


def test_winner_sharpe_shrinks_when_no_edge():
    r, mu = edge.simulate(n_strat=10, n_days=60)
    m = edge.fit(r, pooling="partial", **FAST)
    rep = edge.winner_report(r, m, mu)
    assert rep["posterior_sharpe_median"] < rep["raw_sharpe"] / 2
