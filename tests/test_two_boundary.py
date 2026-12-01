"""Tests for the two-boundary storage model and its spread representation.

The model here is Dvir and Rogoff's with the upper storage boundary Bouchouev
argues oil needs.  The tests check the complementarity conditions at both
boundaries, that the default (no capacity) is untouched, and the three bridges
between the two frameworks.
"""

from __future__ import annotations

import numpy as np
import pytest

from oilstorage.config import BASELINE, INTEGRATED, INTEGRATED_XMAX
from oilstorage.model import squeeze as sq
from oilstorage.model.simulate import implied_curve, steady_state
from oilstorage.model.storage import StorageModel

GRID = dict(n_a=110, n_exog=9, n_quad=5, a_min=0.75, a_max=1.9)


@pytest.fixture(scope="module")
def cells():
    out = {}
    for supply in ("flexible", "restricted"):
        m = StorageModel(demand="ar1", supply=supply, cal=INTEGRATED,
                         x_max=INTEGRATED_XMAX, **GRID)
        out[supply] = m.solve(tol=1e-7, max_iter=800)
    return out


@pytest.fixture(scope="module")
def curves(cells):
    return {k: implied_curve(s, T=260, reps=120, burn=40, seed=3) for k, s in cells.items()}


# ---------------------------------------------------------------------------
# The solver with a second boundary
# ---------------------------------------------------------------------------

def test_default_model_has_no_capacity():
    assert StorageModel().x_max is None and StorageModel().cost_convexity == 0.0


def test_a_slack_capacity_reproduces_the_one_boundary_model():
    kw = dict(demand="ar1", supply="restricted", cal=BASELINE, n_a=80, n_exog=7, n_quad=5)
    free = StorageModel(**kw).solve(tol=1e-8)
    slack = StorageModel(x_max=50.0, **kw).solve(tol=1e-8)
    assert np.allclose(free.storage, slack.storage, atol=1e-9)
    assert np.allclose(free.price, slack.price, rtol=1e-9)


def test_storage_never_exceeds_capacity(cells):
    for sol in cells.values():
        assert sol.converged
        assert sol.storage.max() <= INTEGRATED_XMAX + 1e-12
        assert (sol.storage >= 0).all()
        assert (sol.storage >= INTEGRATED_XMAX * (1 - 1e-6)).any()   # the cap does bind


def test_complementarity_at_both_boundaries(cells):
    """Interior: p = beta E[p'] - C exactly.  Stockout: p above it.  At
    capacity: p below it, because barrels that cannot be stored are dumped on
    the spot market."""
    cal = INTEGRATED
    for sol in cells.values():
        front = sol._spread_grids()["front"]
        expected_next = sol.price - front                       # E[p']
        arb = cal.beta * expected_next - cal.C                  # what arbitrage wants p to be
        x = sol.storage
        low = x <= 1e-9
        high = x >= INTEGRATED_XMAX * (1 - 1e-6)
        interior = ~low & ~high
        # stay away from the grid's edge, where the price is extrapolated
        inner = np.zeros_like(x, dtype=bool)
        inner[5:-25] = True
        assert np.allclose(sol.price[interior & inner], arb[interior & inner], rtol=2e-3)
        assert (sol.price[low & inner] >= arb[low & inner] - 1e-6).all()
        assert (sol.price[high & inner] <= arb[high & inner] + 1e-6).all()
        assert (sol.price[high & inner] < arb[high & inner] - 1e-4).any()


def test_capacity_cures_the_runaway_storage_at_realistic_elasticity():
    """Bouchouev's degeneracy critique: at elasticity -0.1 the one-boundary
    model wants several periods of supply in store.  A capacity bounds it."""
    kw = dict(demand="ar1", supply="restricted", cal=INTEGRATED, n_a=160, n_exog=9,
              n_quad=5, a_min=0.75)
    free = StorageModel(a_max=4.0, **kw).solve(tol=1e-7, max_iter=800)
    capped = StorageModel(a_max=1.9, x_max=INTEGRATED_XMAX, **kw).solve(tol=1e-7, max_iter=800)
    assert free.storage.max() > 5 * INTEGRATED_XMAX
    assert capped.storage.max() <= INTEGRATED_XMAX + 1e-12
    assert steady_state(capped)[1] < INTEGRATED_XMAX


def test_convex_cost_keeps_storage_strictly_below_capacity():
    m = StorageModel(demand="ar1", supply="restricted", cal=INTEGRATED,
                     x_max=INTEGRATED_XMAX, cost_convexity=0.005, **GRID)
    sol = m.solve(tol=1e-7, max_iter=800)
    assert sol.converged
    assert sol.storage.max() < INTEGRATED_XMAX
    cost = m.storage_cost(np.array([0.0, 0.5, 0.9]) * INTEGRATED_XMAX)
    assert cost[0] == pytest.approx(INTEGRATED.C) and np.all(np.diff(cost) > 0)


def test_convex_cost_requires_a_capacity():
    with pytest.raises(ValueError):
        StorageModel(cost_convexity=0.01)


# ---------------------------------------------------------------------------
# Bridge 1: Bouchouev's formula is nested in the structural model
# ---------------------------------------------------------------------------

def test_deferred_spread_decomposes_into_squeeze_probabilities(cells):
    """deferred = pi_low * B_low + pi_high * B_high + pi_int * (-carry), with an
    upside squeeze larger, and a downside squeeze smaller, than plain carry."""
    for sol in cells.values():
        d = sol.spread_decomposition()
        assert np.allclose(d["low"] + d["high"] + d["interior"], d["deferred"])
        assert (d["pi_low"] >= 0).all() and (d["pi_high"] >= 0).all()
        assert (d["pi_low"] + d["pi_high"] <= 1 + 1e-9).all()
        pi_int = 1 - d["pi_low"] - d["pi_high"]
        # No single state reaches both boundaries within one period, so compare
        # each squeeze with plain carry where that squeeze and the interior are
        # both live possibilities.
        with np.errstate(invalid="ignore", divide="ignore"):
            b_int = d["interior"] / pi_int
            b_low = d["low"] / d["pi_low"]
            b_high = d["high"] / d["pi_high"]
        lower = (d["pi_low"] > 0.05) & (pi_int > 0.05)
        upper = (d["pi_high"] > 0.05) & (pi_int > 0.05)
        assert lower.any() and upper.any()
        assert (b_low[lower] > b_int[lower]).all()       # upside squeeze beats carry
        assert (b_high[upper] < b_int[upper]).all()      # downside squeeze is below it
        assert (b_int[lower | upper] < 0).all()          # the interior is contango at carry


def test_spread_is_backwardated_when_empty_and_in_contango_when_full(cells):
    for sol in cells.values():
        kw = {k: np.array([v]) for k, v in sol.mean_exog().items()}
        thresh = sol.stockout_threshold()
        empty = sol.spread_at(np.array([thresh * 0.97]), **kw)[0]
        full = sol.spread_at(np.array([thresh + 3 * INTEGRATED_XMAX]), **kw)[0]
        assert empty > full
        assert full < 0


def test_simulated_extremes_sit_at_the_boundaries(curves):
    """Where the data put them: backwardation spikes at low inventories,
    contango spikes at high."""
    for c in curves.values():
        mom = sq.curve_moments(c["util"], c["spread_pct"])
        assert mom["corr"] < -0.4
        assert mom["u_contango"] > mom["u_median"]
        if np.isfinite(mom["u_backwardation"]):
            assert mom["u_backwardation"] < mom["u_median"]


# ---------------------------------------------------------------------------
# Bridge 2: the supply regime is the inventory process
# ---------------------------------------------------------------------------

def test_restricted_supply_slows_inventory_mean_reversion(curves):
    """Dvir and Rogoff's supply regime maps onto Bouchouev's k."""
    k_flex = sq.fit_ou(curves["flexible"]["util"], dt=1.0)
    k_rest = sq.fit_ou(curves["restricted"]["util"], dt=1.0)
    assert k_rest.b > k_flex.b + 0.1
    assert k_rest.half_life > k_flex.half_life


def test_only_restricted_supply_makes_inventory_flows_persistent(curves):
    """The integrated model's sharpest prediction: when supply does not respond,
    an imbalance persists, so today's change in inventories predicts
    tomorrow's.  When supply accommodates, it does not."""
    flex = sq.fit_flow(curves["flexible"]["util"])
    rest = sq.fit_flow(curves["restricted"]["util"])
    assert abs(flex.phi) < 0.1
    assert rest.phi > 0.2


def test_the_flow_carries_information_for_the_spread_only_under_restricted_supply(curves):
    flex = sq.curve_moments(curves["flexible"]["util"], curves["flexible"]["spread_pct"])
    rest = sq.curve_moments(curves["restricted"]["util"], curves["restricted"]["spread_pct"])
    assert rest["r2_both"] - rest["r2_level"] > flex["r2_both"] - flex["r2_level"]
    assert rest["corr"] > flex["corr"]        # level alone explains less of the curve


def test_implied_curve_needs_a_capacity():
    sol = StorageModel(demand="ar1", supply="restricted", n_a=60, n_exog=5, n_quad=5).solve(tol=1e-6)
    with pytest.raises(ValueError):
        implied_curve(sol)
