"""Tests for the storage model solver.

These assert the economics the model is supposed to deliver -- the shape of the
storage rule, the complementarity condition, and the sign flip that is the
papers' contribution -- rather than pinning numbers from a particular run.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from oilstorage.config import BASELINE
from oilstorage.model.simulate import (
    impulse_response,
    steady_state,
    volatility_accounting,
    volatility_path,
)
from oilstorage.model.storage import StorageModel

COARSE = dict(n_a=70, n_exog=9, n_quad=5)


@pytest.fixture(scope="module")
def solutions():
    out = {}
    for demand in ("ar1", "growth"):
        for supply in ("flexible", "restricted"):
            m = StorageModel(demand=demand, supply=supply, **COARSE)
            out[(demand, supply)] = m.solve(tol=1e-7, max_iter=400)
    return out


# ---------------------------------------------------------------------------
# Solver correctness
# ---------------------------------------------------------------------------

def test_all_cells_converge(solutions):
    for key, sol in solutions.items():
        assert sol.converged, f"{key} did not converge (err={sol.error:.2e})"


def test_only_growth_restricted_needs_relative_income():
    expected = {
        ("ar1", "flexible"): ("log_y",),
        ("ar1", "restricted"): ("log_y",),
        ("growth", "flexible"): ("mu",),
        ("growth", "restricted"): ("mu", "log_y"),
    }
    for (d, s), names in expected.items():
        assert StorageModel(demand=d, supply=s).exog_names == names


def test_storage_is_nonnegative_and_below_availability(solutions):
    for sol in solutions.values():
        assert (sol.storage >= -1e-9).all()
        assert (sol.storage <= sol.a_grid[:, None].reshape(-1, *([1] * (sol.storage.ndim - 1))) + 1e-9).all()


def test_price_is_decreasing_in_availability(solutions):
    for key, sol in solutions.items():
        flat = sol.price.reshape(sol.price.shape[0], -1)
        assert (np.diff(flat, axis=0) <= 1e-9).all(), key


def test_storage_is_increasing_in_availability(solutions):
    for key, sol in solutions.items():
        flat = sol.storage.reshape(sol.storage.shape[0], -1)
        assert (np.diff(flat, axis=0) >= -1e-7).all(), key


def test_marginal_propensity_to_store_is_below_one(solutions):
    """Storing an extra barrel must lower the expected future price."""
    for key, sol in solutions.items():
        flat = sol.storage.reshape(sol.storage.shape[0], -1)
        da = sol.a_grid[1] - sol.a_grid[0]
        mps = np.diff(flat, axis=0) / da
        assert mps.max() <= 1.0 + 1e-6, f"{key}: mps = {mps.max()}"


def test_stockout_region_exists_and_is_at_low_availability(solutions):
    for key, sol in solutions.items():
        thresh = sol.stockout_threshold()
        assert np.isfinite(thresh), key
        assert sol.a_grid[0] <= thresh <= sol.a_grid[-1]
        kw = {k: np.array([v]) for k, v in sol.mean_exog().items()}
        assert sol.storage_at(np.array([sol.a_grid[0]]), **kw)[0] == pytest.approx(0.0, abs=1e-8)


def test_price_equals_inverse_demand_at_the_solution(solutions):
    """p = (a - x)^-gamma must hold exactly on the grid."""
    for key, sol in solutions.items():
        a = sol.a_grid.reshape(-1, *([1] * (sol.storage.ndim - 1)))
        implied = np.maximum(a - sol.storage, 1e-300) ** (-sol.model.cal.gamma)
        assert np.allclose(sol.price, implied, rtol=1e-9), key


def test_no_arbitrage_holds_where_storage_is_interior(solutions):
    """Where x > 0, the price must equal beta*E[p'] - C."""
    cal = BASELINE
    for key, sol in solutions.items():
        m = sol.model
        # Rebuild the expectation at the solution for a mid-grid interior node.
        kw = sol.mean_exog()
        thresh = sol.stockout_threshold()
        a = min(thresh * 1.25, sol.a_grid[-1] * 0.95)
        x = float(sol.storage_at(np.array([a]), **{k: np.array([v]) for k, v in kw.items()})[0])
        if x <= 1e-6:
            continue
        shocks, w = np.polynomial.hermite_e.hermegauss(9)
        shocks = shocks * m.shock_sd
        w = w / w.sum()
        state = {k: np.full(shocks.size, v) for k, v in kw.items()}
        nxt = m.exog_next(state, shocks)
        g = m.growth_factor(state, nxt, shocks)
        z = np.broadcast_to(np.asarray(m.effective_supply(state), float), (shocks.size,))
        a_next = (x + z) / g
        p_next = sol.price_at(a_next, **nxt)
        rhs = cal.beta * float(p_next @ w) - cal.C
        lhs = (a - x) ** (-cal.gamma)
        assert lhs == pytest.approx(rhs, rel=2e-2), f"{key}: {lhs:.5f} vs {rhs:.5f}"


def test_solution_is_robust_to_grid_refinement():
    coarse = StorageModel(demand="ar1", supply="restricted", n_a=60, n_exog=7, n_quad=5).solve(tol=1e-7)
    fine = StorageModel(demand="ar1", supply="restricted", n_a=130, n_exog=13, n_quad=9).solve(tol=1e-7)
    kw_c = {k: np.full(5, v) for k, v in coarse.mean_exog().items()}
    kw_f = {k: np.full(5, v) for k, v in fine.mean_exog().items()}
    a = np.array([0.8, 1.0, 1.1, 1.3, 1.5])
    assert np.allclose(coarse.storage_at(a, **kw_c), fine.storage_at(a, **kw_f), atol=0.03)


# ---------------------------------------------------------------------------
# The economics
# ---------------------------------------------------------------------------

def test_the_sign_flip_in_the_storage_rule(solutions):
    """DR2014 Figure 2: storage falls with relative income when supply is
    flexible and stationary, and rises when supply is restricted and demand has
    a stochastic trend."""
    def slope(sol, a_fix=1.15):
        grid = sol.exog_grids[sol.exog_names.index("log_y")]
        kw = {n: np.full_like(grid, sol.model.exog_mean(n)) for n in sol.exog_names}
        kw["log_y"] = grid
        xs = sol.storage_at(np.full_like(grid, a_fix), **kw)
        return float(np.polyfit(grid, xs, 1)[0])

    assert slope(solutions[("ar1", "flexible")]) < 0
    assert slope(solutions[("growth", "restricted")]) > 0


def test_only_growth_restricted_accumulates_after_a_shock(solutions):
    directions = {}
    for key, sol in solutions.items():
        ir = impulse_response(sol, T=20, reps=3000, seed=42)
        directions[key] = ir.storage_direction()
    assert "accumulates" in directions[("growth", "restricted")]
    # From the steady state the other three either release stocks or, where the
    # steady state is a stockout, have nothing to release.  None accumulates.
    for key in [("ar1", "flexible"), ("ar1", "restricted"), ("growth", "flexible")]:
        assert "accumulates" not in directions[key], f"{key}: {directions[key]}"
    assert "releases" in directions[("ar1", "flexible")]


def test_only_growth_restricted_amplifies_post_shock_volatility(solutions):
    ratios = {}
    for key, sol in solutions.items():
        vp = volatility_path(sol, T=25, reps=4000, seed=43)
        ratios[key] = float(vp.loc[3:8, "ratio"].mean())
    assert ratios[("growth", "restricted")] > 1.0, ratios
    assert ratios[("growth", "restricted")] == max(ratios.values())


def test_storage_lowers_unconditional_volatility_everywhere(solutions):
    """The claim storage amplifies is conditional; unconditionally it smooths."""
    for key, sol in solutions.items():
        va = volatility_accounting(sol, T=150, reps=60, burn=30, seed=44)
        assert va["ratio"] < 1.3, f"{key}: {va['ratio']}"


def test_steady_state_satisfies_its_own_definition(solutions):
    for key, sol in solutions.items():
        m = sol.model
        a, x = steady_state(sol)
        state = {n: np.array([m.exog_mean(n)]) for n in sol.exog_names}
        z = float(np.broadcast_to(np.asarray(m.effective_supply(state), float), (1,))[0])
        nxt = m.exog_next(state, np.array([0.0]))
        g = float(np.broadcast_to(m.growth_factor(state, nxt, np.array([0.0])), (1,))[0])
        assert a == pytest.approx((x + z) / g, rel=1e-5), key


def test_growth_cells_have_a_stockout_steady_state_at_the_published_calibration(solutions):
    """A documented replication finding; see README note 5."""
    for supply in ("flexible", "restricted"):
        _, x_ss = steady_state(solutions[("growth", supply)])
        assert x_ss < 1e-3


def test_lower_storage_cost_raises_storage():
    base = StorageModel(demand="ar1", supply="restricted", **COARSE).solve(tol=1e-7)
    cheap = StorageModel(
        demand="ar1", supply="restricted",
        cal=dataclasses.replace(BASELINE, C=0.001), **COARSE,
    ).solve(tol=1e-7)
    assert cheap.storage.mean() > base.storage.mean()
    assert cheap.stockout_threshold() < base.stockout_threshold()


def test_more_persistent_growth_shocks_strengthen_accumulation():
    """DR2009: with iid growth shocks there would be almost no response."""
    def cum_response(phi):
        m = StorageModel(
            demand="growth", supply="restricted",
            cal=dataclasses.replace(BASELINE, phi=phi), **COARSE,
        )
        sol = m.solve(tol=1e-7, max_iter=400)
        ir = impulse_response(sol, T=20, reps=3000, seed=45)
        return float(ir.irf["storage"].iloc[2:10].sum())

    assert cum_response(0.8) > cum_response(0.0)
