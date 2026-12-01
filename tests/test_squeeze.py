"""Tests for Bouchouev's squeeze model and its estimation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from oilstorage.model import squeeze as sq


def _ou_path(k, xbar, sigma, n, dt, seed, x0=None):
    rng = np.random.default_rng(seed)
    b = np.exp(-k * dt)
    s = sigma * np.sqrt((1 - b ** 2) / (2 * k))
    x = np.empty(n)
    x[0] = xbar if x0 is None else x0
    for t in range(1, n):
        x[t] = xbar * (1 - b) + b * x[t - 1] + s * rng.standard_normal()
    return x


# ---------------------------------------------------------------------------
# The process and the formula
# ---------------------------------------------------------------------------

def test_ou_density_integrates_to_one():
    grid = np.linspace(-3, 4, 20001)
    dens = sq.ou_density(0.4, grid, tau=0.25, k=2.0, sigma=0.5, xbar=0.6)
    assert np.trapz(dens, grid) == pytest.approx(1.0, abs=1e-6)


def test_ou_moments_limits():
    # no time: stays put with no variance; long time: stationary distribution
    m0, v0 = sq.ou_moments(0.2, 1e-9, 3.0, 0.4, 0.6)
    assert m0 == pytest.approx(0.2, abs=1e-6) and v0 == pytest.approx(0.0, abs=1e-8)
    m1, v1 = sq.ou_moments(0.2, 100.0, 3.0, 0.4, 0.6)
    assert m1 == pytest.approx(0.6) and v1 == pytest.approx(0.4 ** 2 / 6.0)


def test_k_zero_is_brownian_motion():
    m, v = sq.ou_moments(0.3, 0.5, 0.0, 0.2, 0.9)
    assert m == pytest.approx(0.3) and v == pytest.approx(0.2 ** 2 * 0.5)


def test_spread_is_backwardated_when_empty_and_in_contango_when_full():
    kw = dict(tau=1 / 12, k=1.0, sigma=0.5, xbar=0.6, C=0.1)
    assert sq.squeeze_spread(0.05, **kw) > 0
    assert sq.squeeze_spread(0.95, **kw) < -0.1
    # far from both boundaries the spread is just minus the cost of carry
    tight = dict(tau=1 / 12, k=1.0, sigma=0.05, xbar=0.5, C=0.1)
    assert sq.squeeze_spread(0.5, **tight) == pytest.approx(-0.1, abs=1e-6)


def test_faster_mean_reversion_contains_the_spread():
    """Virtual Barrels Fig. 3.6: k = 4 gives a narrower range than k = 1."""
    x = np.linspace(0.05, 0.95, 181)
    kw = dict(tau=1 / 12, sigma=1.0, xbar=0.6)
    slow = sq.squeeze_spread(x, k=1.0, **kw)
    fast = sq.squeeze_spread(x, k=4.0, **kw)
    assert np.ptp(fast) < np.ptp(slow)


def test_equilibrium_nearer_the_top_widens_contango():
    """Fig. 3.6: with xbar = 0.6 tank-tops are likelier than stock-outs, so the
    contango near the top exceeds the backwardation near the bottom."""
    kw = dict(tau=1 / 12, k=1.0, sigma=1.0, xbar=0.6)
    assert abs(sq.squeeze_spread(0.9, **kw)) > abs(sq.squeeze_spread(0.1, **kw))


def test_amplitudes_scale_each_squeeze_separately():
    kw = dict(tau=1 / 12, k=1.0, sigma=0.6, xbar=0.5)
    base = sq.squeeze_spread(0.1, **kw)
    assert sq.squeeze_spread(0.1, amp_low=3.0, **kw) > base
    assert sq.squeeze_spread(0.9, amp_high=3.0, **kw) < sq.squeeze_spread(0.9, **kw)


# ---------------------------------------------------------------------------
# Estimation
# ---------------------------------------------------------------------------

def test_fit_ou_recovers_known_parameters():
    x = _ou_path(k=3.0, xbar=0.55, sigma=0.4, n=20000, dt=1 / 52, seed=1)
    fit = sq.fit_ou(x, dt=1 / 52)
    assert fit.k == pytest.approx(3.0, rel=0.15)
    assert fit.xbar == pytest.approx(0.55, abs=0.02)
    assert fit.sigma == pytest.approx(0.4, rel=0.05)
    assert fit.half_life == pytest.approx(np.log(2) / 3.0, rel=0.15)


def test_fit_ou_pools_a_panel():
    paths = np.vstack([_ou_path(2.0, 0.5, 0.3, 400, 1.0 / 12, seed=s) for s in range(40)])
    fit = sq.fit_ou(paths, dt=1.0 / 12)
    assert fit.k == pytest.approx(2.0, rel=0.2)
    assert fit.n == 40 * 399


def test_fit_ou_reports_no_reversion_for_a_random_walk():
    x = np.cumsum(np.random.default_rng(2).standard_normal(3000)) * 0.01 + 5
    fit = sq.fit_ou(x)
    assert fit.half_life > 5 or fit.k == 0.0  # years: effectively no reversion


def test_bootstrap_interval_brackets_the_estimate():
    x = _ou_path(k=4.0, xbar=0.5, sigma=0.3, n=600, dt=1 / 52, seed=3)
    fit = sq.fit_ou(x, dt=1 / 52, boot=200, seed=4)
    lo, hi = fit.ci["k"]
    assert lo < hi and lo < fit.k * 1.5 and hi > fit.k * 0.5


def test_fit_squeeze_recovers_a_planted_curve():
    rng = np.random.default_rng(5)
    u = _ou_path(k=2.0, xbar=0.55, sigma=0.5, n=3000, dt=1 / 52, seed=6)
    u = np.clip(u, 0.02, 0.98)
    ou = sq.fit_ou(u, dt=1 / 52)
    true = dict(tau=1 / 12, k=ou.k, sigma=ou.sigma, xbar=ou.xbar, C=0.25,
                x_min=0.0, x_max=1.0, amp_low=0.8, amp_high=1.6)
    s = sq.squeeze_spread(u, **true) + 0.02 * rng.standard_normal(u.size)
    fit = sq.fit_squeeze(s, u, ou=ou, x_min=0.0, x_max=1.0, mode="ou")
    assert fit.r2 > 0.95
    assert fit.params["C"] == pytest.approx(0.25, abs=0.02)
    assert fit.params["amp_low"] == pytest.approx(0.8, rel=0.15)
    assert fit.params["amp_high"] == pytest.approx(1.6, rel=0.15)
    assert fit.steepness(0.1, 0.9) > 0


def test_width_mode_detects_extra_priced_uncertainty():
    """If the curve prices twice the inventory risk the dynamics imply, the
    fitted width ratio should say so."""
    rng = np.random.default_rng(7)
    u = np.clip(_ou_path(2.0, 0.5, 0.5, 3000, 1 / 52, seed=8), 0.02, 0.98)
    ou = sq.fit_ou(u, dt=1 / 52)
    s = sq.squeeze_spread(u, tau=1 / 12, k=ou.k, sigma=2.0 * ou.sigma, xbar=ou.xbar,
                          C=0.1, x_min=0.0, x_max=1.0)
    s = s + 0.01 * rng.standard_normal(u.size)
    fit = sq.fit_squeeze(s, u, ou=ou, x_min=0.0, x_max=1.0, mode="width")
    assert fit.params["width_ratio"] == pytest.approx(2.0, rel=0.25)


def test_by_regime_separates_fast_and_slow_reversion():
    idx = pd.date_range("2011-01-07", periods=800, freq="W-FRI")
    slow = np.clip(_ou_path(1.0, 0.5, 0.35, 400, 1 / 52, seed=9), 0.02, 0.98)
    fast = np.clip(_ou_path(8.0, 0.5, 0.35, 400, 1 / 52, seed=10), 0.02, 0.98)
    u = np.concatenate([slow, fast])
    s = -2.0 * (u - 0.5) + 0.05 * np.random.default_rng(11).standard_normal(800)
    panel = pd.DataFrame({"util": u, "spread": s}, index=idx)
    out = sq.by_regime(panel, {"slow": (None, idx[399]), "fast": (idx[400], None)})
    assert out.loc["slow", "half_life_weeks"] > out.loc["fast", "half_life_weeks"]
    assert set(["k", "ols_slope", "steepness", "width_ratio"]) <= set(out.columns)
