"""Tests for the Dvir-Rogoff extensions of the squeeze model (docs/dr-extends-bouchouev.md)."""

import numpy as np
import pandas as pd
import pytest

from oilstorage import build
from oilstorage.model import extensions as ex
from oilstorage.model import squeeze as sq


def _simulate(T=4000, phi=0.5, kappa=0.02, xbar=0.6, delta=-0.004, rho=0.9,
              sd_e=0.01, sd_d=1.0, seed=0):
    """A level-flow-demand world with known parameters."""
    rng = np.random.default_rng(seed)
    x, f, d = np.empty(T), np.zeros(T), np.zeros(T)
    x[0] = xbar
    for t in range(T - 1):
        d[t + 1] = rho * d[t] + rng.normal(0, sd_d)
        f[t + 1] = phi * f[t] - kappa * (x[t] - xbar) + delta * d[t] + rng.normal(0, sd_e)
        x[t + 1] = x[t] + f[t + 1]
    return x, d


def test_e1_reproduces_the_existing_flow_model():
    x, _ = _simulate(delta=0.0)
    p = ex.fit_process(x)
    old = sq.fit_flow(x)
    assert p.coef.loc["f", "coef"] == pytest.approx(old.phi, rel=1e-9)
    for h in (1, 4, 13):
        m_new, sd_new = p.moments(x, h)
        m_old, v_old = old.moments(x, np.r_[np.nan, np.diff(x)], h)
        ok = np.isfinite(m_old)
        assert np.allclose(m_new[ok], m_old[ok], atol=1e-10)
        assert sd_new == pytest.approx(np.sqrt(v_old), rel=1e-3)


def test_b0_moments_are_the_ar1_closed_form():
    x, _ = _simulate(phi=0.0, delta=0.0)
    p = ex.fit_process(x, flow=False)
    c, b = p.coef["coef"]
    h = 4
    mean, sd = p.moments(x, h)
    expect = c * (1 - b ** h) / (1 - b) + b ** h * x
    assert np.allclose(mean, expect)
    assert sd == pytest.approx(np.sqrt(p.Q[0, 0] * (1 - b ** (2 * h)) / (1 - b ** 2)))


def test_e2_recovers_the_demand_channel():
    x, d = _simulate()
    p = ex.fit_process(x, demand=d)
    assert p.coef.loc["d", "coef"] == pytest.approx(-0.004, abs=0.001)
    assert p.coef.loc["d", "t_hac"] < -2
    assert p.demand_coef.loc["d", "coef"] == pytest.approx(0.9, abs=0.03)
    # high demand today lowers expected inventories ahead, holding level and flow
    # (the first observation has no flow yet, so its forecast is NaN by design)
    m = p.moments(np.array([0.6, 0.6, 0.6]), 4, demand=np.array([0.0, 0.0, 2.0]))[0]
    assert np.isnan(m[0])
    assert m[2] < m[1]


def test_e2_forecast_matches_simulation():
    x, d = _simulate(T=3000, seed=3)
    p = ex.fit_process(x, demand=d)
    h, t0 = 4, 1500
    mean, sd = p.moments(x[t0 - 1:t0 + 1], h, demand=d[t0 - 1:t0 + 1])
    # simulate forward from the observed state with the fitted process
    rng = np.random.default_rng(11)
    S = p.states(x[t0 - 1:t0 + 1], d[t0 - 1:t0 + 1])[-1]
    L = np.linalg.cholesky(p.Q)
    draws = np.empty(20000)
    for r in range(draws.size):
        s = S.copy()
        for _ in range(h):
            s = p.c + p.A @ s + p.B @ (L @ rng.normal(size=2))
        draws[r] = s[0]
    assert mean[-1] == pytest.approx(draws.mean(), abs=4 * sd / np.sqrt(draws.size))
    assert sd == pytest.approx(draws.std(), rel=0.03)


def test_flow_residuals_match_the_fit():
    x, d = _simulate(T=800)
    p = ex.fit_process(x, demand=d)
    r = p.flow_residuals(x, demand=d)
    fitted_resid = p.coef.attrs["resid"]
    assert np.allclose(r[np.isfinite(r)], fitted_resid, atol=1e-10)


def test_volatility_scale_uses_no_future_shocks():
    rng = np.random.default_rng(1)
    e = rng.normal(size=300)
    a = ex.volatility_scale(e, train_rms=1.0)
    e2 = e.copy()
    e2[200:] *= 10
    b = ex.volatility_scale(e2, train_rms=1.0)
    assert np.allclose(a[:200], b[:200], equal_nan=True)
    assert np.isnan(a[:25]).all() and np.isfinite(a[25])


def test_seasonal_gap_is_zero_for_a_pure_seasonal_series_and_trailing_only():
    idx = pd.date_range("2000-01-07", "2012-12-28", freq="W-FRI")
    week = np.minimum(idx.isocalendar().week.to_numpy(), 52)
    s = pd.Series(100 + 10 * np.sin(2 * np.pi * week / 52), index=idx)
    gap = build.seasonal_gap(s)
    # exact except where the four-week average straddles New Year in a 53-week
    # year, which leaves a residue well under one percent
    assert (gap.loc["2008":].abs() < 1e-9).mean() > 0.9
    assert gap.loc["2008":].abs().max() < 1.0
    bumped = s.copy()
    bumped.loc["2010"] *= 1.5
    g2 = build.seasonal_gap(bumped)
    # the bump shows up in 2010's gap, and nothing before 2010 changes
    assert g2.loc["2010-06"].mean() > 40
    assert np.allclose(g2.loc[:"2009"].dropna(), gap.loc[:"2009"].dropna())


def test_trend_gap_is_zero_on_an_exact_trend_and_respects_the_release_lag():
    idx = pd.period_range("2000-01", "2010-12", freq="M")
    s = pd.Series(np.exp(0.01 * np.arange(len(idx))), index=idx)
    g = build.trend_gap(s)
    assert g.abs().max() < 1e-8
    # January 2003 (the first month with 36 months of history) is not known
    # until 42 days after it ends
    assert g.index[0] >= pd.Timestamp("2003-01-31") + pd.Timedelta(days=42)


def test_block_bootstrap_gain_is_zero_for_identical_forecasts():
    rng = np.random.default_rng(0)
    y = rng.normal(size=200)
    f = y + rng.normal(size=200)
    out = ex.block_bootstrap_gain(y, f, f, reps=200)
    assert out["gain"] == 0 and out["lo90"] == 0 and out["hi90"] == 0
