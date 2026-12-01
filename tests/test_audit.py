"""Tests that pin the findings of the replication audit.

Three groups:

* the estimator corrections (per-segment sequential test, wild bootstrap,
  identity check), on synthetic data with a known answer;
* the model at the calibration DR2009's figures use;
* the replication itself -- DR2009's Table 1 and Table 3 on the paper's window.
  These need the price data and are skipped when it cannot be loaded.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from oilstorage.config import DR2009_FIGURES, DR2009_SHOCK
from oilstorage.econ import baiperron, hlt
from oilstorage.econ import cointegration as ci


# ---------------------------------------------------------------------------
# Bai-Perron: the sequential statistic
# ---------------------------------------------------------------------------

def test_sequential_statistic_is_the_within_segment_test():
    """supF(2|1) must be the best one-break F inside a segment of the one-break
    partition, computed with that segment's own variance."""
    rng = np.random.default_rng(1)
    y = np.concatenate(
        [rng.normal(3, 1.0, 40), rng.normal(0, 0.2, 60), rng.normal(1, 0.2, 60)]
    )
    trim = 0.10
    parts = baiperron.global_breaks(y, 3, trim=trim)
    seq = baiperron.sequential(y, parts, trim=trim)

    T = y.size
    h = int(np.ceil(trim * T))
    best = -np.inf
    bounds = [-1, *parts[1][0], T - 1]
    for a, b in zip(bounds[:-1], bounds[1:]):
        seg = y[a + 1 : b + 1]
        n = seg.size
        ssr0 = ((seg - seg.mean()) ** 2).sum()
        for k in range(h - 1, n - h):
            ssr1 = ((seg[: k + 1] - seg[: k + 1].mean()) ** 2).sum()
            ssr1 += ((seg[k + 1 :] - seg[k + 1 :].mean()) ** 2).sum()
            best = max(best, (n - 2) * (ssr0 - ssr1) / ssr1)
    assert seq[2] == pytest.approx(best, rel=1e-9)


def test_within_segment_variance_matters_when_a_quiet_segment_sits_by_noisy_ones():
    """The pooled-variance shortcut understates the test for a break inside a
    quiet stretch -- the error that hid DR2009's supF(3|2)."""
    rng = np.random.default_rng(2)
    y = np.concatenate(
        [rng.normal(3, 1.5, 40), rng.normal(0.6, 0.1, 50), rng.normal(0.2, 0.1, 50),
         rng.normal(3, 1.5, 40)]
    )
    parts = baiperron.global_breaks(y, 3, trim=0.10)
    seq = baiperron.sequential(y, parts, trim=0.10)
    T = y.size
    pooled = (parts[2][1] - parts[3][1]) / (parts[3][1] / (T - 4))
    assert seq[3] > 2 * pooled


def test_break_labels_are_the_last_observation_of_a_regime():
    y = pd.Series(
        np.concatenate([np.full(30, 1.0), np.full(30, 5.0)])
        + np.random.default_rng(3).normal(0, 0.05, 60),
        index=range(1900, 1960),
    )
    m = baiperron.fit(y, max_breaks=2, reps=None)
    assert m.break_labels(1) == [1929]
    assert m.regime_starts(1) == [1930]


def test_a_15_percent_trim_can_make_the_true_break_infeasible():
    """DR2009's first regime is 16 of 146 observations."""
    rng = np.random.default_rng(4)
    y = np.concatenate([rng.normal(2, 0.3, 16), rng.normal(0, 0.3, 130)])
    at_10 = baiperron.global_breaks(y, 1, trim=0.10)[1][0][0]
    at_15 = baiperron.global_breaks(y, 1, trim=0.15)[1][0][0]
    assert at_10 == 15
    assert at_15 >= int(np.ceil(0.15 * y.size)) - 1 > 15


def test_epoch_table_uses_log_growth_by_default():
    price = pd.Series([10.0, 20.0, 10.0, 20.0], index=range(2000, 2004))
    t = baiperron.epoch_table(price, [("all", 2000, 2003)])
    assert t.loc["all", "abs_growth_mean"] == pytest.approx(np.log(2.0))
    t_pct = baiperron.epoch_table(price, [("all", 2000, 2003)], log=False)
    assert t_pct.loc["all", "abs_growth_mean"] == pytest.approx((1.0 + 0.5 + 1.0) / 3)


# ---------------------------------------------------------------------------
# HLT: a variance break is not a persistence break
# ---------------------------------------------------------------------------

def test_ratio_statistic_rejects_on_a_pure_variance_break_but_wild_bootstrap_does_not():
    """White noise throughout -- constant persistence -- whose standard
    deviation falls sixteen-fold halfway.  The constant-variance critical values
    'find' a change in persistence; the wild bootstrap correctly does not."""
    # A single p-value under a true null is uniform, so judge rejection *rates*
    # over many independent series rather than one draw.
    rng = np.random.default_rng(5)
    T, n_series = 80, 14
    scale = np.where(np.arange(T) < T // 2, 16.0, 1.0)
    cv_i0 = hlt.critical_values(T, nulls=("I(0)",), levels=(0.05,), reps=300, seed=6).loc[
        ("I(0)", 0.05), "MSR"
    ]
    naive, robust = 0, 0
    for i in range(n_series):
        y = rng.standard_normal(T) * scale
        stat = hlt.statistics(hlt.k_sequence(y)["K"])["MSR"]
        naive += stat > cv_i0
        robust += hlt.wild_bootstrap(y, reps=120, seed=100 + i).loc["I(0)", "MSR"] < 0.05
    # Constant-variance critical values reject almost always; the true size is 5%.
    assert naive / n_series > 0.8
    # The wild bootstrap stays near its nominal size (allowing sampling slack).
    assert robust / n_series < 0.3


def test_wild_bootstrap_still_detects_a_real_persistence_change():
    """The robust test must keep power: I(1) then I(0), constant variance."""
    rng = np.random.default_rng(7)
    a = np.cumsum(rng.standard_normal(90))
    y = np.concatenate([a, a[-1] + 0.3 * rng.standard_normal(90)])
    w = hlt.wild_bootstrap(y, reps=300, seed=8)
    assert w.loc["I(0)", "MSR"] < 0.05


# ---------------------------------------------------------------------------
# Cointegration: the accounting identity
# ---------------------------------------------------------------------------

def _identity_panel(seed: int = 9, T: int = 360) -> pd.DataFrame:
    """A world with NO storage behaviour at all: stocks are a random walk, and
    use is a plain demand function of income and price."""
    rng = np.random.default_rng(seed)
    income = 50 + np.cumsum(rng.normal(0.1, 1.0, T))
    price = 20 + np.cumsum(rng.normal(0.0, 1.0, T))
    use = 100 + 2.0 * income - 3.0 * price + rng.normal(0, 1.0, T)
    stocks = 500 + np.cumsum(rng.normal(0, 3.0, T + 1))
    production = use + np.diff(stocks)              # the identity, exactly
    idx = pd.period_range("1980-01", periods=T, freq="M")
    return pd.DataFrame(
        {
            "storage": stocks[1:],
            "availability": stocks[:-1] + production,
            "income": income,
            "price": price,
        },
        index=idx,
    )


def test_identity_check_recovers_the_use_relation():
    panel = _identity_panel()
    out = ci.identity_check(panel, k_ar_diff=1)
    assert out["use_cointegrated_5%"]
    assert out["use_on_income"] == pytest.approx(2.0, abs=0.3)
    assert out["use_on_price"] == pytest.approx(-3.0, abs=0.3)


def test_four_variable_vecm_finds_cointegration_with_no_storage_behaviour():
    """The audit's central point.  Stocks here are a pure random walk -- nobody
    is arbitraging anything -- yet the four-variable system is cointegrated
    with an availability coefficient of -1, purely from the identity."""
    panel = _identity_panel()
    joh = ci.johansen(panel, k_ar_diff=1)
    assert joh.table["rejects_5%"].iloc[0]
    est = ci.vecm(panel, k_ar_diff=1)
    assert est.beta["availability"] == pytest.approx(-1.0, abs=0.1)
    # and the income/price coefficients are just the demand function
    assert est.beta["income"] == pytest.approx(2.0, abs=0.5)
    assert est.beta["price"] == pytest.approx(-3.0, abs=0.5)


def _non_identity_panel(seed: int = 4, T: int = 360) -> pd.DataFrame:
    """Stocks track income (x - 2y is stationary); production is a random walk
    unrelated to income or price, so use is NOT cointegrated with them and the
    one cointegrating vector is (1, 0, -2, 0), not the identity's (1, -1, *, *)."""
    rng = np.random.default_rng(seed)
    income = 50 + np.cumsum(rng.normal(0.1, 1.0, T + 1))
    price = 20 + np.cumsum(rng.normal(0.0, 1.0, T))
    stocks = 300 + 2.0 * income + rng.normal(0, 1.0, T + 1)
    production = 100 + np.cumsum(rng.normal(0, 1.0, T))
    idx = pd.period_range("1980-01", periods=T, freq="M")
    return pd.DataFrame(
        {
            "storage": stocks[1:],
            "availability": stocks[:-1] + production,
            "income": income[1:],
            "price": price,
        },
        index=idx,
    )


def test_identity_restriction_not_rejected_when_the_identity_drives_the_vector():
    out = ci.identity_restriction_test(_identity_panel(), k_ar_diff=1)
    assert out["p"] > 0.05
    assert out["beta_restricted"]["income"] == pytest.approx(2.0, abs=0.5)
    assert out["beta_restricted"]["price"] == pytest.approx(-3.0, abs=0.5)


def test_identity_restriction_rejected_when_the_vector_is_something_else():
    out = ci.identity_restriction_test(_non_identity_panel(), k_ar_diff=1)
    assert out["p"] < 0.01
    assert out["beta_unrestricted"]["income"] == pytest.approx(-2.0, abs=0.3)


def test_identity_restriction_test_matches_statsmodels_unrestricted_vector():
    panel = _identity_panel(seed=3)
    out = ci.identity_restriction_test(panel, k_ar_diff=2)
    est = ci.vecm(panel, k_ar_diff=2)
    for name in ("availability", "income", "price"):
        assert out["beta_unrestricted"][name] == pytest.approx(est.beta[name], rel=1e-6, abs=1e-6)


def test_vecm_defaults_to_the_unrestricted_constant():
    import inspect

    assert inspect.signature(ci.vecm).parameters["deterministic"].default == "co"


# ---------------------------------------------------------------------------
# The model at the calibration DR2009's figures use
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def dr2009_solution():
    from oilstorage.model.storage import StorageModel

    m = StorageModel(
        demand="growth", supply="restricted", cal=DR2009_FIGURES, n_a=90, n_exog=11,
        n_quad=5, a_min=0.5, a_max=2.2, exog_span=9.5, logy_span=0.5,
    )
    return m.solve(tol=1e-7, max_iter=600)


def test_dr2009_steady_state_matches_figure_6(dr2009_solution):
    from oilstorage.model.simulate import steady_state

    a_ss, x_ss = steady_state(dr2009_solution)
    assert a_ss == pytest.approx(1.275, abs=0.005)   # the figure's baseline
    assert x_ss == pytest.approx(0.0, abs=1e-3)      # which is a stockout
    assert a_ss ** -2 == pytest.approx(0.615, abs=0.005)  # the figure's price


def test_storage_turns_positive_from_a_stockout_after_a_growth_shock(dr2009_solution):
    """Figure 6c: no need for positive steady-state storage."""
    from oilstorage.model.simulate import _paths

    det = np.zeros((1, 6))
    det[0, 0] = DR2009_SHOCK
    path = _paths(dr2009_solution, det, 1.0)
    assert path["storage"][0, 0] == pytest.approx(0.0, abs=1e-9)
    assert 0.010 < path["storage"][0, 1] < 0.025       # paper: 0.021
    assert path["availability"][0, 1] == pytest.approx(1.165, abs=0.005)


def test_experiments_start_at_the_steady_state_by_default(dr2009_solution):
    from oilstorage.model.simulate import impulse_response, steady_state

    ir = impulse_response(dr2009_solution, T=8, reps=200, shock=DR2009_SHOCK)
    assert not ir.started_off_steady_state
    assert ir.a0 == pytest.approx(steady_state(dr2009_solution)[0])


def test_residual_measure_overstates_the_rise_in_dispersion(dr2009_solution):
    """Figure 8's measure mixes misfit with risk."""
    from oilstorage.model.simulate import volatility_path

    vp = volatility_path(dr2009_solution, T=30, reps=4000, shock=DR2009_SHOCK, seed=10)
    window = vp.loc[3:6]
    assert window["ratio"].max() > 1.3
    assert window["ratio"].max() > window["sd_ratio"].max()
    assert vp.attrs["off_grid_share"] < 0.02


# ---------------------------------------------------------------------------
# The replication, on the paper's window.  Needs the price data.
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def paper_window_price():
    try:
        from oilstorage.sources import ei_review

        return ei_review.real_annual(base_year=2007)["price_real"].loc[1861:2008]
    except Exception as exc:  # no network and no cache
        pytest.skip(f"price data unavailable: {exc}")


def test_table_1_replicates(paper_window_price):
    t = baiperron.epoch_table(
        paper_window_price,
        [("I", 1861, 1877), ("II", 1878, 1972), ("III", 1973, 2008)],
    )
    assert t["price_mean"].to_numpy() == pytest.approx([50.9, 17.2, 44.3], rel=0.01)
    assert t["abs_growth_mean"].to_numpy() == pytest.approx([0.390, 0.142, 0.215], abs=0.002)
    assert t["abs_growth_sd"].to_numpy() == pytest.approx([0.275, 0.137, 0.227], abs=0.002)


def test_table_3_replicates(paper_window_price):
    vol = baiperron.volatility(paper_window_price)
    m = baiperron.fit(vol, max_breaks=4, reps=None)
    assert m.break_labels(3) == [1878, 1934, 1972]
    seg = m.segment_means(3)
    assert seg["mean"].to_numpy() == pytest.approx([0.381, 0.195, 0.061, 0.221], abs=0.005)
    assert seg["t"].to_numpy() == pytest.approx([9.4, 9.1, 2.3, 8.2], abs=0.25)
    assert m.sup_f.loc[[1, 2, 3]].to_numpy() == pytest.approx([22.70, 14.61, 15.97], rel=0.02)
    assert m.sequential.loc[[2, 3, 4]].to_numpy() == pytest.approx([6.39, 32.07, 3.30], rel=0.07)


def test_table_2_mean_statistics_replicate(paper_window_price):
    early = hlt.statistics(hlt.k_sequence(paper_window_price.loc[1861:1965].to_numpy())["K"])
    late = hlt.statistics(hlt.k_sequence(paper_window_price.loc[1881:2008].to_numpy())["K"])
    assert early["MSR"] == pytest.approx(125.52, rel=0.02)
    assert early["MER"] == pytest.approx(261.75, rel=0.03)
    assert late["MS"] == pytest.approx(35.60, rel=0.03)
