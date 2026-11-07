"""Tests for the econometric estimators.

These check the properties the estimators are supposed to have, on data with a
known answer, rather than pinning numbers from a particular run.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from oilstorage.econ import baiperron, hlt


# ---------------------------------------------------------------------------
# HLT change-in-persistence
# ---------------------------------------------------------------------------

def _switching_series(n0: int, n1: int, kind: str, seed: int = 0) -> pd.Series:
    """Build a series that is I(0) then I(1), or the reverse."""
    rng = np.random.default_rng(seed)
    a = rng.standard_normal(n0)
    b = rng.standard_normal(n1)
    if kind == "I(0)->I(1)":
        y = np.concatenate([a, a[-1] + np.cumsum(b)])
    else:
        y = np.concatenate([np.cumsum(a), np.cumsum(a)[-1] + b])
    return pd.Series(y, index=range(1900, 1900 + n0 + n1))


def test_k_ratio_points_the_right_way_for_i0_then_i1():
    y = _switching_series(80, 80, "I(0)->I(1)", seed=1)
    stats = hlt.statistics(hlt.k_sequence(y.to_numpy())["K"])
    # The forward statistics should dominate their reciprocals.
    assert stats["MX"] > stats["MXR"]
    assert stats["MS"] > stats["MSR"]


def test_k_ratio_points_the_right_way_for_i1_then_i0():
    y = _switching_series(80, 80, "I(1)->I(0)", seed=2)
    stats = hlt.statistics(hlt.k_sequence(y.to_numpy())["K"])
    assert stats["MXR"] > stats["MX"]
    assert stats["MSR"] > stats["MS"]


def test_change_point_lands_near_the_true_break():
    n0 = 90
    y = _switching_series(n0, 90, "I(0)->I(1)", seed=3)
    seq = hlt.k_sequence(y.to_numpy())
    pos = hlt.change_point(seq, "I(0)->I(1)")
    assert abs(pos - n0) < 0.25 * len(y)


def test_wald_statistic_separates_i0_from_i1():
    rng = np.random.default_rng(4)
    j_i0 = np.mean([hlt.wald_higher_trends(rng.standard_normal(150)) for _ in range(12)])
    j_i1 = np.mean(
        [hlt.wald_higher_trends(np.cumsum(rng.standard_normal(150))) for _ in range(12)]
    )
    # J is the device HLT use to tell the two nulls apart, so it must.
    assert j_i1 > j_i0


def test_critical_values_rise_with_confidence_level():
    cv = hlt.critical_values(60, levels=(0.10, 0.05), reps=60, seed=5)
    for null in ("I(0)", "I(1)"):
        assert cv.loc[(null, 0.01 if False else 0.05), "MX"] >= cv.loc[(null, 0.10), "MX"]


def test_statistics_are_finite_and_consistent():
    y = _switching_series(60, 60, "I(0)->I(1)", seed=6)
    res = hlt.run(y, reps=40, seed=7)
    assert all(np.isfinite(v) for v in res.stats.values())
    assert res.stats["MSM"] == max(res.stats["MS"], res.stats["MSR"])
    assert res.stats["MXM"] == max(res.stats["MX"], res.stats["MXR"])
    lo, hi = res.kim_ci("I(0)->I(1)")
    assert lo <= res.break_label("I(0)->I(1)") <= hi


# ---------------------------------------------------------------------------
# Bai-Perron
# ---------------------------------------------------------------------------

def test_dp_finds_a_single_known_mean_shift():
    rng = np.random.default_rng(10)
    y = np.concatenate([rng.normal(0, 0.3, 100), rng.normal(3, 0.3, 100)])
    parts = baiperron.global_breaks(y, 2, trim=0.15)
    assert abs(parts[1][0][0] - 99) <= 3


def test_dp_finds_two_known_mean_shifts():
    rng = np.random.default_rng(11)
    y = np.concatenate(
        [rng.normal(0, 0.25, 80), rng.normal(2, 0.25, 80), rng.normal(0, 0.25, 80)]
    )
    parts = baiperron.global_breaks(y, 3, trim=0.1)
    found = sorted(parts[2][0])
    assert abs(found[0] - 79) <= 4 and abs(found[1] - 159) <= 4


def test_ssr_falls_monotonically_in_the_number_of_breaks():
    rng = np.random.default_rng(12)
    y = np.concatenate([rng.normal(0, 1, 70), rng.normal(2, 1, 70)])
    parts = baiperron.global_breaks(y, 4, trim=0.1)
    ssrs = [parts[m][1] for m in sorted(parts)]
    assert all(b <= a + 1e-9 for a, b in zip(ssrs, ssrs[1:]))


def test_dp_matches_brute_force_for_one_break():
    rng = np.random.default_rng(13)
    y = np.concatenate([rng.normal(0, 1, 40), rng.normal(1.5, 1, 40)])
    h = max(2, int(np.ceil(0.15 * y.size)))
    best, best_ssr = None, np.inf
    for k in range(h - 1, y.size - h):
        s = ((y[: k + 1] - y[: k + 1].mean()) ** 2).sum()
        s += ((y[k + 1 :] - y[k + 1 :].mean()) ** 2).sum()
        if s < best_ssr:
            best, best_ssr = k, s
    parts = baiperron.global_breaks(y, 1, trim=0.15)
    assert parts[1][0][0] == best
    assert parts[1][1] == pytest.approx(best_ssr, rel=1e-10)


def test_supf_is_large_with_a_break_and_small_without():
    rng = np.random.default_rng(14)
    with_break = np.concatenate([rng.normal(0, 0.3, 80), rng.normal(2, 0.3, 80)])
    without = rng.normal(0, 0.3, 160)
    f_with = baiperron.fit(pd.Series(with_break), max_breaks=2, reps=None).sup_f[1]
    f_without = baiperron.fit(pd.Series(without), max_breaks=2, reps=None).sup_f[1]
    assert f_with > 10 * f_without


def test_volatility_measure_matches_its_definition():
    rng = np.random.default_rng(15)
    price = pd.Series(
        100 * np.exp(np.cumsum(rng.normal(0, 0.1, 60))), index=range(1950, 2010)
    )
    vol = baiperron.volatility(price)
    g = np.log(price).diff().dropna()
    data = pd.concat([g.rename("g"), g.shift(1).rename("lag")], axis=1).dropna()
    X = np.column_stack([np.ones(len(data)), data["lag"]])
    beta, *_ = np.linalg.lstsq(X, data["g"], rcond=None)
    expected = np.abs(data["g"].to_numpy() - X @ beta)
    assert np.allclose(vol.to_numpy(), expected)
    assert (vol >= 0).all()


def test_break_date_ci_brackets_the_estimate_and_widens_for_small_shifts():
    rng = np.random.default_rng(16)
    big = np.concatenate([rng.normal(0, 0.3, 90), rng.normal(3.0, 0.3, 90)])
    small = np.concatenate([rng.normal(0, 0.3, 90), rng.normal(0.4, 0.3, 90)])
    widths = []
    for y in (big, small):
        parts = baiperron.global_breaks(y, 1, trim=0.15)
        pos = parts[1][0]
        (lo, hi), = baiperron.break_date_ci(y, pos, reps=2000)
        assert lo <= pos[0] <= hi
        widths.append(hi - lo)
    assert widths[1] > widths[0]  # a smaller shift is harder to date


def test_selection_rules_disagree_in_the_documented_way():
    """Early and late regimes alike: the sequential rule should understate."""
    rng = np.random.default_rng(17)
    y = pd.Series(
        np.concatenate(
            [rng.normal(1.0, 0.2, 60), rng.normal(0.2, 0.2, 60), rng.normal(1.0, 0.2, 60)]
        )
    )
    model = baiperron.fit(y, max_breaks=4, trim=0.15, reps=80, seed=18)
    assert model.select(rule="last_significant") >= model.select(rule="sequential")
