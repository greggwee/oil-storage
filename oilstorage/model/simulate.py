"""Simulation, impulse responses and volatility accounting (DR2009 Section 5).

Three experiments, all run on a converged :class:`~oilstorage.model.storage.Solution`.

**Impulse responses** (DR2009 Figures 5 and 6).  Run the system for ``T``
periods drawing shocks each period, average over replications, and call that
the baseline.  Repeat with one change -- a three-standard-deviation positive
income shock in period ``shock_period`` -- and report the difference.  The two
runs share their random draws (common random numbers), so the difference
isolates the shock and a few thousand replications give a cleaner answer than
a hundred thousand independent ones would.

**Storage amplification** (DR2009 Figure 7).  The same shock, with the
equilibrium storage rule versus storage forced to zero.  The paper's claim here
is modest in the price *level* -- "a slightly higher equilibrium price relative
to the no-storage case" -- and the informative output is the sign of the
storage response.

**Volatility accounting** (DR2009 Figure 8).  The paper's quantitative claim.
Its volatility measure is the one it applies to the actual price data in
Section 2: regress the growth rate of price on its own lag and take the
absolute residual.  Computed per replication and averaged period by period
after a growth shock, DR2009 report that storage roughly doubles volatility in
the periods right after the shock.

Two things to know about that measure, both verified in
``docs/replication-audit.md``:

* It mixes risk with path shape.  Without storage the post-shock price path is
  exactly geometric, so an AR(1) fits it and the residual is pure noise.
  Storage bends the path away from AR(1) form, and the misfit shows up as
  "volatility" even though it is perfectly predictable.  :func:`volatility_path`
  therefore also reports the cross-sectional standard deviation of price growth
  -- the dispersion an agent actually faces -- which rises by 1.05-1.4x where
  the residual measure rises by up to 1.8x.
* It reproduces the paper only at the calibration the paper's figures use
  (:data:`oilstorage.config.DR2009_FIGURES`) and from the steady state.

Where experiments start
-----------------------
Every experiment starts at the deterministic steady state unless ``a0`` says
otherwise.  In several cells that steady state has zero storage -- the paper's
own simulations start there too (its Figures 5c and 6c begin at zero).  The
mechanism does not need positive steady-state storage: after a growth shock
under restricted supply the price is expected to keep rising, and storage turns
positive from zero.

Reading the output
------------------
Everything is in *effective* (income-normalised) units, which is how the model
is written and is initially counter-intuitive: a positive income shock makes
effective availability *fall*, because the same barrels must serve a larger
economy, and the price rises for exactly that reason.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .storage import Solution

__all__ = [
    "steady_state",
    "SimulationResult",
    "impulse_response",
    "volatility_accounting",
    "shock_amplification",
    "volatility_path",
    "off_grid_share",
    "implied_curve",
]


def _mean_state(sol: Solution, reps: int) -> dict[str, np.ndarray]:
    return {n: np.full(reps, sol.model.exog_mean(n)) for n in sol.exog_names}


def implied_curve(
    sol: Solution,
    *,
    T: int = 300,
    reps: int = 200,
    burn: int = 40,
    seed: int = 20230301,
) -> dict[str, np.ndarray]:
    """Simulate the model and express it in Bouchouev's coordinates.

    Returns ``(reps, T - burn)`` arrays of

    ``util``        storage as a share of capacity
    ``spread``      the deferred time spread (first contract less second),
                    positive in backwardation
    ``spread_pct``  the same, as a share of the spot price
    ``price``       the spot price

    plus ``off_grid_share``.  These are what the squeeze model is fitted to in
    the data, so anything in :mod:`oilstorage.model.squeeze` can be run on a
    structural cell: :func:`~oilstorage.model.squeeze.fit_ou` gives the ``k``
    that cell implies, :func:`~oilstorage.model.squeeze.fit_flow` its flow
    persistence, and :func:`~oilstorage.model.squeeze.curve_moments` the shape
    of its spread curve.
    """
    m = sol.model
    if m.x_max is None:
        raise ValueError("implied_curve needs a model with a capacity x_max")
    a0, _ = steady_state(sol)
    rng = np.random.default_rng(seed)
    paths = _paths(sol, rng.standard_normal((reps, T)) * m.shock_sd, a0)
    keep = slice(burn, None)
    a = paths["availability"][:, keep]
    exog = {n: paths[n][:, keep].ravel() for n in sol.exog_names}
    spread = sol.spread_at(a.ravel(), **exog).reshape(a.shape)
    price = paths["price"][:, keep]
    return {
        "util": paths["storage"][:, keep] / m.x_max,
        "spread": spread,
        "spread_pct": spread / price,
        "price": price,
        "off_grid_share": off_grid_share(sol, paths),
    }


def steady_state(sol: Solution, *, tol: float = 1e-12, max_iter: int = 500) -> tuple[float, float]:
    """Deterministic steady state ``(a*, x*)`` at the mean exogenous state."""
    m = sol.model
    state = {n: np.array([m.exog_mean(n)]) for n in sol.exog_names}
    z = float(np.broadcast_to(np.asarray(m.effective_supply(state), dtype=float), (1,))[0])
    nxt = m.exog_next(state, np.array([0.0]))
    g = float(np.broadcast_to(m.growth_factor(state, nxt, np.array([0.0])), (1,))[0])
    a = (z + 0.1) / g
    for _ in range(max_iter):
        x = float(sol.storage_at(np.array([a]), **state)[0])
        a_new = (x + z) / g
        if abs(a_new - a) < tol:
            a = a_new
            break
        a = a_new
    x = float(sol.storage_at(np.array([a]), **state)[0])
    return a, x


def _start_availability(sol: Solution, a0: float | None) -> tuple[float, bool]:
    """Starting availability: the deterministic steady state unless overridden.

    Returns ``(a0, off_steady_state)``.  The steady state is used even when it
    is a stockout, because that is where DR2009's own experiments start and the
    amplification mechanism operates from there.
    """
    a_ss, _ = steady_state(sol)
    if a0 is None:
        return a_ss, False
    return float(a0), bool(abs(float(a0) - a_ss) > 1e-9)


def off_grid_share(sol: Solution, paths: dict[str, np.ndarray]) -> float:
    """Largest share of simulated states falling outside any solution grid.

    The solution is only defined on its grid; beyond it the exogenous states
    are clamped and availability is extrapolated linearly.  This matters most
    in the growth/restricted cell, where log relative income is a random walk
    and a long simulation will leave any bounded grid.  Treat results with a
    share above a few percent as unreliable and widen the grid or shorten the
    horizon.
    """
    worst = 0.0
    a = paths["availability"]
    worst = max(worst, float(((a < sol.a_grid[0]) | (a > sol.a_grid[-1])).mean()))
    for name, grid in zip(sol.exog_names, sol.exog_grids):
        v = paths[name]
        worst = max(worst, float(((v < grid[0]) | (v > grid[-1])).mean()))
    return worst


@dataclass
class SimulationResult:
    """Mean paths for the baseline and shocked runs, plus the difference."""

    baseline: pd.DataFrame
    shocked: pd.DataFrame
    model_label: str
    shock_sd_multiple: float
    shock_period: int
    reps: int
    a0: float
    started_off_steady_state: bool

    @property
    def irf(self) -> pd.DataFrame:
        """Shocked minus baseline, in levels."""
        return self.shocked - self.baseline

    @property
    def irf_pct(self) -> pd.DataFrame:
        """Shocked relative to baseline, in percent."""
        return 100.0 * (self.shocked / self.baseline - 1.0)

    def storage_direction(self, window: int = 8) -> str:
        """Whether storage rises or falls in the periods after the shock.

        A shock drawn in period ``k`` moves the state from ``k+1`` onward, so
        the window opens at ``k+1``.
        """
        resp = self.irf["storage"].iloc[self.shock_period : self.shock_period + window]
        total = float(resp.sum())
        if abs(total) < 1e-6:
            return "no response (stocked out throughout)"
        return (
            "accumulates (speculative, amplifying)"
            if total > 0
            else "releases (classic smoothing)"
        )


def _paths(sol: Solution, shocks: np.ndarray, a0: float) -> dict[str, np.ndarray]:
    """Propagate the system given a ``(reps, T)`` array of shocks."""
    m = sol.model
    reps, T = shocks.shape
    a = np.full(reps, float(a0))
    state = _mean_state(sol, reps)

    keys = ("availability", "price", "storage", "production")
    out = {k: np.empty((reps, T)) for k in keys}
    for n in sol.exog_names:
        out[n] = np.empty((reps, T))

    for t in range(T):
        x = sol.storage_at(a, **state)
        p = np.maximum(a - x, 1e-12) ** (-m.cal.gamma)
        out["availability"][:, t] = a
        out["storage"][:, t] = x
        out["price"][:, t] = p
        for n in sol.exog_names:
            out[n][:, t] = state[n]

        # Production for t+1 is chosen now, from the current state.
        z_next = np.broadcast_to(
            np.asarray(m.effective_supply(state), dtype=float), (reps,)
        )
        out["production"][:, t] = z_next

        eps = shocks[:, t]
        nxt = m.exog_next(state, eps)
        g = m.growth_factor(state, nxt, eps)
        a = (x + z_next) / g
        state = nxt
    return out


def _no_storage_path(sol: Solution, shocks: np.ndarray, a0: float) -> np.ndarray:
    """Price path with storage forced to zero -- the counterfactual."""
    m = sol.model
    reps, T = shocks.shape
    a = np.full(reps, float(a0))
    state = _mean_state(sol, reps)
    price = np.empty((reps, T))
    for t in range(T):
        price[:, t] = np.maximum(a, 1e-12) ** (-m.cal.gamma)
        z_next = np.broadcast_to(
            np.asarray(m.effective_supply(state), dtype=float), (reps,)
        )
        eps = shocks[:, t]
        nxt = m.exog_next(state, eps)
        g = m.growth_factor(state, nxt, eps)
        a = z_next / g
        state = nxt
    return price


def impulse_response(
    sol: Solution,
    *,
    T: int = 30,
    reps: int = 20_000,
    shock_period: int = 2,
    shock_sd_multiple: float = 3.0,
    shock: float | None = None,
    a0: float | None = None,
    seed: int = 20090405,
) -> SimulationResult:
    """DR2009's experiment: a 3-sd income shock against a no-shock baseline.

    ``shock_period`` is 1-indexed, matching the paper's "in period 2 there
    occurs a three standard deviation positive shock".  The shock moves the
    state from the following period onward.

    ``a0`` overrides the starting availability, which otherwise is the
    deterministic steady state; ``started_off_steady_state`` records an
    override.  ``shock`` overrides the size of the shock in the units of the
    income state (DR2009's Figure 6 uses 0.09 in the growth rate).
    """
    m = sol.model
    start, off_ss = _start_availability(sol, a0)
    rng = np.random.default_rng(seed)
    shocks = rng.standard_normal((reps, T)) * m.shock_sd

    size = shock if shock is not None else shock_sd_multiple * m.shock_sd
    base = _paths(sol, shocks, start)
    bumped = shocks.copy()
    bumped[:, shock_period - 1] += size
    shocked = _paths(sol, bumped, start)

    idx = pd.RangeIndex(1, T + 1, name="period")
    cols = ["availability", "price", "storage", "production", *sol.exog_names]
    return SimulationResult(
        baseline=pd.DataFrame({k: base[k].mean(axis=0) for k in cols}, index=idx),
        shocked=pd.DataFrame({k: shocked[k].mean(axis=0) for k in cols}, index=idx),
        model_label=m.label,
        shock_sd_multiple=shock_sd_multiple,
        shock_period=shock_period,
        reps=reps,
        a0=start,
        started_off_steady_state=off_ss,
    )


def volatility_accounting(
    sol: Solution,
    *,
    T: int = 400,
    reps: int = 400,
    burn: int = 100,
    a0: float | None = None,
    seed: int = 20090406,
) -> dict[str, float]:
    """Unconditional price volatility with and without storage.

    Note what this does *not* test.  Smoothing availability lowers the
    unconditional variance of price in every cell of the 2x2, so a ratio below
    one here is expected throughout and is not evidence against the paper.
    DR2009's claim is conditional on a growth shock -- see
    :func:`volatility_path`.
    """
    m = sol.model
    start, _ = _start_availability(sol, a0)
    rng = np.random.default_rng(seed)
    shocks = rng.standard_normal((reps, T)) * m.shock_sd

    with_storage = _paths(sol, shocks, start)
    p_with = with_storage["price"][:, burn:]
    x_with = with_storage["storage"][:, burn:]
    p_without = _no_storage_path(sol, shocks, start)[:, burn:]

    def vol(p: np.ndarray) -> float:
        return float(np.diff(np.log(p), axis=1).std(ddof=1))

    def ac1(p: np.ndarray) -> float:
        lp = np.log(p)
        lp = lp - lp.mean(axis=1, keepdims=True)
        num = (lp[:, 1:] * lp[:, :-1]).sum(axis=1)
        den = (lp ** 2).sum(axis=1)
        return float(np.mean(np.divide(num, den, out=np.zeros_like(num), where=den > 0)))

    v_with, v_without = vol(p_with), vol(p_without)
    return {
        "model": m.label,
        "a0": start,
        "vol_with_storage": v_with,
        "vol_without_storage": v_without,
        "ratio": v_with / v_without if v_without else np.nan,
        "ac1_log_price": ac1(p_with),
        "stockout_frequency": float((x_with <= 1e-8).mean()),
        "mean_storage": float(x_with.mean()),
        "off_grid_share": off_grid_share(sol, with_storage),
    }


def shock_amplification(
    sol: Solution,
    *,
    T: int = 30,
    reps: int = 20_000,
    shock_period: int = 2,
    shock_sd_multiple: float = 3.0,
    shock: float | None = None,
    a0: float | None = None,
    window: int = 10,
    seed: int = 20090407,
) -> dict[str, float]:
    """DR2009 Figure 7: the shock's price path with storage versus without."""
    m = sol.model
    start, off_ss = _start_availability(sol, a0)
    rng = np.random.default_rng(seed)
    base_shocks = rng.standard_normal((reps, T)) * m.shock_sd
    bumped = base_shocks.copy()
    bumped[:, shock_period - 1] += (
        shock if shock is not None else shock_sd_multiple * m.shock_sd
    )

    p_base = _paths(sol, base_shocks, start)
    p_shock = _paths(sol, bumped, start)
    n_base = _no_storage_path(sol, base_shocks, start)
    n_shock = _no_storage_path(sol, bumped, start)

    lo, hi = shock_period, min(shock_period + window, T)
    with_resp = (
        np.log(p_shock["price"]).mean(axis=0) - np.log(p_base["price"]).mean(axis=0)
    )[lo:hi]
    without_resp = (
        np.log(n_shock).mean(axis=0) - np.log(n_base).mean(axis=0)
    )[lo:hi]
    x_resp = (
        p_shock["storage"].mean(axis=0) - p_base["storage"].mean(axis=0)
    )[lo:hi]

    cum_with, cum_without = float(with_resp.sum()), float(without_resp.sum())
    return {
        "model": m.label,
        "a0": start,
        "started_off_steady_state": off_ss,
        "peak_price_response_with_storage": float(np.max(np.abs(with_resp))),
        "peak_price_response_no_storage": float(np.max(np.abs(without_resp))),
        "cumulative_price_response_with_storage": cum_with,
        "cumulative_price_response_no_storage": cum_without,
        "ratio": cum_with / cum_without if cum_without else np.nan,
        "storage_amplifies_level": bool(abs(cum_with) > abs(cum_without)),
        "cumulative_storage_response": float(x_resp.sum()),
        "storage_direction": (
            "accumulates (speculative)" if x_resp.sum() > 0 else "releases (smoothing)"
        ),
    }


def volatility_path(
    sol: Solution,
    *,
    T: int = 30,
    reps: int = 20_000,
    shock_period: int = 1,
    shock_sd_multiple: float = 3.0,
    shock: float | None = None,
    a0: float | None = None,
    seed: int = 20090408,
) -> pd.DataFrame:
    """DR2009 Figure 8: per-period price volatility, with and without storage.

    Two measures, side by side:

    ``with_storage`` / ``no_storage`` / ``ratio``
        DR2009's own measure: within each replication regress the growth rate
        of price on its lag and take the absolute residual, then average across
        replications period by period.
    ``sd_with`` / ``sd_no`` / ``sd_ratio``
        The cross-sectional standard deviation of price growth in each period
        -- the dispersion an agent actually faces, free of the AR(1) fit.

    The two disagree in size.  Storage bends the post-shock path away from the
    geometric form an AR(1) fits exactly, so part of the first ratio is
    predictable misfit rather than risk; the second is the cleaner statement.

    The shock is drawn in ``shock_period`` (1 by default, so the run opens with
    it, as the paper's does) and moves the state from the next period on.
    """
    m = sol.model
    start, off_ss = _start_availability(sol, a0)
    rng = np.random.default_rng(seed)
    shocks = rng.standard_normal((reps, T)) * m.shock_sd
    shocks[:, shock_period - 1] += (
        shock if shock is not None else shock_sd_multiple * m.shock_sd
    )

    paths = _paths(sol, shocks, start)
    p_with = paths["price"]
    p_without = _no_storage_path(sol, shocks, start)

    def abs_resid(p: np.ndarray) -> np.ndarray:
        """Per-replication AR(1) residuals of price growth, absolute value."""
        g = np.diff(np.log(p), axis=1)
        y, x = g[:, 1:], g[:, :-1]
        xbar = x.mean(axis=1, keepdims=True)
        ybar = y.mean(axis=1, keepdims=True)
        sxx = ((x - xbar) ** 2).sum(axis=1, keepdims=True)
        sxy = ((x - xbar) * (y - ybar)).sum(axis=1, keepdims=True)
        slope = np.divide(sxy, sxx, out=np.zeros_like(sxy), where=sxx > 0)
        resid = y - (ybar + slope * (x - xbar))
        pad = np.full((p.shape[0], 2), np.nan)  # two periods lost to lags
        return np.hstack([pad, np.abs(resid)])

    with np.errstate(invalid="ignore"):
        v_with = np.nanmean(abs_resid(p_with), axis=0)
        v_without = np.nanmean(abs_resid(p_without), axis=0)
    out = pd.DataFrame(
        {"with_storage": v_with, "no_storage": v_without},
        index=pd.RangeIndex(1, T + 1, name="period"),
    )
    out["ratio"] = out["with_storage"] / out["no_storage"]

    # True dispersion: cross-sectional sd of price growth, period by period.
    pad1 = np.full(1, np.nan)
    sd_with = np.concatenate([pad1, np.diff(np.log(p_with), axis=1).std(axis=0, ddof=1)])
    sd_no = np.concatenate([pad1, np.diff(np.log(p_without), axis=1).std(axis=0, ddof=1)])
    out["sd_with"] = sd_with
    out["sd_no"] = sd_no
    with np.errstate(invalid="ignore", divide="ignore"):
        out["sd_ratio"] = sd_with / sd_no

    out.attrs["model"] = m.label
    out.attrs["a0"] = start
    out.attrs["started_off_steady_state"] = off_ss
    out.attrs["shock_period"] = shock_period
    out.attrs["off_grid_share"] = off_grid_share(sol, paths)
    return out
