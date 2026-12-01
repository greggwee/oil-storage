"""Bouchouev's stylised model of the squeeze, and a regime-conditional version.

The model (*Virtual Barrels*, sec. 3.3)
---------------------------------------
Inventories ``x`` -- best measured as capacity utilisation, which is stationary
where raw stocks are not -- follow a mean-reverting Ornstein-Uhlenbeck process

    dx = k (xbar - x) dt + sigma dz                                   (3.7)

and the futures time spread is priced as a derivative on them.  At the expiry of
the front contract the carry trade either completes, paying minus the cost of
storage ``C``, or it cannot: with no inventory the short is squeezed and the
spread explodes upward, with no spare capacity the long is squeezed and it
explodes downward.  Representing the two squeezes as point masses at the
boundaries gives the spread before expiry as

    s(x, t) = p(x, t; Xmin, T) - p(x, t; Xmax, T) - C                 (3.12)

where ``p`` is the transition density of the inventory process: the spread is
the *relative probability of an upside versus a downside squeeze*, net of carry.
For the OU process ``p`` is Gaussian with

    mean      xbar + (x - xbar) exp(-k tau)
    variance  sigma^2 (1 - exp(-2 k tau)) / (2 k)                     (3.13-3.15)

What this module adds
---------------------
* **Finite squeeze sizes.**  The book's boundary payoffs are unit Dirac masses.
  :func:`squeeze_spread` scales them by ``amp_low`` and ``amp_high``, so the size
  of each squeeze is estimated rather than assumed.  A structural storage model
  delivers exactly this form with finite, model-determined sizes -- see
  :meth:`oilstorage.model.storage.Solution.spread_decomposition`.
* **Estimation.**  :func:`fit_ou` recovers ``(k, xbar, sigma)`` from an observed
  inventory series; :func:`fit_squeeze` fits the spread curve.  Fitting the two
  separately is deliberate: it asks whether the inventory dynamics you can
  *measure* are the ones the futures curve *prices*.
* **Regimes.**  :func:`by_regime` repeats both fits on sub-samples.  This is the
  bridge to Dvir and Rogoff: ``k`` is the speed at which supply and demand
  rebalance inventories, which is what their supply regime governs.  Flexible
  supply should mean fast reversion and a contained spread curve; restricted
  supply slow reversion and a wider one (the book's Fig. 3.6 shows the same
  comparative static for ``k``).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import least_squares, lsq_linear

__all__ = [
    "ou_moments",
    "ou_density",
    "squeeze_spread",
    "OUFit",
    "fit_ou",
    "SqueezeFit",
    "fit_squeeze",
    "FlowFit",
    "fit_flow",
    "fit_boundary_curve",
    "apply_boundary_curve",
    "curve_moments",
    "by_regime",
]


# ---------------------------------------------------------------------------
# The process and the pricing formula
# ---------------------------------------------------------------------------

def ou_moments(x, tau: float, k: float, sigma: float, xbar: float):
    """Mean and variance of ``x(T)`` given ``x(t) = x``, ``tau = T - t``."""
    x = np.asarray(x, dtype=float)
    if k > 1e-12:
        decay = np.exp(-k * tau)
        var = sigma ** 2 * (1.0 - np.exp(-2.0 * k * tau)) / (2.0 * k)
    else:  # no mean reversion: arithmetic Brownian motion
        decay = 1.0
        var = sigma ** 2 * tau
    return xbar + (x - xbar) * decay, var


def ou_density(x, x_T, tau: float, k: float, sigma: float, xbar: float):
    """Transition density ``p(x, t; x_T, T)`` of the OU process (eq. 3.13)."""
    mean, var = ou_moments(x, tau, k, sigma, xbar)
    return np.exp(-((np.asarray(x_T, dtype=float) - mean) ** 2) / (2.0 * var)) / np.sqrt(
        2.0 * np.pi * var
    )


def squeeze_spread(
    x,
    tau: float,
    k: float,
    sigma: float,
    xbar: float,
    C: float = 0.0,
    *,
    x_min: float = 0.0,
    x_max: float = 1.0,
    amp_low: float = 1.0,
    amp_high: float = 1.0,
):
    """The futures spread as a function of inventories (eq. 3.16).

    Positive values are backwardation.  ``amp_low`` and ``amp_high`` are the
    sizes of the upside and downside squeeze; both equal to one reproduces the
    book's formula.
    """
    return (
        amp_low * ou_density(x, x_min, tau, k, sigma, xbar)
        - amp_high * ou_density(x, x_max, tau, k, sigma, xbar)
        - C
    )


# ---------------------------------------------------------------------------
# Estimating the inventory process
# ---------------------------------------------------------------------------

@dataclass
class OUFit:
    """Ornstein-Uhlenbeck parameters estimated from an inventory series."""

    k: float            # speed of mean reversion, per unit of ``dt``'s time unit
    xbar: float         # long-run level
    sigma: float        # diffusion coefficient
    b: float            # AR(1) coefficient at the sampling interval
    resid_sd: float     # sd of the AR(1) innovation
    dt: float
    n: int
    ci: dict = field(default_factory=dict)

    @property
    def half_life(self) -> float:
        """Half-life of a deviation, in the time unit of ``dt``."""
        return float(np.log(2.0) / self.k) if self.k > 0 else float("inf")

    @property
    def stationary_sd(self) -> float:
        return float(self.sigma / np.sqrt(2.0 * self.k)) if self.k > 0 else float("inf")


def _ar1(x: np.ndarray) -> tuple[float, float, float, int]:
    """Pooled AR(1) on a 1-D path or a (paths, time) panel."""
    x = np.atleast_2d(np.asarray(x, dtype=float))
    y, lag = x[:, 1:].ravel(), x[:, :-1].ravel()
    ok = np.isfinite(y) & np.isfinite(lag)
    y, lag = y[ok], lag[ok]
    X = np.column_stack([np.ones(lag.size), lag])
    (a, b), *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ np.array([a, b])
    return float(a), float(b), float(resid.std(ddof=2)), int(y.size)


def fit_ou(x, *, dt: float = 1.0 / 52.0, boot: int = 0, seed: int = 0) -> OUFit:
    """Estimate ``(k, xbar, sigma)`` by the exact discretisation of the OU process.

    ``x(t+dt) = xbar (1-b) + b x(t) + e`` with ``b = exp(-k dt)``, so the AR(1)
    coefficient gives ``k`` and the innovation variance gives ``sigma``.

    ``x`` may be one path or a ``(paths, time)`` array, in which case the
    regression is pooled.  ``boot > 0`` adds parametric-bootstrap 95% intervals
    for ``k`` and the half-life.  Note the AR(1) coefficient is biased downward
    in short samples, so ``k`` is biased *up*: half-lives from a few years of
    weekly data are lower bounds.
    """
    a, b, s, n = _ar1(x)
    if not 0.0 < b < 1.0:
        # A unit root or an oscillating series has no OU representation.
        return OUFit(k=0.0 if b >= 1.0 else np.nan, xbar=np.nan, sigma=s / np.sqrt(dt),
                     b=b, resid_sd=s, dt=dt, n=n)
    k = -np.log(b) / dt
    fit = OUFit(
        k=float(k),
        xbar=float(a / (1.0 - b)),
        sigma=float(s * np.sqrt(2.0 * k / (1.0 - b ** 2))),
        b=b,
        resid_sd=s,
        dt=dt,
        n=n,
    )
    if boot:
        rng = np.random.default_rng(seed)
        length = np.atleast_2d(np.asarray(x)).shape[1]
        ks = []
        for _ in range(boot):
            path = np.empty(length)
            path[0] = fit.xbar + rng.standard_normal() * s / np.sqrt(1.0 - b ** 2)
            shocks = rng.standard_normal(length - 1) * s
            for t in range(1, length):
                path[t] = a + b * path[t - 1] + shocks[t - 1]
            _, bb, _, _ = _ar1(path)
            if 0.0 < bb < 1.0:
                ks.append(-np.log(bb) / dt)
        if ks:
            lo, hi = np.quantile(ks, [0.025, 0.975])
            fit.ci = {
                "k": (float(lo), float(hi)),
                "half_life": (float(np.log(2.0) / hi), float(np.log(2.0) / lo)),
            }
    return fit


# ---------------------------------------------------------------------------
# Fitting the spread curve
# ---------------------------------------------------------------------------

@dataclass
class SqueezeFit:
    """A fitted squeeze curve."""

    params: dict
    r2: float
    rank_corr: float
    n: int
    mode: str

    def predict(self, x):
        p = self.params
        mean = p["xbar"] + (np.asarray(x, dtype=float) - p["xbar"]) * p["decay"]
        dens = lambda b: np.exp(-((b - mean) ** 2) / (2.0 * p["width"] ** 2)) / (  # noqa: E731
            np.sqrt(2.0 * np.pi) * p["width"]
        )
        return p["amp_low"] * dens(p["x_min"]) - p["amp_high"] * dens(p["x_max"]) - p["C"]

    def steepness(self, lo: float, hi: float) -> float:
        """Fitted spread at utilisation ``lo`` minus that at ``hi``."""
        return float(self.predict(lo) - self.predict(hi))


def _inner(spread, mean, width, x_min, x_max):
    """Best ``(amp_low, amp_high, C)`` for given shape parameters; linear."""
    norm = np.sqrt(2.0 * np.pi) * width
    low = np.exp(-((x_min - mean) ** 2) / (2.0 * width ** 2)) / norm
    high = np.exp(-((x_max - mean) ** 2) / (2.0 * width ** 2)) / norm
    A = np.column_stack([low, -high, -np.ones_like(mean)])
    sol = lsq_linear(A, spread, bounds=([0.0, 0.0, -np.inf], [np.inf, np.inf, np.inf]))
    return sol.x, A @ sol.x


def fit_squeeze(
    spread,
    util,
    *,
    tau: float = 1.0 / 12.0,
    ou: OUFit | None = None,
    dt: float = 1.0 / 52.0,
    x_min: float | None = None,
    x_max: float | None = None,
    mode: str = "width",
) -> SqueezeFit:
    """Fit the squeeze curve to observed spreads and inventories.

    ``mode="ou"``
        The inventory process is *taken from the inventory data*: mean reversion
        and forward uncertainty come from ``ou`` (fitted by :func:`fit_ou` if not
        given) and the boundaries are the sample extremes.  Only the squeeze
        sizes and the carry cost are estimated.  This is the book's model taken
        literally.
    ``mode="width"`` (default)
        As above, but the forward uncertainty the curve prices (``width``) and
        the effective boundaries are estimated too.  Comparing ``width`` with the
        OU value says how much more inventory risk the market prices than the
        measured dynamics imply -- the book's own explanation of its outliers is
        that markets trade on *expected forward* inventories.

    The squeeze sizes and carry enter linearly and are solved exactly for each
    trial shape, so the nonlinear search is over at most three parameters.
    """
    s = np.asarray(spread, dtype=float)
    u = np.asarray(util, dtype=float)
    ok = np.isfinite(s) & np.isfinite(u)
    s, u = s[ok], u[ok]
    if ou is None:
        ou = fit_ou(u, dt=dt)
    if not np.isfinite(ou.xbar):
        raise ValueError("inventory series has no OU representation (AR(1) outside (0, 1))")
    decay = float(np.exp(-ou.k * tau))
    mean = ou.xbar + (u - ou.xbar) * decay
    ou_width = float(np.sqrt(ou_moments(0.0, tau, ou.k, ou.sigma, ou.xbar)[1]))
    lo0 = float(u.min()) if x_min is None else float(x_min)
    hi0 = float(u.max()) if x_max is None else float(x_max)

    if mode == "ou":
        width, lo, hi = ou_width, lo0, hi0
    elif mode == "width":
        span = hi0 - lo0

        def resid(theta):
            w, a, b = theta
            return _inner(s, mean, w, a, b)[1] - s

        best = None
        for w0 in (ou_width, 0.05 * span, 0.15 * span, 0.3 * span):
            w0 = float(np.clip(w0, 1e-3 * span, 2.0 * span))
            trial = least_squares(
                resid,
                x0=[w0, lo0, hi0],
                bounds=([1e-3 * span, lo0 - 0.5 * span, hi0 - 1e-9],
                        [2.0 * span, lo0 + 1e-9, hi0 + 0.5 * span]),
            )
            if best is None or trial.cost < best.cost:
                best = trial
        width, lo, hi = (float(v) for v in best.x)
    else:
        raise ValueError(f"unknown mode {mode!r}")

    (amp_low, amp_high, C), fitted = _inner(s, mean, width, lo, hi)
    ss_tot = float(((s - s.mean()) ** 2).sum())
    r2 = 1.0 - float(((s - fitted) ** 2).sum()) / ss_tot if ss_tot > 0 else np.nan
    rank = (
        float(pd.Series(fitted).corr(pd.Series(s), method="spearman"))
        if np.ptp(fitted) > 0 else np.nan
    )
    return SqueezeFit(
        params={
            "xbar": ou.xbar, "decay": decay, "k": ou.k, "width": width,
            "ou_width": ou_width, "width_ratio": width / ou_width,
            "x_min": lo, "x_max": hi,
            "amp_low": float(amp_low), "amp_high": float(amp_high), "C": float(C),
        },
        r2=r2,
        rank_corr=rank,
        n=int(s.size),
        mode=mode,
    )


# ---------------------------------------------------------------------------
# A second factor: persistent flows
# ---------------------------------------------------------------------------

@dataclass
class FlowFit:
    """A level-plus-flow inventory process.

    The OU process drives inventories with independent shocks, so today's
    *change* in inventories says nothing about tomorrow's.  In the data it says
    a great deal: the weekly change in Cushing utilisation has a first-order
    autocorrelation above 0.5, because a supply-demand imbalance persists until
    something adjusts.  This is the reduced-form counterpart of Dvir and
    Rogoff's persistent growth shock, and the book describes the same thing in
    words when it explains April 2020: "the inventory change tomorrow should be
    broadly similar to the inventory change today".

    The process, at the sampling interval::

        x(t+1) = x(t) + f(t+1)
        f(t+1) = phi f(t) - kappa (x(t) - xbar) + e(t+1)

    ``phi`` is the persistence of the flow and ``kappa`` the pull of the level
    back toward ``xbar``.  With ``phi = 0`` it is the discretised OU process.
    """

    phi: float
    kappa: float
    xbar: float
    resid_sd: float
    n: int

    def _system(self):
        A = np.array([[1.0 - self.kappa, self.phi], [-self.kappa, self.phi]])
        return A, np.array([1.0, 1.0])

    def moments(self, x, flow, horizon: int):
        """Mean and variance of ``x`` ``horizon`` steps ahead, given level and flow."""
        A, B = self._system()
        x = np.asarray(x, dtype=float)
        flow = np.asarray(flow, dtype=float)
        Ah = np.linalg.matrix_power(A, horizon)
        mean = self.xbar + Ah[0, 0] * (x - self.xbar) + Ah[0, 1] * flow
        var, v = 0.0, B.copy()
        for _ in range(horizon):
            var += v[0] ** 2
            v = A @ v
        return mean, self.resid_sd ** 2 * var

    def forecast_sd(self, horizon: int) -> float:
        return float(np.sqrt(self.moments(0.0, 0.0, horizon)[1]))


def fit_flow(x) -> FlowFit:
    """Estimate the level-plus-flow process by least squares.

    Regresses the change in ``x`` on its own lag and on the lagged level; a 1-D
    path or a ``(paths, time)`` panel is accepted.
    """
    x = np.atleast_2d(np.asarray(x, dtype=float))
    d = np.diff(x, axis=1)
    y = d[:, 1:].ravel()
    lag_flow = d[:, :-1].ravel()
    lag_level = x[:, 1:-1].ravel()
    ok = np.isfinite(y) & np.isfinite(lag_flow) & np.isfinite(lag_level)
    X = np.column_stack([np.ones(ok.sum()), lag_flow[ok], lag_level[ok]])
    (c, phi, neg_kappa), *_ = np.linalg.lstsq(X, y[ok], rcond=None)
    kappa = -float(neg_kappa)
    resid = y[ok] - X @ np.array([c, phi, neg_kappa])
    return FlowFit(
        phi=float(phi),
        kappa=kappa,
        xbar=float(c / kappa) if kappa > 0 else float(np.nanmean(x)),
        resid_sd=float(resid.std(ddof=3)),
        n=int(ok.sum()),
    )


def fit_boundary_curve(spread, mean, width, x_min: float, x_max: float) -> SqueezeFit:
    """Fit squeeze sizes and carry given *any* Gaussian forecast of inventories.

    Equation (3.12) holds for whatever transition density the inventory process
    has.  ``mean`` and ``width`` are the forecast mean and standard deviation of
    inventories at the pricing horizon, observation by observation, from any
    model -- one factor, two factors, or a structural one.
    """
    s = np.asarray(spread, dtype=float)
    mean = np.asarray(mean, dtype=float)
    width = np.broadcast_to(np.asarray(width, dtype=float), mean.shape)
    norm = np.sqrt(2.0 * np.pi) * width
    low = np.exp(-((x_min - mean) ** 2) / (2.0 * width ** 2)) / norm
    high = np.exp(-((x_max - mean) ** 2) / (2.0 * width ** 2)) / norm
    A = np.column_stack([low, -high, -np.ones_like(mean)])
    sol = lsq_linear(A, s, bounds=([0.0, 0.0, -np.inf], [np.inf, np.inf, np.inf]))
    fitted = A @ sol.x
    ss_tot = float(((s - s.mean()) ** 2).sum())
    fit = SqueezeFit(
        params={"x_min": x_min, "x_max": x_max, "amp_low": float(sol.x[0]),
                "amp_high": float(sol.x[1]), "C": float(sol.x[2]),
                "width": float(np.mean(width))},
        r2=1.0 - float(((s - fitted) ** 2).sum()) / ss_tot if ss_tot > 0 else np.nan,
        rank_corr=(float(pd.Series(fitted).corr(pd.Series(s), method="spearman"))
                   if np.ptp(fitted) > 0 else np.nan),
        n=int(s.size),
        mode="boundary-curve",
    )
    fit.fitted = fitted
    return fit


def apply_boundary_curve(fit: SqueezeFit, mean, width) -> np.ndarray:
    """Evaluate a fitted boundary curve on new inventory forecasts."""
    p = fit.params
    mean = np.asarray(mean, dtype=float)
    width = np.broadcast_to(np.asarray(width, dtype=float), mean.shape)
    norm = np.sqrt(2.0 * np.pi) * width
    low = np.exp(-((p["x_min"] - mean) ** 2) / (2.0 * width ** 2)) / norm
    high = np.exp(-((p["x_max"] - mean) ** 2) / (2.0 * width ** 2)) / norm
    return p["amp_low"] * low - p["amp_high"] * high - p["C"]


def curve_moments(util, spread, *, extreme_share: float = 0.05) -> dict:
    """The moments that describe a spread-inventory relationship.

    Works on one observed series or on a ``(paths, time)`` panel simulated from
    a structural model, so data and model can be put in one table.  None of
    these moments involves the levels identity that contaminates a regression
    of storage on availability.

    ``ar1``          persistence of inventories (the squeeze model's ``k``)
    ``flow_phi``     persistence of the *change* in inventories
    ``corr``         correlation of spread and inventories
    ``b_level`` / ``b_flow`` / ``t_flow``
                     the regression of the spread on the level and the latest
                     flow.  ``b_flow`` different from zero means the curve
                     prices more than the level of inventories.  For a panel
                     these are medians over paths and ``t_flow`` is the median
                     per-path t-statistic; for one series the t-statistic uses
                     HAC standard errors.
    ``r2_level`` / ``r2_both``
                     fit without and with the flow
    ``u_backwardation`` / ``u_contango``
                     median inventories at the most extreme positive and
                     negative spreads -- where the squeezes happen
    """
    u = np.atleast_2d(np.asarray(util, dtype=float))
    s = np.atleast_2d(np.asarray(spread, dtype=float))
    ou, fl = fit_ou(u, dt=1.0), fit_flow(u)
    flat_u, flat_s = u.ravel(), s.ravel()
    ok = np.isfinite(flat_u) & np.isfinite(flat_s)

    def regress(urow, srow):
        level, flow, y = urow[1:], np.diff(urow), srow[1:]
        good = np.isfinite(level) & np.isfinite(flow) & np.isfinite(y)
        level, flow, y = level[good], flow[good], y[good]
        if y.size < 20 or np.ptp(level) == 0 or np.ptp(flow) == 0:
            return None
        X1 = np.column_stack([np.ones(y.size), level])
        X2 = np.column_stack([np.ones(y.size), level, flow])
        b1 = np.linalg.lstsq(X1, y, rcond=None)[0]
        b2 = np.linalg.lstsq(X2, y, rcond=None)[0]
        e1, e2 = y - X1 @ b1, y - X2 @ b2
        tss = ((y - y.mean()) ** 2).sum()
        if tss == 0:
            return None
        return X2, y, b2, e2, 1 - (e1 ** 2).sum() / tss, 1 - (e2 ** 2).sum() / tss

    rows = [r for r in (regress(u[i], s[i]) for i in range(u.shape[0])) if r is not None]
    out = {
        "ar1": ou.b,
        "flow_phi": fl.phi,
        "corr": float(np.corrcoef(flat_u[ok], flat_s[ok])[0, 1]),
    }
    if rows:
        if len(rows) == 1:
            import statsmodels.api as sm

            X2, y, b2, _, r1, r2 = rows[0]
            hac = sm.OLS(y, X2).fit(cov_type="HAC", cov_kwds={"maxlags": 13})
            t_flow = float(hac.tvalues[2])
        else:
            ts = []
            for X2, y, b2, e2, _, _ in rows:
                cov = (e2 @ e2) / (y.size - 3) * np.linalg.pinv(X2.T @ X2)
                ts.append(b2[2] / np.sqrt(cov[2, 2]) if cov[2, 2] > 0 else np.nan)
            t_flow = float(np.nanmedian(ts))
        out.update(
            {
                "b_level": float(np.median([r[2][1] for r in rows])),
                "b_flow": float(np.median([r[2][2] for r in rows])),
                "t_flow": t_flow,
                "r2_level": float(np.median([r[4] for r in rows])),
                "r2_both": float(np.median([r[5] for r in rows])),
            }
        )
    n_ext = max(1, int(extreme_share * ok.sum()))
    order = np.argsort(np.abs(flat_s[ok]))[-n_ext:]
    ext_s, ext_u = flat_s[ok][order], flat_u[ok][order]
    out["u_backwardation"] = float(np.median(ext_u[ext_s > 0])) if (ext_s > 0).any() else np.nan
    out["u_contango"] = float(np.median(ext_u[ext_s < 0])) if (ext_s < 0).any() else np.nan
    out["u_median"] = float(np.median(flat_u[ok]))
    return out


def by_regime(
    panel: pd.DataFrame,
    windows: dict[str, tuple[str | None, str | None]],
    *,
    spread_col: str = "spread",
    util_col: str = "util",
    dt: float = 1.0 / 52.0,
    tau: float = 1.0 / 12.0,
    boot: int = 0,
    min_obs: int = 80,
) -> pd.DataFrame:
    """Inventory dynamics and spread-curve shape, window by window.

    For each window: the OU fit to utilisation (the Dvir-Rogoff-relevant number
    is ``half_life_weeks``), the plain slope of the spread on utilisation, and a
    squeeze fit.  ``steepness`` is the fitted spread at the window's 10th
    percentile of utilisation minus that at its 90th.
    """
    rows = []
    for label, (start, end) in windows.items():
        sub = panel.loc[start:end].dropna(subset=[spread_col, util_col])
        if len(sub) < min_obs:
            continue
        u, s = sub[util_col].to_numpy(), sub[spread_col].to_numpy()
        ou = fit_ou(u, dt=dt, boot=boot)
        row = {
            "window": label,
            "n": len(sub),
            "ar1": ou.b,
            "k": ou.k,
            "half_life_weeks": ou.half_life * 52.0,
            "xbar": ou.xbar,
            "sigma": ou.sigma,
            "util_sd": float(u.std(ddof=1)),
            "spread_sd": float(s.std(ddof=1)),
            "ols_slope": float(np.polyfit(u, s, 1)[0]),
            "corr": float(np.corrcoef(u, s)[0, 1]),
        }
        if ou.ci:
            lo, hi = ou.ci["half_life"]
            row["half_life_ci"] = f"({lo * 52:.0f}, {hi * 52:.0f})"
        if np.isfinite(ou.xbar):
            fit = fit_squeeze(s, u, tau=tau, ou=ou, mode="width")
            q10, q90 = np.quantile(u, [0.10, 0.90])
            row.update(
                {
                    "steepness": fit.steepness(q10, q90),
                    "width_ratio": fit.params["width_ratio"],
                    "r2": fit.r2,
                }
            )
        rows.append(row)
    return pd.DataFrame(rows).set_index("window")
