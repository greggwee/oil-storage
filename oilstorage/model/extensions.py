"""Dvir-Rogoff insights as extensions of Bouchouev's squeeze model.

Bouchouev's eq. (3.12) prices the spread off the forecast density of
inventories at the pricing horizon, and it holds for any forecast density.  So
every extension here is a better *inventory forecast*, plugged into the same
boundary curve (:func:`oilstorage.model.squeeze.fit_boundary_curve`):

``fit_process(x)`` with ``flow=False``
    B0, the book's one-factor process: ``x(t+1) = c + b x(t) + e``.
``fit_process(x)``
    E1, supply rigidity: a persistent flow ``f``,
    ``f(t+1) = c + phi f(t) - kappa x(t) + e1`` and ``x(t+1) = x(t) + f(t+1)``.
``fit_process(x, demand=d)``
    E2, the demand state: ``f(t+1) = ... + delta d(t) + e1`` and
    ``d(t+1) = c_d + rho d(t) + e2``.  Dvir and Rogoff's reading is ``delta < 0``
    (demand above normal draws inventories) and ``rho < 1`` (the demand shock is
    transitory, so the draw is expected to fade).
:func:`volatility_scale`
    E3, volatility regimes: forecast uncertainty scaled by the trailing
    root-mean-square of one-step flow shocks, relative to the training window.

All three are a :class:`LinearProcess`, a linear Gaussian state process whose
first state is utilisation.  See ``docs/dr-extends-bouchouev.md``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

__all__ = [
    "LinearProcess",
    "fit_process",
    "volatility_scale",
    "hac_ols",
    "r2_oos",
    "block_bootstrap_gain",
]


def hac_ols(y, X, *, lags: int = 4, names: list[str] | None = None) -> pd.DataFrame:
    """OLS coefficients with Newey-West (HAC) t-statistics."""
    import statsmodels.api as sm

    res = sm.OLS(np.asarray(y, dtype=float), np.asarray(X, dtype=float)).fit(
        cov_type="HAC", cov_kwds={"maxlags": lags}
    )
    idx = names if names is not None else [f"b{i}" for i in range(len(res.params))]
    out = pd.DataFrame({"coef": res.params, "t_hac": res.tvalues}, index=idx)
    out.attrs["resid"] = np.asarray(res.resid)
    return out


@dataclass
class LinearProcess:
    """``s(t+1) = c + A s(t) + B e(t+1)``, ``e ~ N(0, Q)``; the first state is ``x``.

    ``names`` labels the states: ``("x",)``, ``("x", "f")`` or ``("x", "f", "d")``.
    ``coef`` holds the estimated flow (or level) equation with HAC t-statistics,
    and ``demand_coef`` the demand equation when there is one.
    """

    names: tuple[str, ...]
    A: np.ndarray
    c: np.ndarray
    B: np.ndarray
    Q: np.ndarray
    n_obs: int
    coef: pd.DataFrame
    demand_coef: pd.DataFrame | None = None

    def states(self, x, demand=None) -> np.ndarray:
        """Stack the state vector for each observation (flow = first difference)."""
        x = np.asarray(x, dtype=float)
        cols = [x]
        if "f" in self.names:
            cols.append(np.r_[np.nan, np.diff(x)])
        if "d" in self.names:
            if demand is None:
                raise ValueError("this process needs the demand state")
            cols.append(np.asarray(demand, dtype=float))
        return np.column_stack(cols)

    def moments(self, x, horizon: int, demand=None) -> tuple[np.ndarray, float]:
        """Forecast mean of ``x`` ``horizon`` steps ahead (per observation) and its sd."""
        S = self.states(x, demand)
        n = len(self.names)
        mean_shift = np.zeros(n)
        Ah = np.eye(n)
        var = 0.0
        BQB = self.B @ self.Q @ self.B.T
        for _ in range(horizon):
            mean_shift += Ah @ self.c
            var += float((Ah @ BQB @ Ah.T)[0, 0])
            Ah = self.A @ Ah
        mean = S @ Ah.T[:, 0] + mean_shift[0]
        return mean, float(np.sqrt(var))

    def flow_residuals(self, x, demand=None) -> np.ndarray:
        """One-step shocks to the first equation, using the fitted coefficients.

        Element ``t`` is the shock that arrived at ``t`` (NaN where it cannot be
        computed), so a trailing statistic of it uses nothing after ``t``.
        """
        S = self.states(x, demand)
        pred = S[:-1] @ self.A.T + self.c
        target = np.r_[np.nan, np.diff(np.asarray(x, dtype=float))] if "f" in self.names \
            else np.asarray(x, dtype=float)
        row = 1 if "f" in self.names else 0
        return np.r_[np.nan, target[1:] - pred[:, row]]


def fit_process(x, *, demand=None, flow: bool = True, lags: int = 4) -> LinearProcess:
    """Fit B0 (``flow=False``), E1 (default) or E2 (with ``demand``) by least squares."""
    x = np.asarray(x, dtype=float)
    if not flow:
        y, X = x[1:], np.column_stack([np.ones(len(x) - 1), x[:-1]])
        ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
        coef = hac_ols(y[ok], X[ok], lags=lags, names=["const", "x"])
        c0, b = coef["coef"]
        sigma2 = float(np.var(coef.attrs["resid"], ddof=2))
        return LinearProcess(("x",), np.array([[b]]), np.array([c0]), np.ones((1, 1)),
                             np.array([[sigma2]]), int(ok.sum()), coef)

    f = np.r_[np.nan, np.diff(x)]
    cols, names = [np.ones(len(x)), f, x], ["const", "f", "x"]
    if demand is not None:
        d = np.asarray(demand, dtype=float)
        cols.append(d)
        names.append("d")
    X = np.column_stack(cols)[:-1]
    y = f[1:]
    ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
    coef = hac_ols(y[ok], X[ok], lags=lags, names=names)
    e1 = coef.attrs["resid"]
    c, phi, b_x = coef["coef"][["const", "f", "x"]]
    kappa = -float(b_x)
    if demand is None:
        A = np.array([[1.0 - kappa, phi], [-kappa, phi]])
        return LinearProcess(("x", "f"), A, np.array([c, c]), np.ones((2, 1)),
                             np.array([[float(np.var(e1, ddof=3))]]), int(ok.sum()), coef)

    delta = float(coef.loc["d", "coef"])
    yd, Xd = d[1:], np.column_stack([np.ones(len(d) - 1), d[:-1]])
    okd = np.isfinite(yd) & np.isfinite(Xd).all(axis=1)
    dcoef = hac_ols(yd[okd], Xd[okd], lags=lags, names=["const", "d"])
    c_d, rho = dcoef["coef"]
    # shock covariance on the observations where both equations are defined
    e2_full = np.full(len(yd), np.nan)
    e2_full[okd] = dcoef.attrs["resid"]
    e1_full = np.full(len(y), np.nan)
    e1_full[ok] = e1
    both = np.isfinite(e1_full) & np.isfinite(e2_full)
    Q = np.cov(np.vstack([e1_full[both], e2_full[both]]))
    A = np.array([[1.0 - kappa, phi, delta], [-kappa, phi, delta], [0.0, 0.0, rho]])
    B = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    return LinearProcess(("x", "f", "d"), A, np.array([c, c, c_d]), B, Q,
                         int(ok.sum()), coef, dcoef)


def volatility_scale(residuals, *, train_rms: float, window: int = 26) -> np.ndarray:
    """Trailing root-mean-square of shocks over ``window`` weeks, over ``train_rms``.

    Uses only shocks up to and including week ``t``; NaN until ``window`` shocks
    are available.
    """
    e2 = pd.Series(np.asarray(residuals, dtype=float) ** 2)
    rms = np.sqrt(e2.rolling(window, min_periods=window).mean())
    return (rms / train_rms).to_numpy()


def r2_oos(y, f) -> float:
    """R-squared of a forecast against the mean of the scored sample itself."""
    y, f = np.asarray(y, dtype=float), np.asarray(f, dtype=float)
    return float(1.0 - ((y - f) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def block_bootstrap_gain(y, base, new, *, block: int = 13, reps: int = 4000,
                         seed: int = 7, extra_quantiles: tuple[float, ...] = ()) -> dict:
    """Gain in out-of-sample R-squared of ``new`` over ``base``, moving-block bootstrap.

    Returns the gain, a 90% interval (``lo90``, ``hi90``), the share of draws with
    a positive gain, and ``q<p>`` for each of ``extra_quantiles``.
    """
    y, base, new = (np.asarray(v, dtype=float) for v in (y, base, new))
    n = len(y)
    rng = np.random.default_rng(seed)
    starts = np.arange(0, n - block + 1)
    gains = np.empty(reps)
    for r in range(reps):
        i = np.concatenate([np.arange(s, s + block) for s in rng.choice(starts, n // block + 1)])[:n]
        gains[r] = r2_oos(y[i], new[i]) - r2_oos(y[i], base[i])
    out = {"gain": r2_oos(y, new) - r2_oos(y, base),
           "lo90": float(np.quantile(gains, 0.05)), "hi90": float(np.quantile(gains, 0.95)),
           "share_positive": float((gains > 0).mean())}
    for q in extra_quantiles:
        out[f"q{q:g}"] = float(np.quantile(gains, q))
    return out
