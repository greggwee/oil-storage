"""Bai-Perron tests for multiple structural breaks (DR2009, Section 2, Table 3).

This is the second test behind DR2009's dating of the epochs.  DR2009 define
volatility as the absolute residual from regressing real oil price growth on one
lag, and then look for multiple breaks in the *mean* of that volatility series.
That is a pure structural change model with a single regressor (the constant),
so ``q = 1`` and ``p = 0`` throughout.

What is implemented
-------------------
``global_breaks``
    Bai-Perron's dynamic-programming search for the break dates that globally
    minimise the sum of squared residuals for each number of breaks ``m``, under
    a minimum segment length ``h = ceil(trim * T)``.  The DP is the reason this
    is tractable: a naive search over ``m`` breaks is ``O(T^m)``, the recursion
    is ``O(T^2 m)``.

``sup_f``
    ``supF_T(k|0)``: the test of no break against ``k`` breaks, evaluated at the
    globally optimal partition.  With homoskedastic, serially uncorrelated
    errors this equals ``((T-(k+1)q)/(kq)) * (SSR_0 - SSR_k)/SSR_k``.

``sequential``
    ``supF_T(l+1|l)``: the test of ``l`` breaks against ``l+1``, which is how
    Bai-Perron's sequential procedure picks the number of breaks.

``bic`` / ``lwz``
    Yao's BIC and the Liu-Wu-Zidek criterion, as specified in Bai and Perron
    (2003).

Choosing the number of breaks
-----------------------------
DR2009 hit the case Bai and Perron warn about (2003, pp. 15-16): when the
behaviour before the first break resembles the behaviour after the last one, the
usual sequential rule -- stop at the first insignificant ``supF(l+1|l)`` --
loses power and understates the number of breaks.  The recommended fix, which
DR2009 adopt and :func:`select_breaks` implements as ``rule="last_significant"``,
is to take the number of breaks from the *last* significant statistic instead.

Critical values
---------------
Rather than hard-code Bai-Perron's tables, critical values are simulated under
the null of no break for the sample size and trimming actually in use
(:func:`sup_f_critical_values`), and break-date confidence intervals come from
simulating Bai's (1997) limiting ``argmax`` functional
(:func:`break_date_ci`).  Both are reproducible and sized for the data at hand.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

__all__ = [
    "volatility",
    "BreakModel",
    "global_breaks",
    "fit",
    "sup_f",
    "sequential",
    "bic",
    "lwz",
    "select_breaks",
    "sup_f_critical_values",
    "break_date_ci",
    "epoch_table",
]


# ---------------------------------------------------------------------------
# DR2009's volatility measure
# ---------------------------------------------------------------------------

def volatility(price: pd.Series, *, lags: int = 1, log: bool = True) -> pd.Series:
    """DR2009's volatility series: ``|residual|`` from growth on its own lag.

    Parameters
    ----------
    price:
        Level of the real price (annual in DR2009).
    lags:
        Lags of the growth rate to include (1 in the paper).
    log:
        Use log differences (the default) rather than simple growth rates.
    """
    p = pd.Series(price).dropna().astype(float)
    g = np.log(p).diff() if log else p.pct_change()
    g = g.dropna()
    X = pd.concat({f"lag{i}": g.shift(i) for i in range(1, lags + 1)}, axis=1)
    data = pd.concat([g.rename("g"), X], axis=1).dropna()
    A = np.column_stack([np.ones(len(data))] + [data[c].to_numpy() for c in X.columns])
    beta, *_ = np.linalg.lstsq(A, data["g"].to_numpy(), rcond=None)
    resid = data["g"].to_numpy() - A @ beta
    out = pd.Series(np.abs(resid), index=data.index, name="volatility")
    out.attrs["ar_coefficients"] = beta
    return out


# ---------------------------------------------------------------------------
# Dynamic-programming search for globally optimal breaks
# ---------------------------------------------------------------------------

def _ssr_table(y: np.ndarray) -> np.ndarray:
    """``ssr[i, j]`` = SSR of a mean-only fit to ``y[i:j+1]`` (inclusive)."""
    T = y.size
    c1 = np.concatenate([[0.0], np.cumsum(y)])
    c2 = np.concatenate([[0.0], np.cumsum(y ** 2)])
    i = np.arange(T)[:, None]
    j = np.arange(T)[None, :]
    n = (j - i + 1).astype(float)
    s1 = c1[j + 1] - c1[i]
    s2 = c2[j + 1] - c2[i]
    with np.errstate(invalid="ignore", divide="ignore"):
        ssr = s2 - (s1 ** 2) / n
    ssr = np.where(j >= i, ssr, np.inf)
    return np.maximum(ssr, 0.0)


def global_breaks(
    y: np.ndarray | pd.Series, max_breaks: int, *, trim: float = 0.15
) -> dict[int, tuple[list[int], float]]:
    """Globally optimal break positions for ``m = 0..max_breaks``.

    Returns ``{m: (break_positions, ssr)}`` where a break position is the index
    of the *last* observation of a segment, as in Bai and Perron.
    """
    y = np.asarray(pd.Series(y).dropna(), dtype=float)
    T = y.size
    h = max(2, int(np.ceil(trim * T)))
    if (max_breaks + 1) * h > T:
        max_breaks = max(0, T // h - 1)

    ssr = _ssr_table(y)
    out: dict[int, tuple[list[int], float]] = {0: ([], float(ssr[0, T - 1]))}
    if max_breaks == 0:
        return out

    # cost[m][j] = min SSR for y[0:j+1] with m breaks; arg[m][j] = last break
    cost = np.full((max_breaks + 1, T), np.inf)
    arg = np.full((max_breaks + 1, T), -1, dtype=int)
    for j in range(h - 1, T):
        cost[0, j] = ssr[0, j]
    for m in range(1, max_breaks + 1):
        lo = (m + 1) * h - 1
        for j in range(lo, T):
            # last segment is y[k+1:j+1], so k ranges over valid break points
            ks = np.arange(m * h - 1, j - h + 1)
            if ks.size == 0:
                continue
            cand = cost[m - 1, ks] + ssr[ks + 1, j]
            best = int(np.argmin(cand))
            cost[m, j] = cand[best]
            arg[m, j] = ks[best]

    for m in range(1, max_breaks + 1):
        if not np.isfinite(cost[m, T - 1]):
            continue
        breaks: list[int] = []
        j, mm = T - 1, m
        while mm > 0:
            k = int(arg[mm, j])
            breaks.append(k)
            j, mm = k, mm - 1
        out[m] = (sorted(breaks), float(cost[m, T - 1]))
    return out


def _breaks_in_segment(
    ssr: np.ndarray, start: int, end: int, h: int
) -> tuple[int | None, float]:
    """Best single break inside ``[start, end]``, or ``None`` if none fits."""
    best_k, best = None, np.inf
    for k in range(start + h - 1, end - h + 1):
        val = ssr[start, k] + ssr[k + 1, end]
        if val < best:
            best_k, best = k, val
    return best_k, best


# ---------------------------------------------------------------------------
# Tests and criteria
# ---------------------------------------------------------------------------

def sup_f(T: int, ssr0: float, ssrk: float, k: int, *, q: int = 1, p: int = 0) -> float:
    """``supF_T(k|0)``, evaluated at the globally optimal ``k``-break partition."""
    if ssrk <= 0 or k < 1:
        return np.nan
    return float(((T - (k + 1) * q - p) / (k * q)) * (ssr0 - ssrk) / ssrk)


def sequential(
    y: np.ndarray | pd.Series,
    breaks: dict[int, tuple[list[int], float]],
    *,
    trim: float = 0.15,
    q: int = 1,
    p: int = 0,
) -> pd.Series:
    """``supF_T(l+1|l)`` for each ``l``, from the global partitions."""
    y = np.asarray(pd.Series(y).dropna(), dtype=float)
    T = y.size
    h = max(2, int(np.ceil(trim * T)))
    ssr = _ssr_table(y)
    rows: dict[int, float] = {}
    for l in sorted(breaks):
        if l + 1 not in breaks:
            continue
        ssr_l = breaks[l][1]
        bounds = [-1, *breaks[l][0], T - 1]
        best = np.inf
        for a, b in zip(bounds[:-1], bounds[1:]):
            _, val = _breaks_in_segment(ssr, a + 1, b, h)
            if np.isfinite(val):
                best = min(best, ssr_l - (ssr[a + 1, b] - val))
        ssr_next = breaks[l + 1][1]
        sigma2 = ssr_next / (T - (l + 2) * q - p)
        if sigma2 <= 0:
            continue
        rows[l + 1] = float((ssr_l - ssr_next) / sigma2)
    out = pd.Series(rows, name="supF(l+1|l)")
    out.index.name = "l+1"
    return out


def _n_params(m: int, q: int, p: int) -> int:
    return (m + 1) * q + m + p


def bic(T: int, ssr_by_m: dict[int, float], *, q: int = 1, p: int = 0) -> pd.Series:
    """Yao's BIC as used by Bai and Perron (2003)."""
    return pd.Series(
        {
            m: float(np.log(s / T) + _n_params(m, q, p) * np.log(T) / T)
            for m, s in ssr_by_m.items()
            if s > 0
        },
        name="BIC",
    )


def lwz(T: int, ssr_by_m: dict[int, float], *, q: int = 1, p: int = 0) -> pd.Series:
    """The Liu-Wu-Zidek criterion as used by Bai and Perron (2003)."""
    rows = {}
    for m, s in ssr_by_m.items():
        pstar = _n_params(m, q, p)
        if s <= 0 or T - pstar <= 0:
            continue
        rows[m] = float(
            np.log(s / (T - pstar)) + 0.299 * pstar * np.log(T) ** 2.1 / T
        )
    return pd.Series(rows, name="LWZ")


# ---------------------------------------------------------------------------
# Critical values by simulation
# ---------------------------------------------------------------------------

def sup_f_critical_values(
    T: int,
    max_breaks: int,
    *,
    trim: float = 0.15,
    levels: tuple[float, ...] = (0.10, 0.05, 0.01),
    reps: int = 500,
    seed: int = 20090402,
) -> pd.DataFrame:
    """Simulate ``supF(k|0)`` and ``supF(l+1|l)`` under the null of no break.

    The DP search is ``O(T^2 m)`` per replication, so keep ``reps`` modest for
    long samples; 500 is enough to place the 5% point.
    """
    rng = np.random.default_rng(seed)
    sup_rows, seq_rows = [], []
    for _ in range(reps):
        y = rng.standard_normal(T)
        br = global_breaks(y, max_breaks, trim=trim)
        ssr0 = br[0][1]
        sup_rows.append({k: sup_f(T, ssr0, br[k][1], k) for k in br if k >= 1})
        seq_rows.append(sequential(y, br, trim=trim).to_dict())
    out = {}
    for name, rows in (("supF(k|0)", sup_rows), ("supF(l+1|l)", seq_rows)):
        df = pd.DataFrame(rows)
        for level in levels:
            out[(name, level)] = df.quantile(1.0 - level)
    res = pd.DataFrame(out).T
    res.index.names = ["test", "level"]
    return res


def _argmax_quantiles(
    levels: tuple[float, ...], *, reps: int = 20000, grid: int = 2000, seed: int = 7
) -> dict[float, float]:
    """Quantiles of ``argmax_v {W(v) - |v|/2}`` for Bai's (1997) break-date CI.

    ``W`` is a two-sided Brownian motion.  The functional is symmetric about
    zero, so we return the upper quantile of ``|argmax|`` for each level.
    """
    rng = np.random.default_rng(seed)
    dv = 12.0 / grid  # the drift makes the argmax concentrate well inside +-12
    v = np.arange(1, grid + 1) * dv
    out = np.empty(reps)
    for r in range(reps):
        right = np.cumsum(rng.standard_normal(grid)) * np.sqrt(dv) - v / 2.0
        left = np.cumsum(rng.standard_normal(grid)) * np.sqrt(dv) - v / 2.0
        best_r, best_l = right.max(), left.max()
        if max(best_r, best_l) <= 0.0:
            out[r] = 0.0
        elif best_r >= best_l:
            out[r] = v[int(np.argmax(right))]
        else:
            out[r] = -v[int(np.argmax(left))]
    return {lev: float(np.quantile(np.abs(out), lev)) for lev in levels}


def break_date_ci(
    y: np.ndarray | pd.Series,
    breaks: list[int],
    *,
    level: float = 0.95,
    reps: int = 20000,
    seed: int = 7,
) -> list[tuple[int, int]]:
    """Bai's (1997) confidence intervals for each break position.

    For a mean shift with homoskedastic errors,
    ``(delta_i^2 / sigma^2)(That_i - T_i)`` converges to the ``argmax``
    functional above, so the half-width is ``quantile / (delta_i^2/sigma^2)``.
    """
    y = np.asarray(pd.Series(y).dropna(), dtype=float)
    T = y.size
    bounds = [-1, *breaks, T - 1]
    means = [y[a + 1 : b + 1].mean() for a, b in zip(bounds[:-1], bounds[1:])]
    resid = np.concatenate(
        [y[a + 1 : b + 1] - m for (a, b), m in zip(zip(bounds[:-1], bounds[1:]), means)]
    )
    sigma2 = resid @ resid / (T - len(breaks) - 1)
    qs = _argmax_quantiles((level,), reps=reps, seed=seed)[level]
    out = []
    for i, pos in enumerate(breaks):
        delta = means[i + 1] - means[i]
        if delta == 0 or sigma2 <= 0:
            out.append((0, T - 1))
            continue
        half = qs / (delta ** 2 / sigma2)
        out.append((max(0, int(np.floor(pos - half))), min(T - 1, int(np.ceil(pos + half)))))
    return out


# ---------------------------------------------------------------------------
# Assembled result
# ---------------------------------------------------------------------------

@dataclass
class BreakModel:
    """Fitted multiple-break model for one series."""

    series: pd.Series
    partitions: dict[int, tuple[list[int], float]]
    sup_f: pd.Series
    sequential: pd.Series
    bic: pd.Series
    lwz: pd.Series
    crit: pd.DataFrame | None
    trim: float

    @property
    def T(self) -> int:
        return len(self.series)

    def break_labels(self, m: int) -> list:
        """Break dates for ``m`` breaks, in the units of the original index.

        A Bai-Perron break position is the last observation of a segment, so the
        new regime starts at the following observation; that is the date we
        report, matching DR2009's convention (a 1878 break means 1878 opens the
        new regime).
        """
        idx = self.series.index
        return [idx[min(p + 1, self.T - 1)] for p in self.partitions[m][0]]

    def segment_means(self, m: int) -> pd.DataFrame:
        y = self.series.to_numpy()
        idx = self.series.index
        bounds = [-1, *self.partitions[m][0], self.T - 1]
        rows = []
        for a, b in zip(bounds[:-1], bounds[1:]):
            seg = y[a + 1 : b + 1]
            n = seg.size
            mean = seg.mean()
            se = seg.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
            rows.append(
                {
                    "start": idx[a + 1],
                    "end": idx[b],
                    "n": n,
                    "mean": mean,
                    "se": se,
                    "t": mean / se if se and np.isfinite(se) else np.nan,
                }
            )
        return pd.DataFrame(rows)

    def ci(self, m: int, *, level: float = 0.95) -> list[tuple]:
        idx = self.series.index
        raw = break_date_ci(self.series, self.partitions[m][0], level=level)
        return [(idx[lo], idx[min(hi, self.T - 1)]) for lo, hi in raw]

    def select(self, *, level: float = 0.05, rule: str = "last_significant") -> int:
        return select_breaks(self, level=level, rule=rule)


def fit(
    y: pd.Series,
    *,
    max_breaks: int = 5,
    trim: float = 0.15,
    reps: int | None = 500,
    levels: tuple[float, ...] = (0.10, 0.05, 0.01),
    seed: int = 20090402,
) -> BreakModel:
    """Run the whole Bai-Perron procedure on one series."""
    y = pd.Series(y).dropna()
    parts = global_breaks(y, max_breaks, trim=trim)
    ssr_by_m = {m: s for m, (_, s) in parts.items()}
    ssr0 = ssr_by_m[0]
    T = len(y)
    supf = pd.Series(
        {k: sup_f(T, ssr0, ssr_by_m[k], k) for k in sorted(parts) if k >= 1},
        name="supF(k|0)",
    )
    supf.index.name = "k"
    return BreakModel(
        series=y,
        partitions=parts,
        sup_f=supf,
        sequential=sequential(y, parts, trim=trim),
        bic=bic(T, ssr_by_m),
        lwz=lwz(T, ssr_by_m),
        crit=(
            sup_f_critical_values(
                T, max(parts), trim=trim, levels=levels, reps=reps, seed=seed
            )
            if reps
            else None
        ),
        trim=trim,
    )


def select_breaks(
    model: BreakModel, *, level: float = 0.05, rule: str = "last_significant"
) -> int:
    """Number of breaks, by one of three rules.

    ``"sequential"``
        Bai-Perron's standard rule: stop at the first insignificant
        ``supF(l+1|l)``.
    ``"last_significant"``
        Bai and Perron's own recommendation when early and late regimes look
        alike, and what DR2009 use: take the last significant statistic.
    ``"bic"`` / ``"lwz"``
        Minimise the information criterion.
    """
    if rule == "bic":
        return int(model.bic.idxmin())
    if rule == "lwz":
        return int(model.lwz.idxmin())
    if model.crit is None:
        raise ValueError("critical values are required for the sequential rules")
    cv = model.crit.loc[("supF(l+1|l)", level)]
    sig = {
        l: (np.isfinite(model.sequential.get(l, np.nan)) and model.sequential[l] > cv.get(l, np.inf))
        for l in model.sequential.index
    }
    if rule == "sequential":
        m = 0
        for l in sorted(sig):
            if not sig[l]:
                break
            m = l
        return m
    if rule == "last_significant":
        hits = [l for l in sorted(sig) if sig[l]]
        return max(hits) if hits else 0
    raise ValueError(f"unknown rule {rule!r}")


def epoch_table(price: pd.Series, epochs=None) -> pd.DataFrame:
    """DR2009 Table 1: level and growth statistics by epoch.

    ``epochs`` is a sequence of ``(name, start, end)``; ``end=None`` means
    "through the end of the data".  Defaults to
    :data:`oilstorage.config.DR2009_EPOCHS`.
    """
    if epochs is None:
        from ..config import DR2009_EPOCHS

        epochs = DR2009_EPOCHS
    price = pd.Series(price).dropna()
    growth = price.pct_change().abs()
    rows = []
    for name, start, end in epochs:
        end = end if end is not None else int(price.index.max())
        sub = price.loc[start:end]
        g = growth.loc[start:end]
        rows.append(
            {
                "epoch": name,
                "start": start,
                "end": end,
                "n": len(sub),
                "price_mean": sub.mean(),
                "price_sd": sub.std(ddof=1),
                "abs_growth_mean": g.mean(),
                "abs_growth_sd": g.std(ddof=1),
            }
        )
    return pd.DataFrame(rows).set_index("epoch")
