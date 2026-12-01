"""Bai-Perron tests for multiple structural breaks (DR2009, Section 2, Table 3).

This is the second test behind DR2009's dating of the epochs.  DR2009 define
volatility as the absolute residual from regressing real oil price growth on one
lag, and then look for multiple breaks in the *mean* of that volatility series.
That is a pure structural change model with a single regressor (the constant),
so ``q = 1`` and ``p = 0`` throughout.

Verified against the paper
--------------------------
Run on DR2009's own window (1861-2008) this module reproduces Table 3:

=====================  ======================  ======================
quantity               DR2009                  this module
=====================  ======================  ======================
break dates            1878, 1934, 1972        1878, 1934, 1972
segment volatility     .381 .195 .061 .221     .381 .196 .065 .221
supF(k|0), k=1..3      22.70 14.61 15.97       23.01 14.73 15.84
supF(l+1|l), l=1..3    6.39 32.07 3.30         6.32 30.86 3.11
segment t-statistics   9.4 9.1 2.3 8.2         9.5 9.1 2.5 8.3
=====================  ======================  ======================

Four choices are needed to get there, none of them stated in the paper, all of
them recoverable from its numbers:

* **Growth is a log difference.**  Table 1's growth statistics match log
  differences to three decimals and percent changes not at all.
* **Trimming is 10%, not Bai-Perron's common 15%.**  The paper's first regime
  has 16 observations.  With ``T = 146`` a 15% trim imposes a 22-observation
  minimum, which makes a break at 1878 *infeasible* -- the search then parks the
  first break at the earliest date the constraint allows.
* **Break dates are the last observation of a regime** (Bai-Perron's ``T_i``),
  so "1878" means 1878 still belongs to the high-volatility regime.
* **t-statistics use the pooled residual variance** of the break model.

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
    ``supF_T(l+1|l)``: take the globally optimal ``l``-break partition, run a
    one-break ``supF`` test *inside each of its segments using that segment's
    own residual variance*, and report the largest.  The within-segment variance
    matters: pooling it across the whole sample understates the statistic
    whenever a quiet segment sits beside volatile ones, which is exactly this
    series (it halves ``supF(3|2)``).

``bic`` / ``lwz``
    Yao's BIC and the Liu-Wu-Zidek criterion, as specified in Bai and Perron
    (2003).

Choosing the number of breaks
-----------------------------
DR2009 hit the case Bai and Perron warn about (2003, pp. 15-16): when the
behaviour before the first break resembles the behaviour after the last one, the
usual sequential rule -- stop at the first insignificant ``supF(l+1|l)`` --
loses power and understates the number of breaks.  Here ``supF(2|1)`` is
insignificant while ``supF(3|2)`` is overwhelming, so the standard rule stops at
one break.  The recommended fix, which DR2009 adopt and :func:`select_breaks`
implements as ``rule="last_significant"``, is to take the number of breaks from
the *last* significant statistic instead.

Critical values
---------------
Rather than hard-code Bai-Perron's tables, critical values are simulated under
the null of no break for the sample size and trimming actually in use
(:func:`sup_f_critical_values`).  For ``supF(l+1|l)`` we follow Bai and Perron's
own construction: the statistic is the maximum of ``l+1`` one-break tests, so
its ``1-alpha`` critical value is the ``(1-alpha)^(1/(l+1))`` quantile of the
one-break null distribution.  Break-date confidence intervals come from
simulating the break-date estimator directly, with each side of the break
allowed its own error variance (:func:`break_date_ci`).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

__all__ = [
    "DEFAULT_TRIM",
    "volatility",
    "BreakModel",
    "global_breaks",
    "fit",
    "sup_f",
    "sup_f_within",
    "sequential",
    "bic",
    "lwz",
    "select_breaks",
    "sup_f_critical_values",
    "break_date_ci",
    "epoch_table",
]

#: DR2009's first regime has 16 observations out of 146, so their trimming was
#: at most 10%.  At 15% the 1878 break is not in the feasible set.
DEFAULT_TRIM = 0.10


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
        Use log differences (the default, and what DR2009 use -- their Table 1
        growth statistics match log differences to three decimals).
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


def _min_length(T: int, trim: float) -> int:
    return max(2, int(np.ceil(trim * T)))


def global_breaks(
    y: np.ndarray | pd.Series, max_breaks: int, *, trim: float = DEFAULT_TRIM
) -> dict[int, tuple[list[int], float]]:
    """Globally optimal break positions for ``m = 0..max_breaks``.

    Returns ``{m: (break_positions, ssr)}`` where a break position is the index
    of the *last* observation of a segment, as in Bai and Perron.
    """
    y = np.asarray(pd.Series(y).dropna(), dtype=float)
    T = y.size
    h = _min_length(T, trim)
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


# ---------------------------------------------------------------------------
# Tests and criteria
# ---------------------------------------------------------------------------

def sup_f(T: int, ssr0: float, ssrk: float, k: int, *, q: int = 1, p: int = 0) -> float:
    """``supF_T(k|0)``, evaluated at the globally optimal ``k``-break partition."""
    if ssrk <= 0 or k < 1:
        return np.nan
    return float(((T - (k + 1) * q - p) / (k * q)) * (ssr0 - ssrk) / ssrk)


def sup_f_within(ssr: np.ndarray, start: int, end: int, h: int, *, q: int = 1) -> float:
    """One-break ``supF`` inside ``[start, end]``, with that segment's variance.

    Returns ``nan`` when the segment is too short to hold two sub-segments of
    the minimum length ``h``.
    """
    n = end - start + 1
    if n < 2 * h:
        return np.nan
    ks = np.arange(start + h - 1, end - h + 1)
    if ks.size == 0:
        return np.nan
    ssr1 = ssr[start, ks] + ssr[ks + 1, end]
    best = float(ssr1.min())
    if best <= 0:
        return np.nan
    return float(((n - 2 * q) / q) * (ssr[start, end] - best) / best)


def sequential(
    y: np.ndarray | pd.Series,
    breaks: dict[int, tuple[list[int], float]],
    *,
    trim: float = DEFAULT_TRIM,
    q: int = 1,
) -> pd.Series:
    """``supF_T(l+1|l)`` for ``l = 0, 1, ...``, indexed by ``l+1``.

    For each ``l`` the statistic is the largest one-break ``supF`` found inside
    any segment of the globally optimal ``l``-break partition, each computed
    with its own segment's residual variance (Bai and Perron 1998, sec. 5.3).
    """
    y = np.asarray(pd.Series(y).dropna(), dtype=float)
    T = y.size
    h = _min_length(T, trim)
    ssr = _ssr_table(y)
    rows: dict[int, float] = {}
    for l in sorted(breaks):
        if l + 1 not in breaks:
            continue  # an (l+1)-break model is not feasible under this trimming
        bounds = [-1, *breaks[l][0], T - 1]
        stats = [
            sup_f_within(ssr, a + 1, b, h, q=q)
            for a, b in zip(bounds[:-1], bounds[1:])
        ]
        stats = [s for s in stats if np.isfinite(s)]
        if stats:
            rows[l + 1] = float(max(stats))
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
    trim: float = DEFAULT_TRIM,
    levels: tuple[float, ...] = (0.10, 0.05, 0.01),
    reps: int = 500,
    seed: int = 20090402,
) -> pd.DataFrame:
    """Simulate critical values under the null of no break.

    ``supF(k|0)`` is simulated directly.  ``supF(l+1|l)`` uses Bai and Perron's
    construction: it is the maximum of ``l+1`` one-break tests, so its
    ``1-alpha`` critical value is the ``(1-alpha)^(1/(l+1))`` quantile of the
    simulated one-break distribution.

    The DP search is ``O(T^2 m)`` per replication, so keep ``reps`` modest for
    long samples; 500 places the 5% point adequately, but note the 1% point of
    a deep ``supF(l+1|l)`` asks for a far tail of 500 draws and is rough.
    """
    rng = np.random.default_rng(seed)
    sup_rows = []
    for _ in range(reps):
        y = rng.standard_normal(T)
        br = global_breaks(y, max_breaks, trim=trim)
        ssr0 = br[0][1]
        sup_rows.append({k: sup_f(T, ssr0, br[k][1], k) for k in br if k >= 1})
    df = pd.DataFrame(sup_rows)
    one_break = df[1].dropna().to_numpy()

    out = {}
    for level in levels:
        out[("supF(k|0)", level)] = df.quantile(1.0 - level)
        out[("supF(l+1|l)", level)] = pd.Series(
            {
                l + 1: float(np.quantile(one_break, (1.0 - level) ** (1.0 / (l + 1))))
                for l in range(max_breaks + 1)
            }
        )
    res = pd.DataFrame(out).T
    res.index.names = ["test", "level"]
    return res


def break_date_ci(
    y: np.ndarray | pd.Series,
    breaks: list[int],
    *,
    level: float = 0.95,
    reps: int = 4000,
    window: int | None = None,
    homoskedastic: bool = False,
    seed: int = 7,
) -> list[tuple[int, int]]:
    """Confidence intervals for each break position, by direct simulation.

    Near a true break at ``T0`` with mean shift ``delta``, moving the candidate
    date by ``m`` observations changes the sum of squared residuals by
    ``delta^2 |m| - 2 delta S(m)``, where ``S`` is the partial sum of the errors
    between the two dates (Bai 1997).  We simulate that criterion directly and
    read off the quantiles of its minimiser, drawing the errors on each side of
    the break from that side's own variance.

    Allowing the two variances to differ is what makes the interval asymmetric:
    it reaches further into the *noisier* regime, where a misplaced date is
    harder to detect.  (DR2009's reported intervals are also asymmetric but lean
    toward the quieter side; we could not reconstruct the options that produce
    that, so the widths here are comparable to theirs but the skew is not.)
    """
    y = np.asarray(pd.Series(y).dropna(), dtype=float)
    T = y.size
    bounds = [-1, *breaks, T - 1]
    segs = [y[a + 1 : b + 1] for a, b in zip(bounds[:-1], bounds[1:])]
    means = [s.mean() for s in segs]
    sds = [s.std(ddof=1) if s.size > 1 else 0.0 for s in segs]
    pooled = np.sqrt(
        sum(((s - m) ** 2).sum() for s, m in zip(segs, means)) / max(T - len(segs), 1)
    )
    rng = np.random.default_rng(seed)
    alpha = 1.0 - level
    out = []
    for i, pos in enumerate(breaks):
        delta = means[i + 1] - means[i]
        if delta == 0:
            out.append((0, T - 1))
            continue
        sd_left = pooled if homoskedastic else sds[i]
        sd_right = pooled if homoskedastic else sds[i + 1]
        M = window or int(min(T, max(30, 12 * max(sd_left, sd_right) ** 2 / delta ** 2)))
        m = np.arange(1, M + 1)
        # criterion to maximise: delta * S(m) - delta^2 |m| / 2, each side
        left = np.cumsum(rng.standard_normal((reps, M)) * sd_left, axis=1) * abs(delta) - delta ** 2 * m / 2
        right = np.cumsum(rng.standard_normal((reps, M)) * sd_right, axis=1) * abs(delta) - delta ** 2 * m / 2
        best_l, best_r = left.max(axis=1), right.max(axis=1)
        arg = np.where(
            np.maximum(best_l, best_r) <= 0.0,
            0,
            np.where(best_r >= best_l, m[right.argmax(axis=1)], -m[left.argmax(axis=1)]),
        )
        lo = int(np.floor(np.quantile(arg, alpha / 2)))
        hi = int(np.ceil(np.quantile(arg, 1 - alpha / 2)))
        out.append((max(0, pos + lo), min(T - 1, pos + hi)))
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
        """Break dates for ``m`` breaks: the **last** observation of each regime.

        This is Bai and Perron's ``T_i`` and the convention DR2009 report, so a
        break "at 1878" means 1878 is the final year of the old regime and 1879
        opens the new one.  Use :meth:`regime_starts` for the other convention.
        """
        idx = self.series.index
        return [idx[p] for p in self.partitions[m][0]]

    def regime_starts(self, m: int) -> list:
        """The first observation of each new regime (break date plus one)."""
        idx = self.series.index
        return [idx[min(p + 1, self.T - 1)] for p in self.partitions[m][0]]

    def segment_means(self, m: int) -> pd.DataFrame:
        """Segment means with pooled-variance t-statistics, as DR2009 report.

        ``t`` uses the residual standard deviation of the whole ``m``-break
        model; ``t_own`` uses each segment's own, for comparison.
        """
        y = self.series.to_numpy()
        idx = self.series.index
        bounds = [-1, *self.partitions[m][0], self.T - 1]
        segs = [y[a + 1 : b + 1] for a, b in zip(bounds[:-1], bounds[1:])]
        resid = np.concatenate([s - s.mean() for s in segs])
        pooled = np.sqrt(resid @ resid / max(self.T - len(segs), 1))
        rows = []
        for (a, b), seg in zip(zip(bounds[:-1], bounds[1:]), segs):
            n = seg.size
            mean = seg.mean()
            own = seg.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
            rows.append(
                {
                    "start": idx[a + 1],
                    "end": idx[b],
                    "n": n,
                    "mean": mean,
                    "se": pooled / np.sqrt(n),
                    "t": mean / (pooled / np.sqrt(n)) if pooled > 0 else np.nan,
                    "t_own": mean / own if own and np.isfinite(own) else np.nan,
                }
            )
        return pd.DataFrame(rows)

    def ci(self, m: int, *, level: float = 0.95, homoskedastic: bool = False) -> list[tuple]:
        idx = self.series.index
        raw = break_date_ci(
            self.series, self.partitions[m][0], level=level, homoskedastic=homoskedastic
        )
        return [(idx[lo], idx[min(hi, self.T - 1)]) for lo, hi in raw]

    def select(self, *, level: float = 0.05, rule: str = "last_significant") -> int:
        return select_breaks(self, level=level, rule=rule)


def fit(
    y: pd.Series,
    *,
    max_breaks: int = 5,
    trim: float = DEFAULT_TRIM,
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
    feasible = [l for l in model.sequential.index if l in model.partitions]
    sig = {
        l: bool(np.isfinite(model.sequential[l]) and model.sequential[l] > cv.get(l, np.inf))
        for l in feasible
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


def epoch_table(price: pd.Series, epochs=None, *, log: bool = True) -> pd.DataFrame:
    """DR2009 Table 1: level and growth statistics by epoch.

    ``epochs`` is a sequence of ``(name, start, end)``; ``end=None`` means
    "through the end of the data".  Defaults to
    :data:`oilstorage.config.DR2009_EPOCHS`.

    Growth is the absolute **log** difference by default, which is what the
    paper tabulates: on its 1861-1877 window that gives a mean of 0.390 and sd
    of 0.275, exactly its Table 1, where percent changes give 0.459 and 0.416.
    """
    if epochs is None:
        from ..config import DR2009_EPOCHS

        epochs = DR2009_EPOCHS
    price = pd.Series(price).dropna()
    growth = (np.log(price).diff() if log else price.pct_change()).abs()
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
