"""Tests for a change in persistence (DR2009, Section 2 and Appendix A).

This is the first of the two tests behind DR2009 Table 2.  The chain of papers
is Kwiatkowski-Phillips-Schmidt-Shin (1992) -> Kim (2000) -> Kim, Belaire-Franch
and Badillo Amador (2002) / Busetti and Taylor (2004) -> Harvey, Leybourne and
Taylor (2006, "HLT").

The model
---------
Decompose the series as a deterministic trend plus a random walk plus a
stationary error::

    y_t = beta_t + r_t + eps_t ,     r_t = r_{t-1} + u_t ,   u_t ~ iid(0, s2_u)

Under I(0), ``s2_u = 0``.  The two one-sided alternatives of interest are a
change at an unknown date ``tau*T``:

    H01 :  s2_u = 0 before the break, s2_u > 0 after   (I(0) -> I(1))
    H10 :  s2_u > 0 before the break, s2_u = 0 after   (I(1) -> I(0))

The statistic
-------------
For every candidate break fraction ``tau`` in ``[tau_l, tau_u]`` detrend each
sub-sample separately (so a break in both intercept and trend is allowed),
accumulate the residuals into partial sums, and form the ratio of normalised
partial-sum variances (DR2009 eq. 28)::

    K(tau) =  [T(1-tau)]^-2 * sum_{t>tau T} S2_t^2
             ------------------------------------------
                 [tau T]^-2 * sum_{t<=tau T} S1_t^2

A large ``K`` points to I(0) -> I(1); a large ``1/K`` points to I(1) -> I(0).
The break date is unknown, so the sequence of ``K(tau)`` is collapsed into three
functionals (Kim 2000; Busetti and Taylor 2004)::

    MS = mean_tau  K(tau)
    ME = log( mean_tau exp(K(tau)/2) )
    MX = max_tau   K(tau)

with reciprocal counterparts ``MSR/MER/MXR`` built from ``1/K(tau)`` for the
opposite direction, and ``MSM/MEM/MXM = max(.,.)`` for a two-sided test against
a change in either direction.

Critical values
---------------
HLT's contribution is a statistic that is correctly sized whether the truth is
I(0) or I(1): they multiply by ``exp(-b*J)``, where ``J`` is the Wald statistic
for the joint exclusion of the quadratic and higher-order trends in a ninth
order polynomial regression, and ``b`` is a tabulated constant.  Rather than
hard-code HLT's tables, this module

* computes ``J`` and exposes the modified statistics (:func:`modify`), and
* obtains critical values by Monte Carlo under *both* nulls for the actual
  sample size and trimming in use (:func:`critical_values`).

Simulating both nulls achieves directly what the modification is for -- a
decision that does not depend on taking an a-priori stand on I(0) vs I(1) --
and is reproducible without a lookup table.  Report a rejection only when the
statistic clears its critical value under both nulls, which is how DR2009 read
their Table 2.

The statistic is not robust to a change in volatility
-----------------------------------------------------
``K(tau)`` compares the *scale* of partial sums either side of the split and
nothing normalises the two sides by their own innovation variance.  A pure
variance break therefore moves ``K`` with no change in persistence at all, and
both sets of critical values above assume constant variance.  Cavaliere and
Taylor (2008, J. Econometrics 147) show ratio-based persistence tests are badly
oversized under non-stationary volatility.

This matters here because DR2009 document large volatility breaks in the very
same series (their Table 3), and run this test on the price *level*, where the
innovation standard deviation falls roughly seventeen-fold between 1861-1878
and 1935-1972.  :func:`wild_bootstrap` gives p-values that hold the persistence
fixed while preserving whatever volatility pattern the data have: each
innovation is multiplied by an independent +/-1, which keeps its magnitude and
date and destroys only its sign.  On the windows DR2009 use, the I(1) null is
then *not* rejected (p between 0.2 and 0.7), so the evidence for a change in
persistence does not survive.  See ``docs/replication-audit.md``.

Verified against the paper
--------------------------
On the 1861-1965 window the raw statistics reproduce Table 2 (MSR 124.4 vs
125.5, MER 257.1 vs 261.8, MXR 522.5 vs 559.8), and MS on 1881-2008 does (36.2
vs 35.6).  ME and MX on the late window do not (41.1 and 90.6 against 146.4 and
320.6).  Those two are set by a single split date and are fragile; note also
that the reported ME and MX are not mutually consistent under the stated
formula, which bounds ME within ``log(N)`` of ``MX/2``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

__all__ = [
    "PersistenceTest",
    "k_sequence",
    "statistics",
    "wald_higher_trends",
    "modify",
    "critical_values",
    "change_point",
    "wild_bootstrap",
    "run",
]

DEFAULT_TRIM = (0.2, 0.8)
STAT_NAMES = ("MS", "ME", "MX", "MSR", "MER", "MXR", "MSM", "MEM", "MXM")

#: Which direction each statistic is informative about.
DIRECTION = {
    "MS": "I(0)->I(1)", "ME": "I(0)->I(1)", "MX": "I(0)->I(1)",
    "MSR": "I(1)->I(0)", "MER": "I(1)->I(0)", "MXR": "I(1)->I(0)",
    "MSM": "either", "MEM": "either", "MXM": "either",
}


def _detrend_partial_sums(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Residuals from a regression on (1, t) and their partial sums."""
    n = y.size
    t = np.arange(1.0, n + 1.0)
    X = np.column_stack([np.ones(n), t])
    # lstsq is stable enough here and avoids forming X'X for short segments.
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ beta
    return e, np.cumsum(e)


def k_sequence(
    y: np.ndarray | pd.Series, *, trim: tuple[float, float] = DEFAULT_TRIM
) -> pd.DataFrame:
    """The sequence of ``K(tau)`` ratios over the candidate break fractions.

    Returns a frame indexed by the integer break position with columns
    ``tau``, ``K`` and ``resid_ratio`` (the residual-variance ratio used by
    Kim's change-point estimator).
    """
    y = np.asarray(pd.Series(y).dropna(), dtype=float)
    T = y.size
    lo, hi = trim
    lo_i, hi_i = int(np.ceil(lo * T)), int(np.floor(hi * T))
    if hi_i - lo_i < 2:
        raise ValueError(f"sample of {T} is too short for trimming {trim}")

    rows = []
    for m in range(lo_i, hi_i + 1):
        if m < 4 or T - m < 4:  # need enough points to fit a trend either side
            continue
        e1, s1 = _detrend_partial_sums(y[:m])
        e2, s2 = _detrend_partial_sums(y[m:])
        n1, n2 = m, T - m
        num = (n2 ** -2.0) * np.sum(s2 ** 2)
        den = (n1 ** -2.0) * np.sum(s1 ** 2)
        # Kim's change-point estimator uses the same normalisation applied to
        # squared residuals rather than squared partial sums.
        rnum = (n2 ** -2.0) * np.sum(e2 ** 2)
        rden = (n1 ** -2.0) * np.sum(e1 ** 2)
        rows.append(
            {
                "position": m,
                "tau": m / T,
                "K": num / den if den > 0 else np.nan,
                "resid_ratio": rnum / rden if rden > 0 else np.nan,
            }
        )
    return pd.DataFrame(rows).set_index("position")


def statistics(k: pd.Series | np.ndarray) -> dict[str, float]:
    """Collapse a ``K(tau)`` sequence into the nine HLT functionals."""
    k = np.asarray(k, dtype=float)
    k = k[np.isfinite(k) & (k > 0)]
    if k.size == 0:
        return {name: np.nan for name in STAT_NAMES}
    kr = 1.0 / k

    def _m(x: np.ndarray) -> tuple[float, float, float]:
        # mean-exponential is computed in log space to avoid overflow
        a = 0.5 * x
        mexp = float(np.logaddexp.reduce(a) - np.log(a.size))
        return float(x.mean()), mexp, float(x.max())

    ms, me, mx = _m(k)
    msr, mer, mxr = _m(kr)
    return {
        "MS": ms, "ME": me, "MX": mx,
        "MSR": msr, "MER": mer, "MXR": mxr,
        "MSM": max(ms, msr), "MEM": max(me, mer), "MXM": max(mx, mxr),
    }


def wald_higher_trends(y: np.ndarray | pd.Series, *, order: int = 9) -> float:
    """HLT's ``J``: Wald statistic for excluding the quadratic and higher trends.

    Regress ``y`` on ``1, t, t^2, ..., t^order`` and test that the coefficients
    from ``t^2`` upward are jointly zero.  ``J`` is near zero for a trending
    I(0) series and diverges for an I(1) series, which is what makes it useful
    for rescaling a statistic so it is sized correctly under both nulls.
    """
    y = np.asarray(pd.Series(y).dropna(), dtype=float)
    T = y.size
    # Scale time to [0, 1] so that t**9 does not destroy the conditioning.
    t = np.arange(1.0, T + 1.0) / T
    X = np.column_stack([t ** p for p in range(order + 1)])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = T - (order + 1)
    if dof <= 0:
        return np.nan
    s2 = resid @ resid / dof
    XtX_inv = np.linalg.pinv(X.T @ X)
    R = np.zeros((order - 1, order + 1))
    for i in range(order - 1):
        R[i, i + 2] = 1.0
    Rb = R @ beta
    V = s2 * (R @ XtX_inv @ R.T)
    return float(Rb @ np.linalg.solve(V, Rb))


def modify(stats: dict[str, float], J: float, b: float | dict[str, float]) -> dict[str, float]:
    """Apply HLT's ``exp(-b*J)`` rescaling to each statistic."""
    out = {}
    for name, value in stats.items():
        bb = b[name] if isinstance(b, dict) else b
        out[name] = float(value * np.exp(-bb * J))
    return out


def _simulate_null(
    T: int, *, null: str, reps: int, trim: tuple[float, float], seed: int
) -> pd.DataFrame:
    """Draw ``reps`` samples under the stated null and tabulate the statistics."""
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(reps):
        e = rng.standard_normal(T)
        y = np.cumsum(e) if null == "I(1)" else e
        seq = k_sequence(y, trim=trim)
        s = statistics(seq["K"])
        s["J"] = wald_higher_trends(y)
        rows.append(s)
    return pd.DataFrame(rows)


def critical_values(
    T: int,
    *,
    nulls: tuple[str, ...] = ("I(0)", "I(1)"),
    levels: tuple[float, ...] = (0.10, 0.05, 0.01),
    reps: int = 2000,
    trim: tuple[float, float] = DEFAULT_TRIM,
    seed: int = 20090401,
) -> pd.DataFrame:
    """Monte Carlo critical values for sample size ``T`` under each null.

    Returns a frame indexed by ``(null, level)`` with one column per statistic.
    ``reps=2000`` is enough for the 5% and 10% points; raise it for the 1%.
    """
    frames = {}
    for i, null in enumerate(nulls):
        draws = _simulate_null(T, null=null, reps=reps, trim=trim, seed=seed + i)
        for level in levels:
            frames[(null, level)] = draws.quantile(1.0 - level)
    out = pd.DataFrame(frames).T
    out.index.names = ["null", "level"]
    return out


def change_point(
    seq: pd.DataFrame, direction: str, *, method: str = "resid_ratio"
) -> int:
    """Kim's (2000) estimated break position.

    ``direction`` is ``"I(0)->I(1)"`` (argmax) or ``"I(1)->I(0)"`` (argmin),
    applied to the residual-variance ratio by default, or to ``K`` itself with
    ``method="K"``.
    """
    col = seq[method].dropna()
    if direction == "I(0)->I(1)":
        return int(col.idxmax())
    if direction == "I(1)->I(0)":
        return int(col.idxmin())
    raise ValueError(f"direction must name a direction, got {direction!r}")


def wild_bootstrap(
    y: np.ndarray | pd.Series,
    *,
    reps: int = 600,
    trim: tuple[float, float] = DEFAULT_TRIM,
    seed: int = 20090403,
) -> pd.DataFrame:
    """Volatility-robust p-values for the nine statistics, under both nulls.

    The wild bootstrap rebuilds the series from its own innovations, each
    multiplied by an independent Rademacher draw.  That preserves the size and
    timing of every innovation -- hence any pattern of unconditional volatility,
    with no break dates assumed -- while imposing constant persistence:

    ``I(0)`` null
        resample the residuals from a linear trend fitted to the whole series.
    ``I(1)`` null
        resample the demeaned first differences and cumulate them.

    Returns a frame indexed by null with one column of p-values per statistic.
    A change in persistence is supported only if a statistic has a small
    p-value under **both** nulls.
    """
    y = np.asarray(pd.Series(y).dropna(), dtype=float)
    T = y.size
    rng = np.random.default_rng(seed)
    obs = statistics(k_sequence(y, trim=trim)["K"])

    t = np.arange(1.0, T + 1.0)
    X = np.column_stack([np.ones(T), t])
    level_resid = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    diffs = np.diff(y)
    diffs = diffs - diffs.mean()

    out = {}
    for null in ("I(0)", "I(1)"):
        exceed = {name: 0 for name in STAT_NAMES}
        done = 0
        for _ in range(reps):
            if null == "I(0)":
                ystar = level_resid * rng.choice([-1.0, 1.0], T)
            else:
                ystar = np.concatenate(
                    [[0.0], np.cumsum(diffs * rng.choice([-1.0, 1.0], T - 1))]
                )
            try:
                draw = statistics(k_sequence(ystar, trim=trim)["K"])
            except ValueError:  # pragma: no cover
                continue
            done += 1
            for name in STAT_NAMES:
                if draw[name] >= obs[name]:
                    exceed[name] += 1
        out[null] = {name: exceed[name] / max(done, 1) for name in STAT_NAMES}
    res = pd.DataFrame(out).T
    res.index.name = "null"
    return res


@dataclass
class PersistenceTest:
    """Result of a change-in-persistence test on one sample."""

    index: pd.Index
    sequence: pd.DataFrame
    stats: dict[str, float]
    J: float
    crit: pd.DataFrame | None
    break_positions: dict[str, int] = field(default_factory=dict)
    modified: dict[str, float] | None = None
    wild: pd.DataFrame | None = None

    @property
    def T(self) -> int:
        return len(self.index)

    def break_label(self, direction: str):
        """The break date: the **first** observation of the new regime.

        DR2009 do not state their convention; on their windows this estimator
        returns 1882 and 1973 where they report 1877 and 1972.
        """
        pos = self.break_positions.get(direction)
        return None if pos is None else self.index[min(pos, len(self.index) - 1)]

    def rejects(self, stat: str, level: float = 0.05) -> bool | None:
        """Does ``stat`` clear its critical value under *every* simulated null?"""
        if self.crit is None:
            return None
        value = self.stats[stat]
        rows = self.crit.xs(level, level="level")[stat]
        return bool((value > rows).all())

    def summary(self, level: float = 0.05) -> pd.DataFrame:
        rows = []
        for name in STAT_NAMES:
            row = {
                "statistic": name,
                "direction": DIRECTION[name],
                "value": self.stats[name],
            }
            if self.crit is not None:
                for null in self.crit.index.get_level_values("null").unique():
                    row[f"cv_{null}_{int(level*100)}%"] = self.crit.loc[(null, level), name]
                row["rejects"] = self.rejects(name, level)
            if self.wild is not None:
                for null in self.wild.index:
                    row[f"wild_p_{null}"] = self.wild.loc[null, name]
                row["rejects_robust"] = bool((self.wild[name] < level).all())
            rows.append(row)
        return pd.DataFrame(rows).set_index("statistic")

    def kim_ci(self, direction: str, *, level: float = 0.95) -> tuple:
        """Kim's (2000) simulation-based confidence interval for the break date.

        DR2009 footnote 10 scales Kim's reported maximum standard deviation of
        the break-fraction estimator at the 25th/75th percentile (1.6893 for
        T = 100) to the sample at hand, and reads off a normal interval.  We
        reproduce that calculation rather than re-simulating it.
        """
        from scipy.stats import norm

        pos = self.break_positions.get(direction)
        if pos is None:
            return (None, None)
        sd = 1.6893 * (self.T / 100.0)
        z = norm.ppf(0.5 + level / 2.0)
        lo = max(0, int(round(pos - z * sd)))
        hi = min(self.T - 1, int(round(pos + z * sd)))
        return (self.index[lo], self.index[hi])


def run(
    y: pd.Series,
    *,
    trim: tuple[float, float] = DEFAULT_TRIM,
    reps: int | None = 2000,
    nulls: tuple[str, ...] = ("I(0)", "I(1)"),
    levels: tuple[float, ...] = (0.10, 0.05, 0.01),
    b: float | dict[str, float] | None = None,
    wild_reps: int | None = None,
    seed: int = 20090401,
) -> PersistenceTest:
    """Run the full change-in-persistence test on a single series.

    Parameters
    ----------
    y:
        The level of the series (DR2009 use the annual real oil price).
    reps:
        Monte Carlo replications for critical values; ``None`` skips them.
    b:
        If given, also report HLT-modified statistics ``stat * exp(-b*J)``.
    wild_reps:
        If given, also compute volatility-robust wild-bootstrap p-values with
        this many replications (see :func:`wild_bootstrap`).  Recommended: the
        simulated critical values assume constant variance, which this series
        does not have.
    """
    y = pd.Series(y).dropna()
    seq = k_sequence(y.to_numpy(), trim=trim)
    stats = statistics(seq["K"])
    J = wald_higher_trends(y.to_numpy())
    crit = (
        critical_values(
            len(y), nulls=nulls, levels=levels, reps=reps, trim=trim, seed=seed
        )
        if reps
        else None
    )
    breaks = {
        d: change_point(seq, d) for d in ("I(0)->I(1)", "I(1)->I(0)")
    }
    return PersistenceTest(
        index=y.index,
        sequence=seq,
        stats=stats,
        J=J,
        crit=crit,
        break_positions=breaks,
        modified=modify(stats, J, b) if b is not None else None,
        wild=(
            wild_bootstrap(y.to_numpy(), reps=wild_reps, trim=trim, seed=seed + 7)
            if wild_reps
            else None
        ),
    )
