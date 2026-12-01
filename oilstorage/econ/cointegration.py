"""Cointegration stage of DR2014: unit roots, Johansen rank, then a VECM.

The paper's empirical argument runs in three steps, and so does this module.

1. **Establish that the four series are integrated.**  DR2014 use the GLS
   version of the Dickey-Fuller test (Elliott, Rothenberg and Stock) on each
   series within each sub-period and fail to reject a unit root in every case.
   :func:`unit_root_table`.

2. **Establish that they are cointegrated.**  The storage model has a stable
   rational-expectations equilibrium, so for any value of the state variables
   there are matching equilibrium levels of storage and price.  That is a
   testable restriction: ``g' s_t`` must be stationary even though each element
   of ``s_t = (storage, availability, income, price)`` is not.  If no
   cointegrating vector exists, the storage model cannot be the simplest
   account of the market.  :func:`johansen` runs the trace test, with lag order
   chosen by HQ (DR2014 pick HQ because it is consistent for the true lag
   order).

3. **Estimate the vector and check its signs.**  :func:`vecm` estimates

       d s_t = a_0 + a g' s_{t-1} + L_1 d s_{t-1} + ... + L_k d s_{t-k} + u_t

   with a constant and twelve seasonal dummies, normalising the storage
   coefficient to one.  The model's prediction is about the *signs* of
   ``g``, and they differ across regimes:

   =============  =======================  =======================
   coefficient    Period I (flexible)      Period II (restricted)
   =============  =======================  =======================
   availability   g2 < 0                   g2 < 0
   income         g3 > 0                   g3 < 0
   price          g4 > 0                   g4 < 0
   =============  =======================  =======================

   A negative coefficient means a *positive* long-run relationship with
   storage, since the relation is written ``g's_t = 0``.  The sign flip on
   price between the two columns is the paper's headline: when supply cannot
   accommodate demand, a price rise signals further rises, so rational
   arbitrageurs accumulate rather than release stocks, and inventories and
   price co-move.  That is speculative storage, and it is what makes storage
   amplify rather than damp shocks.

Deterministic terms
-------------------
DR2014 write the model with a constant ``a_0`` outside the cointegrating
relation, "accounting for the possible existence of time trends in some of the
component series", and their Table 1 critical values (47.21, 29.68) are the
unrestricted-constant case.  That is ``deterministic="co"`` here and it is the
default.  The alternative ``"ci"`` restricts the constant to the cointegrating
relation; it rules out linear trends in the levels and is *not* what the paper
estimates.  The choice is not innocuous: on the paper's Period II window the
sign of the price coefficient depends on it.

Logs or levels
--------------
DR2014 do not say cleanly.  Table 2's note mentions "log of inventories", but
the text reads the availability coefficient as a "linear effect" and calls the
price coefficient large because "storage is measured in millions of barrels",
which is levels.  :func:`run_regime` defaults to logs and takes ``log=False``;
report both.

Seasonal dummies
----------------
``coint_johansen`` has no seasonal-dummy option, so for the rank test we remove
monthly means first (adding the grand mean back so levels are unchanged) and
note it; the VECM estimates in :func:`vecm` carry ``seasons=12`` directly, which
is what the reported table depends on.

The accounting identity inside this regression
----------------------------------------------
Read this before interpreting any coefficient.  Availability is *constructed*
as ``stocks(t-1) + production(t)`` and storage is ``stocks(t)``, so

    availability(t) - storage(t)  ==  apparent use(t)

by identity.  Two of the four variables therefore differ by consumption, and
"storage, availability, income and price are cointegrated" is the same
statement as "apparent use is cointegrated with income and price" -- a long-run
demand function.  Any model in which oil use is tied to income and price
delivers it; the storage arbitrage condition is not needed and is not tested.

When the estimated vector is that identity vector, ``g_availability`` is -1
in levels and ``g_income``, ``g_price`` are the income and price terms of the
use relation.  DR2014's Period I availability coefficient is -0.97 (s.e. 0.05).
Their Period II one is -2.60, and their own trace test there rejects rank <= 1
at 5%, so that vector is a combination of two.  :func:`identity_restriction_test`
tests the restriction directly: on our data it is not rejected in Period II
and is rejected on the 1956-72 Period I window.  Their unexplained Period II
income sign (+37.75) is what a demand relation predicts -- use rises with
income -- and their price sign (-22.57), read as speculative storage, is what a
downward-sloping demand curve predicts.

The model agrees.  ``P = ((A - X)/Y)^-gamma`` holds exactly in every regime, so
holding availability and income fixed, storage and price are tied by the demand
curve alone.  On model-simulated data this regression returns (1, -1, 0, 0)
under restricted supply, with income and price signs at coin-flip rates.

:func:`identity_check` reports all of this for a panel.  Bouchouev makes the
underlying point about the same identity (*Virtual Barrels*, eq. 3.2): it "does
not represent any model or assumption", and demand is in practice
"synthetically reconstructed" from it.  See ``docs/replication-audit.md``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..config import COINT_VARS, Regime

__all__ = [
    "unit_root_table",
    "deseasonalise",
    "select_lag",
    "JohansenResult",
    "johansen",
    "VecmResult",
    "vecm",
    "identity_check",
    "identity_restriction_test",
    "run_regime",
]


# ---------------------------------------------------------------------------
# Step 1: unit roots
# ---------------------------------------------------------------------------

def unit_root_table(
    panel: pd.DataFrame, *, trend: str = "ct", max_lags: int | None = None
) -> pd.DataFrame:
    """DF-GLS (Elliott-Rothenberg-Stock) on each column, levels and differences.

    A failure to reject in levels together with a rejection in differences is
    the I(1) evidence DR2014 rely on.
    """
    import warnings

    from arch.unitroot import DFGLS

    rows = []
    for name in panel.columns:
        s = panel[name].dropna()
        for label, x in (("level", s), ("difference", s.diff().dropna())):
            try:
                with warnings.catch_warnings():
                    # arch 6.x indexes a pandas Series positionally internally.
                    warnings.simplefilter("ignore", FutureWarning)
                    t = DFGLS(
                        np.asarray(x, dtype=float), trend=trend, max_lags=max_lags
                    )
                    _ = t.stat, t.pvalue, t.lags
                rows.append(
                    {
                        "series": name,
                        "transform": label,
                        "stat": t.stat,
                        "pvalue": t.pvalue,
                        "lags": t.lags,
                        "cv_5%": t.critical_values.get("5%"),
                        "rejects_unit_root_5%": t.pvalue < 0.05,
                    }
                )
            except Exception as exc:  # pragma: no cover
                rows.append(
                    {"series": name, "transform": label, "stat": np.nan,
                     "pvalue": np.nan, "lags": np.nan, "cv_5%": np.nan,
                     "rejects_unit_root_5%": None, "error": str(exc)[:80]}
                )
    return pd.DataFrame(rows).set_index(["series", "transform"])


# ---------------------------------------------------------------------------
# Step 2: Johansen trace test
# ---------------------------------------------------------------------------

def deseasonalise(panel: pd.DataFrame) -> pd.DataFrame:
    """Remove monthly means, adding each series' grand mean back."""
    if not isinstance(panel.index, pd.PeriodIndex):
        return panel
    month = panel.index.month
    out = panel.copy()
    for col in panel.columns:
        s = panel[col]
        out[col] = s - s.groupby(month).transform("mean") + s.mean()
    return out


def select_lag(
    panel: pd.DataFrame,
    *,
    maxlags: int = 24,
    criterion: str = "hqic",
    seasons: int = 12,
    deterministic: str = "co",
) -> int:
    """Lag order for the differenced terms, by information criterion.

    DR2014 choose by HQ, which is consistent for the true lag order (their
    footnote 15 notes the Johansen rank result is insensitive to this choice
    while the VECM coefficient magnitudes are not).
    """
    from statsmodels.tsa.vector_ar.vecm import select_order

    res = select_order(
        panel.to_numpy(dtype=float),
        maxlags=maxlags,
        deterministic=deterministic,
        seasons=seasons,
    )
    return int(max(1, getattr(res, criterion)))


@dataclass
class JohansenResult:
    """Trace-test output for every candidate rank."""

    table: pd.DataFrame
    k_ar_diff: int
    n_obs: int
    eigenvalues: np.ndarray
    eigenvectors: np.ndarray
    deseasonalised: bool

    def rank(self, level: str = "5%") -> int:
        """Smallest rank whose trace statistic no longer rejects."""
        col = f"cv_{level}"
        for _, row in self.table.iterrows():
            if row["trace"] <= row[col]:
                return int(row["r0"])
        return int(self.table["r0"].max() + 1)


def johansen(
    panel: pd.DataFrame,
    *,
    k_ar_diff: int | None = None,
    det_order: int = 0,
    seasonal: bool = True,
) -> JohansenResult:
    """Johansen trace test for the cointegrating rank.

    ``det_order=0`` puts a constant in the cointegrating relation, matching
    DR2014's "tests include a constant and seasonal dummies".
    """
    from statsmodels.tsa.vector_ar.vecm import coint_johansen

    data = deseasonalise(panel) if seasonal else panel
    data = data.dropna()
    if k_ar_diff is None:
        k_ar_diff = select_lag(data)
    res = coint_johansen(data.to_numpy(dtype=float), det_order, k_ar_diff)
    n = data.shape[1]
    table = pd.DataFrame(
        {
            "r0": np.arange(n),
            "trace": res.lr1,
            "cv_10%": res.cvt[:, 0],
            "cv_5%": res.cvt[:, 1],
            "cv_1%": res.cvt[:, 2],
            "max_eig": res.lr2,
            "cv_max_5%": res.cvm[:, 1],
        }
    )
    table["rejects_5%"] = table["trace"] > table["cv_5%"]
    return JohansenResult(
        table=table,
        k_ar_diff=k_ar_diff,
        n_obs=len(data) - k_ar_diff - 1,
        eigenvalues=res.eig,
        eigenvectors=res.evec,
        deseasonalised=bool(seasonal),
    )


# ---------------------------------------------------------------------------
# Step 3: VECM
# ---------------------------------------------------------------------------

@dataclass
class VecmResult:
    """Estimated cointegrating vector and its agreement with the model."""

    beta: pd.Series
    se: pd.Series
    tvalues: pd.Series
    pvalues: pd.Series
    alpha: pd.DataFrame
    k_ar_diff: int
    n_obs: int
    expected_signs: tuple[int, ...] | None
    raw: object

    def summary(self) -> pd.DataFrame:
        df = pd.DataFrame(
            {
                "coefficient": self.beta,
                "std_error": self.se,
                "t": self.tvalues,
                "p": self.pvalues,
            }
        )
        df["long_run_rel_with_storage"] = np.where(
            df["coefficient"] < 0, "positive", "negative"
        )
        if self.expected_signs is not None:
            exp = pd.Series(self.expected_signs, index=self.beta.index)
            df["expected_sign"] = exp
            df["actual_sign"] = np.sign(df["coefficient"]).astype(int)
            df["matches_model"] = df["actual_sign"] == df["expected_sign"]
            df.loc[self.beta.index[0], "matches_model"] = True  # normalised
        return df

    @property
    def matches(self) -> dict[str, bool]:
        s = self.summary()
        if "matches_model" not in s:
            return {}
        return s["matches_model"].to_dict()

    def chi2_significance(self) -> tuple[float, float]:
        """Joint significance of the cointegrating equation's free coefficients."""
        from scipy.stats import chi2

        free = self.beta.index[1:]
        t = self.tvalues.loc[free].to_numpy(dtype=float)
        t = t[np.isfinite(t)]
        stat = float((t ** 2).sum())
        return stat, float(chi2.sf(stat, len(t)))


def vecm(
    panel: pd.DataFrame,
    *,
    k_ar_diff: int,
    coint_rank: int = 1,
    seasons: int = 12,
    deterministic: str = "co",
    expected_signs: tuple[int, ...] | None = None,
) -> VecmResult:
    """Estimate a VECM and return the cointegrating vector.

    ``statsmodels`` normalises ``beta`` so its leading ``coint_rank`` rows are
    the identity; with storage ordered first that reproduces DR2014's
    normalisation of the storage coefficient to one.
    """
    from statsmodels.tsa.vector_ar.vecm import VECM

    data = panel.dropna()
    model = VECM(
        data.to_numpy(dtype=float),
        k_ar_diff=k_ar_diff,
        coint_rank=coint_rank,
        deterministic=deterministic,
        seasons=seasons,
    )
    res = model.fit()
    cols = list(data.columns)
    beta = pd.Series(res.beta[: len(cols), 0], index=cols, name="g")

    def _align(raw: np.ndarray) -> pd.Series:
        """Line a beta-companion array up with the variable names.

        ``statsmodels`` returns these with a row for every variable, the
        normalised one carrying a placeholder zero; older versions returned
        only the free rows.  Handle both, and mark the normalised row NaN
        rather than reporting a zero standard error for it.
        """
        arr = np.asarray(raw, dtype=float)[:, 0]
        if arr.size == len(cols) - coint_rank:
            arr = np.r_[np.full(coint_rank, np.nan), arr]
        arr = arr[: len(cols)].astype(float).copy()
        arr[:coint_rank] = np.nan
        return pd.Series(arr, index=cols)

    se = _align(res.stderr_beta)
    t = _align(res.tvalues_beta)
    p = _align(res.pvalues_beta)
    alpha = pd.DataFrame(res.alpha, index=cols, columns=[f"alpha{j+1}" for j in range(coint_rank)])
    return VecmResult(
        beta=beta,
        se=se,
        tvalues=t,
        pvalues=p,
        alpha=alpha,
        k_ar_diff=k_ar_diff,
        n_obs=len(data) - k_ar_diff - 1,
        expected_signs=expected_signs,
        raw=res,
    )


def identity_check(
    panel: pd.DataFrame, *, k_ar_diff: int = 1, seasons: int = 12
) -> dict:
    """How much of the four-variable vector is the accounting identity?

    ``panel`` must be in **levels** with columns ``storage``, ``availability``,
    ``income`` and ``price``.  Because availability is lagged storage plus
    production, ``availability - storage`` is apparent use.  This function

    * builds that series,
    * tests whether ``(use, income, price)`` is cointegrated on its own, and
    * reports the four-variable vector that would follow from the identity and
      that use relation alone: ``(1, -1, +b_income, +b_price)``.

    If the three-variable system is cointegrated and the implied vector is
    close to the estimated one, the four-variable result is a demand function
    plus an identity and carries no evidence about storage behaviour.
    """
    from statsmodels.tsa.vector_ar.vecm import VECM, coint_johansen

    data = panel[["storage", "availability", "income", "price"]].dropna()
    use = (data["availability"] - data["storage"]).rename("use")
    three = pd.concat([use, data["income"], data["price"]], axis=1)

    joh = coint_johansen(deseasonalise(three).to_numpy(dtype=float), 0, k_ar_diff)
    fit = VECM(
        three.to_numpy(dtype=float),
        k_ar_diff=k_ar_diff,
        coint_rank=1,
        deterministic="co",
        seasons=seasons,
    ).fit()
    b = np.asarray(fit.beta, dtype=float)[:3, 0]
    b_income, b_price = float(-b[1]), float(-b[2])
    return {
        "use_mean": float(use.mean()),
        "use_min": float(use.min()),
        "trace_r0": float(joh.lr1[0]),
        "cv_5%": float(joh.cvt[0, 1]),
        "use_cointegrated_5%": bool(joh.lr1[0] > joh.cvt[0, 1]),
        "use_on_income": b_income,
        "use_on_price": b_price,
        "implied_vector": (1.0, -1.0, b_income, b_price),
    }


def identity_restriction_test(
    panel: pd.DataFrame, *, k_ar_diff: int = 1, seasons: int = 12
) -> dict:
    """Likelihood-ratio test that the cointegrating vector is ``(1, -1, *, *)``.

    The accounting identity guarantees a vector of that form whenever apparent
    use is cointegrated with income and price.  This tests whether the
    estimated rank-one vector *is* that vector, by Johansen's (1991)
    restricted estimation ``beta = H phi`` with

        H = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, 0, 1]]

    for ``(storage, availability, income, price)``.  Short-run lags, an
    unrestricted constant and seasonal dummies are partialled out, as in
    :func:`vecm` with ``deterministic="co"``.  The statistic is
    ``T * [log(1 - rho_1) - log(1 - lambda_1)]``, chi-squared with one degree
    of freedom under the restriction.

    Not rejecting is what the identity reading predicts; rejecting means the
    estimated vector carries information beyond the identity (for example the
    stock level itself), though not necessarily storage behaviour.
    """
    from scipy.linalg import eigh
    from scipy.stats import chi2

    data = panel[["storage", "availability", "income", "price"]].dropna()
    z = data.to_numpy(dtype=float)
    k = int(k_ar_diff)
    dz = np.diff(z, axis=0)
    T = len(dz) - k
    y0, y1 = dz[k:], z[k:-1]
    lags = [dz[k - j:-j] for j in range(1, k + 1)]
    if isinstance(data.index, pd.PeriodIndex):
        season = np.asarray(data.index.month)[k + 1:] % seasons
    else:
        season = np.arange(k + 1, len(z)) % seasons
    dummies = [(season == s).astype(float) for s in range(1, seasons)]
    X = np.column_stack([np.ones(T)] + dummies + lags)

    def resid(Y: np.ndarray) -> np.ndarray:
        return Y - X @ np.linalg.lstsq(X, Y, rcond=None)[0]

    R0, R1 = resid(y0), resid(y1)
    S00, S01, S11 = R0.T @ R0 / T, R0.T @ R1 / T, R1.T @ R1 / T

    def first_pair(S01_: np.ndarray, S11_: np.ndarray) -> tuple[float, np.ndarray]:
        vals, vecs = eigh(S01_.T @ np.linalg.solve(S00, S01_), S11_)
        i = int(np.argmax(vals))
        return float(vals[i]), vecs[:, i]

    H = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
    lam, v = first_pair(S01, S11)
    rho, w = first_pair(S01 @ H, H.T @ S11 @ H)
    lr = float(T * (np.log(1 - rho) - np.log(1 - lam)))
    cols = list(data.columns)
    b_free = v / v[0]
    b_rest = H @ w
    b_rest = b_rest / b_rest[0]
    return {
        "n_obs": int(T),
        "k_ar_diff": k,
        "lr": lr,
        "p": float(chi2.sf(lr, 1)),
        "beta_unrestricted": dict(zip(cols, map(float, b_free))),
        "beta_restricted": dict(zip(cols, map(float, b_rest))),
        "rejects_5%": bool(chi2.sf(lr, 1) < 0.05),
    }


def run_regime(
    panel: pd.DataFrame,
    regime: Regime,
    *,
    variables: tuple[str, ...] = COINT_VARS,
    maxlags: int = 24,
    criterion: str = "hqic",
    k_ar_diff: int | None = None,
    log: bool = True,
    deterministic: str = "co",
) -> dict:
    """Run all three steps for one regime and collect the results.

    The returned dict also carries ``identity``, the output of
    :func:`identity_check` on the same sample in levels -- read it alongside
    the vector, because it says how much of the vector is an accounting
    identity rather than behaviour.
    """
    sub = panel.loc[regime.slice(), list(variables)].dropna()
    levels = sub.copy()
    if log:
        if (sub <= 0).any().any():
            bad = sub.columns[(sub <= 0).any()].tolist()
            raise ValueError(f"non-positive values prevent logs in {bad}")
        sub = np.log(sub)
    lag = k_ar_diff if k_ar_diff is not None else select_lag(
        sub, maxlags=maxlags, criterion=criterion, deterministic=deterministic
    )
    joh = johansen(sub, k_ar_diff=lag)
    est = vecm(
        sub,
        k_ar_diff=lag,
        deterministic=deterministic,
        expected_signs=regime.expected_signs,
    )
    return {
        "regime": regime,
        "sample": (str(sub.index[0]), str(sub.index[-1])),
        "n": len(sub),
        "log": log,
        "deterministic": deterministic,
        "k_ar_diff": lag,
        "unit_roots": unit_root_table(sub),
        "johansen": joh,
        "rank_5%": joh.rank("5%"),
        "vecm": est,
        "identity": identity_check(levels, k_ar_diff=lag),
        "identity_lr": identity_restriction_test(levels, k_ar_diff=lag),
    }
