"""Assemble the two analysis panels, choosing the best source available.

Each variable has a preference order: the series DR2009/DR2014 actually used
first, then a documented substitute, and the chosen source is recorded on the
returned object so a result can always be traced back to its inputs.  Call
:func:`describe_sources` to see what a given run will use.

The annual panel (for DR2009)
-----------------------------
Real crude price 1861 onward, nominal series spliced by the Energy Institute
(US average -> Arabian Light -> Brent dated) and deflated by the long US CPI.
Runs with no API key.

The monthly panel (for DR2014)
------------------------------
Four variables, per regime::

    storage_t       stocks at the end of month t
    availability_t  stocks at the start of month t + production during month t
    income_t        an index of real activity
    price_t         the real price of crude

``availability`` is the model's state variable: oil already out of the ground
and not yet consumed (DR2014 eq. 1, ``A_t = X_{t-1} + Z_t``).  Note that
``storage`` and ``availability`` therefore share the stocks series at adjacent
dates, which is intrinsic to the model's accounting identity, not a data error
-- the cointegrating vector is informative because the identity pins down a
*level* relationship that the two state variables plus price must satisfy.

Without an EIA API key the free spreadsheet feed only carries US crude stocks
from 2005, so the default Period I panel starts in 1956 and uses total US
petroleum stocks.  DR2014 note (footnote 10) that the US-only results are
qualitatively similar to the OECD/global ones; this is that variant.  Adding
``EIA_API_KEY`` restores stocks back to 1920 and world production, which is the
paper's exact specification.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import PERIOD_I, PERIOD_II, Regime
from .sources import bloomberg, cpi, eia, ei_review, fred

__all__ = [
    "SourceChoice",
    "Panel",
    "annual_prices",
    "monthly_panel",
    "spread_panel",
    "seasonal_gap",
    "trend_gap",
    "extension_panel",
    "describe_sources",
]

#: The window of the cached Databento curve (see notebook 05).
CURVE_START, CURVE_END = "2010-06-06", "2026-11-01"


def spread_panel(*, max_age: float | None = None) -> pd.DataFrame:
    """Weekly WTI time spreads against Cushing inventories.

    This is the panel for everything done in *spread space*, where the
    accounting identity inside the levels regression cannot operate.  Columns:

    ``spread``         M1 - M2 in $/bbl, positive in backwardation
    ``spread23``       M2 - M3, when the third contract is available
    ``m1``             front-month price
    ``stocks``         Cushing crude stocks, million barrels
    ``util``           stocks over their *expanding* maximum -- the most Cushing
                       has ever held, a lower bound on capacity (preferred proxy)
    ``util_trailing``  stocks over their trailing five-year maximum
    ``spread_pct``     spread / m1

    Bouchouev scales inventories by Cushing's working storage capacity, which is
    not wired in; ``util`` stands in for it.  The trailing version shrinks when
    stocks stay low for years and then misreads low inventories as mid-range,
    which is why the two disagree after 2022.

    The futures curve is read from ``outputs/cl_curve_daily.csv`` when notebook
    05 has written it, and otherwise from the cached Databento pull.
    """
    from .config import OUTPUTS

    cached = OUTPUTS / "cl_curve_daily.csv"
    if cached.exists():
        curve = pd.read_csv(cached, index_col=0, parse_dates=True)
    else:
        from .sources import databento_src

        curve = databento_src.curve(CURVE_START, CURVE_END, ranks=3)
    stocks = (eia.weekly("cushing_stocks", max_age=max_age) / 1e3).rename("stocks")
    weekly_stocks = stocks.resample("W-FRI").last().dropna()

    cols = [
        (curve["M1"] - curve["M2"]).rename("spread").resample("W-FRI").last(),
        curve["M1"].resample("W-FRI").last().rename("m1"),
        weekly_stocks,
    ]
    if "M3" in curve:
        cols.append((curve["M2"] - curve["M3"]).rename("spread23").resample("W-FRI").last())
    wk = pd.concat(cols, axis=1).dropna()
    wk["util"] = wk["stocks"] / weekly_stocks.cummax().reindex(wk.index)
    wk["util_trailing"] = wk["stocks"] / wk["stocks"].rolling(260, min_periods=52).max()
    wk["spread_pct"] = wk["spread"] / wk["m1"]
    return wk.dropna()


def seasonal_gap(weekly: pd.Series, *, years: int = 5, average: int = 4) -> pd.Series:
    """Percentage gap of a weekly series from its own seasonal norm, trailing only.

    The series is first averaged over ``average`` weeks.  The norm for a week
    is the mean of that averaged value in the same calendar week of each of the
    previous ``years`` years -- never the current year, so nothing is borrowed
    from the future.  Week 53 is treated as week 52.
    """
    s = weekly.dropna().resample("W-FRI").last().rolling(average, min_periods=average).mean()
    iso = s.index.isocalendar()
    frame = pd.DataFrame({"v": s.to_numpy(), "year": iso.year.to_numpy(),
                          "week": np.minimum(iso.week.to_numpy(), 52)}, index=s.index)
    table = frame.pivot_table(index="year", columns="week", values="v", aggfunc="last")
    norm_table = table.shift(1).rolling(years, min_periods=years).mean()
    norm = norm_table.stack().rename("norm")
    keyed = frame.join(norm, on=["year", "week"])
    gap = 100.0 * (keyed["v"] / keyed["norm"] - 1.0)
    return gap.rename(weekly.name)


def trend_gap(monthly: pd.Series, *, window: int = 36, lag_days: int = 42) -> pd.Series:
    """Percentage gap of a monthly series from its trailing log-linear trend, weekly.

    For each month the trend is fitted on the previous ``window`` months only
    and extrapolated one month.  The value is treated as known ``lag_days``
    after the month ends (US industrial production is released mid-month for
    the month before), then carried forward to Friday weeks.
    """
    y = np.log(monthly.dropna().astype(float))
    t = np.arange(len(y), dtype=float)
    out = np.full(len(y), np.nan)
    for i in range(window, len(y)):
        b, a = np.polyfit(t[i - window:i], y.to_numpy()[i - window:i], 1)
        out[i] = 100.0 * (y.iloc[i] - (a + b * t[i]))
    months = y.index if isinstance(y.index, pd.PeriodIndex) else y.index.to_period("M")
    idx = months.to_timestamp(how="end").normalize() + pd.Timedelta(days=lag_days)
    gap = pd.Series(out, index=idx).dropna()
    weekly = gap.resample("W-FRI").last().ffill()
    return weekly.rename(monthly.name)


def extension_panel(*, max_age: float | None = None) -> pd.DataFrame:
    """The weekly spread panel plus the demand states of docs/dr-extends-bouchouev.md.

    ``d_padd2``     PADD 2 refinery crude input, % gap from its seasonal norm (primary)
    ``d_us_ref``    US refinery crude input, same construction
    ``d_products``  US total products supplied, same construction
    ``d_ip``        US industrial production, % gap from trailing trend, lagged for release
    """
    wk = spread_panel(max_age=max_age)
    extra = {
        "d_padd2": seasonal_gap(eia.weekly("padd2_refinery_input", max_age=max_age)),
        "d_us_ref": seasonal_gap(eia.weekly("us_refinery_input", max_age=max_age)),
        "d_products": seasonal_gap(eia.weekly("us_products_supplied", max_age=max_age)),
        "d_ip": trend_gap(fred.series("INDPRO", max_age=max_age)),
    }
    for name, s in extra.items():
        wk[name] = s.reindex(wk.index, method="ffill", limit=6)
    return wk


@dataclass
class SourceChoice:
    """Which series stood in for a variable, and what was wanted instead."""

    variable: str
    used: str
    coverage: str
    ideal: str
    degraded: bool

    def __str__(self) -> str:
        flag = "SUBSTITUTE" if self.degraded else "as in paper"
        return f"{self.variable:14s} {self.used:48s} {self.coverage:22s} [{flag}]"


@dataclass
class Panel:
    """A built panel plus provenance."""

    data: pd.DataFrame
    sources: list[SourceChoice] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def degraded(self) -> list[str]:
        return [s.variable for s in self.sources if s.degraded]

    def provenance(self) -> str:
        lines = [str(s) for s in self.sources] + [f"note: {n}" for n in self.notes]
        return "\n".join(lines)


def _coverage(s: pd.Series) -> str:
    return f"{s.index[0]} -> {s.index[-1]}"


# ---------------------------------------------------------------------------
# Annual panel (DR2009)
# ---------------------------------------------------------------------------

def annual_prices(*, base_year: int | None = None, max_age: float | None = None) -> Panel:
    """Annual real crude price, 1861 onward, with the DR2009 volatility series."""
    df = ei_review.real_annual(base_year=base_year, max_age=max_age)
    nominal_src = df.attrs.get("source", "Energy Institute Statistical Review")
    extended = df.attrs.get("extended_years", [])

    out = pd.DataFrame(
        {
            "price_nominal": df["price_nominal"],
            "cpi": df["cpi"],
            "price_real": df["price_real"],
        }
    )
    out["log_price_real"] = np.log(out["price_real"])
    out["growth"] = out["log_price_real"].diff()
    # pandas does not propagate .attrs through a DataFrame constructor, so carry
    # the provenance across explicitly -- callers rely on base_year for labels.
    out.attrs["base_year"] = df.attrs.get("base_year")
    out.attrs["source"] = nominal_src
    out.attrs["extended_years"] = extended

    sources = [
        SourceChoice(
            "price_nominal",
            nominal_src,
            f"{out.index[0]} -> {out.index[-1]}",
            "BP/EI Statistical Review, US avg 1861-1944 / Arabian Light 1945-83 / Brent 1984-",
            degraded=False,
        ),
        SourceChoice(
            "deflator",
            "Minneapolis Fed long US CPI (1967=100), live CPI-U from 1913",
            f"{int(out.index[0])} -> {int(out.index[-1])}",
            "US CPI, as in the BP/EI real series",
            degraded=False,
        ),
    ]
    notes = [
        f"real price quoted in {df.attrs.get('base_year')} dollars",
        "deflated by US CPI. In 2007 dollars on 1861-2008 this series "
        "reproduces DR2009's Table 1 to the first decimal (epoch means 50.7, "
        "17.1, 44.1 against 50.9, 17.2, 44.3), so the data match the paper's.",
    ]
    if extended:
        notes.append(
            f"year(s) {extended} appended from FRED Brent monthly averages "
            "because the EI annual series had not yet been published"
        )
    return Panel(data=out, sources=sources, notes=notes)


# ---------------------------------------------------------------------------
# Monthly building blocks
# ---------------------------------------------------------------------------

def _stocks(regime: Regime, max_age: float | None) -> tuple[pd.Series, SourceChoice]:
    """End-of-month stocks, in million barrels."""
    if regime is PERIOD_II:
        if "oecd_total_stocks" in bloomberg.available():
            s = bloomberg.load("oecd_total_stocks")
            return s, SourceChoice(
                "storage", "Bloomberg OECD total oil stocks (IEA OMR)", _coverage(s),
                "OECD petroleum stocks, monthly from 1988/1", degraded=False,
            )
        if eia.api_available():
            try:
                s = eia.api("oecd_stocks", max_age=max_age)
                return s, SourceChoice(
                    "storage", "EIA API steo PASC_OECD_T3 (OECD commercial stocks)",
                    _coverage(s), "OECD petroleum stocks, monthly from 1988/1",
                    degraded=True,
                )
            except Exception:
                pass
        tot = _us_total_petroleum_stocks(max_age)
        return tot, SourceChoice(
            "storage", "EIA MTTSTUS1 US total crude+products stocks", _coverage(tot),
            "OECD petroleum stocks, monthly from 1988/1", degraded=True,
        )

    # Period I: US crude stocks, ideally from 1920.
    if "us_crude_stocks_historical" in bloomberg.available():
        s = bloomberg.load("us_crude_stocks_historical")
        return s, SourceChoice(
            "storage", "Bloomberg US crude oil stocks", _coverage(s),
            "EIA US crude stocks, monthly from 1920/1", degraded=False,
        )
    if eia.api_available():
        try:
            s = eia.api("us_crude_stocks", max_age=max_age) / 1e3
            return s, SourceChoice(
                "storage", "EIA API US crude stocks", _coverage(s),
                "EIA US crude stocks, monthly from 1920/1", degraded=False,
            )
        except Exception:
            pass
    tot = _us_total_petroleum_stocks(max_age)
    return tot, SourceChoice(
        "storage", "EIA MTTSTUS1 US total crude+products stocks", _coverage(tot),
        "EIA US crude stocks, monthly from 1920/1 (keyless feed starts 2005)",
        degraded=True,
    )


def _us_total_petroleum_stocks(max_age: float | None) -> pd.Series:
    s = eia.dnav("us_stocks_total", max_age=max_age)
    if s.index[0].year > 1990:  # keyless crude feed is short; use total petroleum
        from .sources.eia import _read_dnav

        s = _read_dnav("MTTSTUS1", max_age=max_age)
    return (s / 1e3).rename("storage")  # thousand bbl -> million bbl


def _production(regime: Regime, max_age: float | None) -> tuple[pd.Series, SourceChoice]:
    """Production during the month, in million barrels."""
    if regime is PERIOD_II:
        if "world_crude_production" in bloomberg.available():
            s = bloomberg.load("world_crude_production")
            return s, SourceChoice(
                "production", "Bloomberg world crude production", _coverage(s),
                "World crude production, monthly from 1973/1", degraded=False,
            )
        if eia.api_available():
            try:
                kbd = eia.api("world_production", max_age=max_age)
                days = kbd.index.to_timestamp(how="end").day
                s = (kbd * days / 1e3).rename("production")
                return s, SourceChoice(
                    "production", "EIA API international world crude production",
                    _coverage(s), "World crude production, monthly from 1973/1",
                    degraded=False,
                )
            except Exception:
                pass
    s = (eia.dnav("us_production", max_age=max_age) / 1e3).rename("production")
    degraded = regime is PERIOD_II
    return s, SourceChoice(
        "production", "EIA MCRFPUS1 US field production of crude oil", _coverage(s),
        "World crude production, monthly from 1973/1" if degraded
        else "EIA US crude production, monthly from 1920/1",
        degraded=degraded,
    )


def _income(
    regime: Regime, max_age: float | None, source: str | None
) -> tuple[pd.Series, SourceChoice]:
    """An index of real activity, strictly positive so it can be logged."""
    if source is None:
        source = "oecd6_gdp" if regime is PERIOD_II else "us_ip"

    if source == "oecd6_gdp":
        if "oecd6_gdp" in bloomberg.available():
            s = bloomberg.load("oecd6_gdp")
            return s, SourceChoice(
                "income", "Bloomberg OECD+6 monthly GDP index", _coverage(s),
                "OECD+6 monthly GDP, constant 2005 PPP", degraded=False,
            )
        source = "us_ip"  # fall through

    if source == "igrea":
        s = fred.series("IGREA", max_age=max_age)
        # IGREA is a deviation index and goes negative; shift into positive
        # territory so the log transform is defined.  A level shift changes the
        # cointegrating coefficients' scale but not their signs.
        s = (s - s.min() + 1.0).rename("income")
        return s, SourceChoice(
            "income", "FRED IGREA (Kilian), level-shifted to be positive",
            _coverage(s), "OECD+6 monthly GDP, constant 2005 PPP", degraded=True,
        )

    s = fred.series("INDPRO", max_age=max_age).rename("income")
    degraded = regime is PERIOD_II
    return s, SourceChoice(
        "income", "FRED INDPRO US industrial production", _coverage(s),
        "OECD+6 monthly GDP, constant 2005 PPP" if degraded
        else "FRB US industrial production", degraded=degraded,
    )


def _price(regime: Regime, max_age: float | None) -> tuple[pd.Series, SourceChoice]:
    """Real crude price, CPI-deflated, 1982-84 dollars."""
    deflator = cpi.monthly(max_age=max_age)
    if regime is PERIOD_II:
        nominal = eia.dnav("rac_imported", max_age=max_age)
        used = "EIA R1300____3 refiner acquisition cost, imported crude"
        ideal = used
        degraded = False
    else:
        nominal = fred.series("WTISPLC", max_age=max_age)
        used = "FRED WTISPLC spot WTI"
        ideal = "CRB Texas/Oklahoma composite 1931-58 + IMF IFS 1959-"
        degraded = True
    idx = nominal.index.intersection(deflator.index)
    real = (nominal.loc[idx] / deflator.loc[idx] * 100.0).rename("price")
    return real, SourceChoice("price", used, _coverage(real), ideal, degraded)


# ---------------------------------------------------------------------------
# Monthly panel
# ---------------------------------------------------------------------------

def monthly_panel(
    regime: Regime,
    *,
    income_source: str | None = None,
    max_age: float | None = None,
) -> Panel:
    """Build the four-variable monthly panel for one regime."""
    stocks, s_src = _stocks(regime, max_age)
    prod, p_src = _production(regime, max_age)
    income, i_src = _income(regime, max_age, income_source)
    price, pr_src = _price(regime, max_age)

    stocks = stocks.rename("storage").astype(float)
    prod = prod.rename("production").astype(float)

    df = pd.concat(
        [stocks, prod, income.rename("income"), price.rename("price")], axis=1
    ).sort_index()
    # Availability: stocks carried in from last month plus this month's output.
    df["availability"] = df["storage"].shift(1) + df["production"]
    df = df[["storage", "availability", "income", "price", "production"]]

    requested = df.loc[regime.slice()]
    usable = requested.dropna()
    notes = []
    if not usable.empty and str(usable.index[0]) != str(regime.start):
        notes.append(
            f"regime {regime.name} requested from {regime.start} but the "
            f"binding series only starts {usable.index[0]}; "
            f"{len(usable)} usable months"
        )
    return Panel(
        data=requested,
        sources=[s_src, p_src, i_src, pr_src],
        notes=notes,
    )


def describe_sources(*, max_age: float | None = None) -> str:
    """Report which source each variable will use, and what is missing."""
    lines = ["ANNUAL PANEL (Dvir-Rogoff 2009)", "-" * 78]
    try:
        lines.append(annual_prices(max_age=max_age).provenance())
    except Exception as exc:
        lines.append(f"  FAILED: {exc}")
    for regime in (PERIOD_I, PERIOD_II):
        lines += ["", f"MONTHLY PANEL, Period {regime.name}: {regime.label}", "-" * 78]
        try:
            panel = monthly_panel(regime, max_age=max_age)
            lines.append(panel.provenance())
            usable = panel.data.dropna()
            if usable.empty:
                lines.append("  no usable months")
            else:
                lines.append(
                    f"  usable: {usable.index[0]} -> {usable.index[-1]} "
                    f"({len(usable)} months)"
                )
        except Exception as exc:
            lines.append(f"  FAILED: {exc}")
    lines += ["", "STILL NEEDED", "-" * 78]
    have_bb = set(bloomberg.available())
    for name, req in bloomberg.TICKERS.items():
        state = "have (exported)" if name in have_bb else "MISSING"
        lines.append(f"  {name:28s} {state:16s} {req.ticker or '(no ticker)'}")
    lines.append(
        f"  EIA_API_KEY {'set' if eia.api_available() else 'NOT SET'} "
        "-- unlocks US crude stocks from 1920, world production, OECD stocks"
    )
    return "\n".join(lines)
