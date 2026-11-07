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
    "describe_sources",
]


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
            "US GDP deflator / CPI as used by BP-EI",
            degraded=True,
        ),
    ]
    notes = [
        f"real price quoted in {df.attrs.get('base_year')} dollars",
        "BP/EI deflate with the GDP deflator; we use CPI, so real *levels* can "
        "differ a little from DR2009's printed table. The break tests run on "
        "log growth and are insensitive to this.",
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
