"""The long annual crude oil price series, 1861 to present.

DR2009 uses BP's Statistical Review of World Energy series, which is a splice of
three price quotes:

    1861-1944   US average
    1945-1983   Arabian Light posted at Ras Tanura
    1984-       Brent dated

BP's review is now published by the Energy Institute.  The EI website serves its
workbook only to interactive browsers, so by default we read the identical
series as redistributed by Our World in Data, which cites the Energy Institute
Statistical Review of World Energy as its source and offers a keyless CSV.
OWID publishes the money-of-the-day price per cubic metre; we convert to dollars
per barrel (1 m3 = 6.2898 bbl) and deflate in :mod:`oilstorage.sources.cpi`
rather than relying on a precomputed real series.

If you would rather use the EI workbook directly (it also carries EI's own
real-terms column), download ``EI-Stats-Review-ALL-data.xlsx`` from
https://www.energyinst.org/statistical-review/resources-and-data-downloads
and drop it in ``data/external/``; :func:`nominal_annual` prefers it when found.
"""

from __future__ import annotations

import pandas as pd

from ..config import EXTERNAL
from .http import fetch

OWID_URL = "https://ourworldindata.org/grapher/crude-oil-prices.csv?csvType=full"

BBL_PER_CUBIC_METRE = 6.2898

EI_WORKBOOK_GLOB = "EI-Stats-Review*.xlsx"
EI_PRICE_SHEET_HINTS = ("crude prices since 1861", "oil crude prices")


def _from_owid(*, max_age: float | None = None) -> pd.Series:
    path = fetch(OWID_URL, suffix="_owid_crude.csv", max_age=max_age)
    df = pd.read_csv(path)
    value_col = [c for c in df.columns if c not in ("Entity", "Code", "Year")][0]
    world = df[df["Code"] == "OWID_WRL"]
    s = world.set_index("Year")[value_col].astype(float) / BBL_PER_CUBIC_METRE
    s.index.name = "year"
    s.name = "price_nominal"
    s.attrs["source"] = "Energy Institute Statistical Review via Our World in Data"
    return s.sort_index()


def _from_ei_workbook() -> pd.Series | None:
    paths = sorted(EXTERNAL.glob(EI_WORKBOOK_GLOB))
    if not paths:
        return None
    path = paths[-1]
    xl = pd.ExcelFile(path)
    sheet = next(
        (s for s in xl.sheet_names if any(h in s.lower() for h in EI_PRICE_SHEET_HINTS)),
        None,
    )
    if sheet is None:
        sheet = next((s for s in xl.sheet_names if "1861" in s), None)
    if sheet is None:
        return None
    raw = xl.parse(sheet, header=None)
    # The sheet is a title block followed by: year | money of the day | real.
    num = raw.apply(pd.to_numeric, errors="coerce")
    counts = num.apply(lambda c: c.between(1861, 2100).sum())
    year_col = counts.idxmax()
    rows = num[num[year_col].between(1861, 2100)]
    value_cols = [c for c in num.columns if c != year_col and rows[c].notna().sum() > 100]
    if not value_cols:
        return None
    s = rows.set_index(year_col)[value_cols[0]].astype(float).dropna()
    s.index = s.index.astype(int)
    s.index.name = "year"
    s.name = "price_nominal"
    s.attrs["source"] = f"Energy Institute Statistical Review workbook ({path.name})"
    return s.sort_index()


def nominal_annual(
    *, prefer_workbook: bool = True, max_age: float | None = None
) -> pd.Series:
    """Annual nominal crude price in $/bbl, 1861 onwards."""
    if prefer_workbook:
        s = _from_ei_workbook()
        if s is not None:
            return s
    return _from_owid(max_age=max_age)


def extend_with_fred(nominal: pd.Series, *, max_age: float | None = None) -> pd.Series:
    """Extend the annual series to the current year with Brent from FRED.

    The EI/OWID series is annual and lands months after year end, so the latest
    one or two years can be missing.  Brent dated is the quote EI itself uses
    from 1984 onwards, so appending the FRED Brent monthly average is a
    like-for-like extension.  Years already present are never overwritten, and
    a year is only added once at least six months have been published.
    """
    from . import fred

    brent = fred.series("MCOILBRENTEU", max_age=max_age)
    yearly = brent.groupby(brent.index.year).mean()
    months = brent.groupby(brent.index.year).size()
    out = nominal.copy()
    added = []
    for year, value in yearly.items():
        if year not in out.index and months[year] >= 6:
            out.loc[int(year)] = float(value)
            added.append(int(year))
    out = out.sort_index()
    out.attrs = dict(nominal.attrs)
    out.attrs["extended_years"] = added
    out.attrs["partial_year_months"] = {
        y: int(months[y]) for y in added if months[y] < 12
    }
    return out


def real_annual(
    *, base_year: int | None = None, max_age: float | None = None
) -> pd.DataFrame:
    """Annual nominal and real (deflated) crude price, 1861 onwards.

    ``base_year`` defaults to the last year in the sample, so the series is
    quoted in roughly current dollars.
    """
    from . import cpi

    nominal = extend_with_fred(nominal_annual(max_age=max_age), max_age=max_age)
    deflator = cpi.annual(max_age=max_age)
    years = nominal.index.intersection(deflator.index)
    if base_year is None:
        base_year = int(years.max())
    base = float(deflator.loc[base_year])
    df = pd.DataFrame(
        {"price_nominal": nominal.loc[years], "cpi": deflator.loc[years]}
    )
    df["price_real"] = df["price_nominal"] * base / df["cpi"]
    df.attrs["base_year"] = base_year
    df.attrs["source"] = nominal.attrs.get("source", "")
    df.attrs["extended_years"] = nominal.attrs.get("extended_years", [])
    return df
