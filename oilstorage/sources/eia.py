"""EIA petroleum quantities and prices.

Two access paths, in order of preference:

1. **Keyless spreadsheet downloads** from the Petroleum Navigator
   (``eia.gov/dnav/pet/hist_xls/<series>m.xls``).  These need no API key, cover
   the full history, and are what the loaders below use by default.
2. **EIA API v2**, used when ``EIA_API_KEY`` is set.  This is the only route to
   the international (world/OECD) tables and to the STEO, so the Period II
   quantity series fall back to it.

Series used in the replication
------------------------------
MCRFPUS1    US field production of crude oil, kbbl/month, 1920-01 onwards.
MCRSTUS1    US ending stocks of crude oil, kbbl, 1920-01 onwards (incl. SPR;
            the SPR did not exist before 1977, so this equals commercial
            stocks over all of DR2014 Period I).
MCESTUS1    US ending stocks of crude oil excluding SPR, kbbl, 2005-01 onwards.
R1300____3  US refiner acquisition cost of imported crude, $/bbl, 1974-01
            onwards.  DR2014's Period II price.
RWTC        WTI spot (Cushing), $/bbl, 1986-01 onwards.
"""

from __future__ import annotations

import pandas as pd

from ..config import api_key
from .http import fetch, FetchError

DNAV_URL = "https://www.eia.gov/dnav/pet/hist_xls/{series}m.xls"
API_URL = "https://api.eia.gov/v2/{route}/data/"

DNAV_SERIES = {
    "us_production": "MCRFPUS1",
    "us_stocks_total": "MCRSTUS1",
    "us_stocks_ex_spr": "MCESTUS1",
    "rac_imported": "R1300____3",
    "wti_spot": "RWTC",
}


def _read_dnav(series: str, *, max_age: float | None = None) -> pd.Series:
    path = fetch(
        DNAV_URL.format(series=series), suffix=f"_{series}.xls", max_age=max_age
    )
    xl = pd.ExcelFile(path)
    sheet = next((s for s in xl.sheet_names if s.lower().startswith("data")), xl.sheet_names[-1])
    df = xl.parse(sheet, header=2)
    date_col = df.columns[0]
    value_col = df.columns[1]
    out = (
        df.assign(**{date_col: pd.to_datetime(df[date_col])})
        .set_index(date_col)[value_col]
        .apply(pd.to_numeric, errors="coerce")
        .dropna()
    )
    out.index = out.index.to_period("M")
    out.name = series
    out.attrs["long_name"] = str(value_col)
    out.attrs["source"] = f"EIA Petroleum Navigator series {series}"
    return out


#: Weekly series, served from ``hist_xls/<series>w.xls``.  Cushing is the
#: delivery point of the WTI contract, which is why Bouchouev uses it to test
#: the storage theory (*Virtual Barrels*, sec. 3.4): the inventory sits where
#: the price is formed.
WEEKLY_URL = "https://www.eia.gov/dnav/pet/hist_xls/{series}w.xls"
WEEKLY_SERIES = {
    "cushing_stocks": "W_EPC0_SAX_YCUOK_MBBL",   # kbbl, weekly from 2004-04
    "padd2_stocks": "WCESTP21",                  # kbbl, weekly from 1990
    "us_stocks_ex_spr": "WCESTUS1",              # kbbl, weekly from 1982
    # Demand for crude, for docs/dr-extends-bouchouev.md.  PADD 2 (Midwest)
    # refineries draw on Cushing directly.
    "padd2_refinery_input": "WCRRIP22",          # kbbl/d, weekly from 1992
    "us_refinery_input": "WCRRIUS2",             # kbbl/d, weekly from 1982
    "us_products_supplied": "WRPUPUS2",          # kbbl/d, weekly from 1990
}


def weekly(name: str, *, max_age: float | None = None) -> pd.Series:
    """One of :data:`WEEKLY_SERIES`, indexed by the report's week-ending date."""
    if name not in WEEKLY_SERIES:
        raise KeyError(f"unknown series {name!r}; known: {sorted(WEEKLY_SERIES)}")
    code = WEEKLY_SERIES[name]
    path = fetch(WEEKLY_URL.format(series=code), suffix=f"_{code}_w.xls", max_age=max_age)
    xl = pd.ExcelFile(path)
    sheet = next((x for x in xl.sheet_names if x.lower().startswith("data")), xl.sheet_names[-1])
    df = xl.parse(sheet, header=2)
    date_col, value_col = df.columns[0], df.columns[1]
    out = (
        df.assign(**{date_col: pd.to_datetime(df[date_col])})
        .set_index(date_col)[value_col]
        .apply(pd.to_numeric, errors="coerce")
        .dropna()
    )
    out.name = name
    out.attrs["long_name"] = str(value_col)
    out.attrs["source"] = f"EIA Petroleum Navigator series {code} (weekly)"
    return out


def dnav(name: str, *, max_age: float | None = None) -> pd.Series:
    """Fetch one of :data:`DNAV_SERIES` by friendly name."""
    if name not in DNAV_SERIES:
        raise KeyError(f"unknown series {name!r}; known: {sorted(DNAV_SERIES)}")
    return _read_dnav(DNAV_SERIES[name], max_age=max_age).rename(name)


# ---------------------------------------------------------------------------
# API v2 (needed for the international and STEO tables)
# ---------------------------------------------------------------------------

#: Route / facet descriptions for the series that have no keyless equivalent.
API_SERIES = {
    "world_production": dict(
        route="international",
        params={
            "facets[productId][]": "53",       # crude oil incl. lease condensate
            "facets[activityId][]": "1",       # production
            "facets[countryRegionId][]": "WORL",
            "facets[unit][]": "TBPD",
        },
        note="World crude oil production, thousand bbl/day, monthly from 1973-01.",
    ),
    "oecd_stocks": dict(
        route="steo",
        params={"facets[seriesId][]": "PASC_OECD_T3"},
        note="OECD commercial crude + products stocks, million bbl, monthly from 1997-01.",
    ),
}


def api_available() -> bool:
    return api_key("EIA_API_KEY") is not None


def api(name: str, *, frequency: str = "monthly", max_age: float | None = None) -> pd.Series:
    """Fetch an API-only series.  Requires ``EIA_API_KEY``."""
    key = api_key("EIA_API_KEY")
    if key is None:
        raise FetchError(
            f"{name!r} needs the EIA API v2 (no keyless equivalent exists). "
            "Get a free key at https://www.eia.gov/opendata/register.php and "
            "add EIA_API_KEY=... to .env"
        )
    spec = API_SERIES[name]
    import requests

    params = {
        "api_key": key,
        "frequency": frequency,
        "data[0]": "value",
        "sort[0][column]": "period",
        "sort[0][direction]": "asc",
        "length": 5000,
        **spec["params"],
    }
    rows: list[dict] = []
    offset = 0
    while True:
        params["offset"] = offset
        resp = requests.get(
            API_URL.format(route=spec["route"]), params=params, timeout=90
        )
        resp.raise_for_status()
        payload = resp.json()["response"]
        batch = payload.get("data", [])
        rows.extend(batch)
        if len(batch) < params["length"]:
            break
        offset += len(batch)
    if not rows:
        raise FetchError(f"EIA API returned no rows for {name!r}")
    df = pd.DataFrame(rows)
    out = (
        df.assign(period=pd.PeriodIndex(df["period"], freq="M"))
        .set_index("period")["value"]
        .apply(pd.to_numeric, errors="coerce")
        .dropna()
        .sort_index()
    )
    out.name = name
    out.attrs["source"] = f"EIA API v2 /{spec['route']}"
    out.attrs["note"] = spec["note"]
    return out
