"""FRED (St. Louis Fed) series.

FRED serves ``fredgraph.csv`` without an API key, which is what we use by
default.  If ``FRED_API_KEY`` is set we still use the CSV endpoint -- it is the
same data and avoids rate limits -- but the key is accepted for parity with
other sources and for users who prefer the JSON API.

Series used in the replication
------------------------------
INDPRO          Industrial Production: Total Index, monthly, 1919-01 onwards.
                DR2014's income variable for Period I.
CPIAUCNS        CPI-U, all items, NSA, monthly, 1913-01 onwards.  Deflator.
CPIAUCSL        CPI-U, SA, monthly, 1947-01 onwards.
WTISPLC         Spot Crude Oil Price: WTI, monthly, 1946-01 onwards.
MCOILWTICO      WTI, monthly, 1986-01 onwards.
MCOILBRENTEU    Brent, monthly, 1987-05 onwards.
IGREA           Kilian's Index of Global Real Economic Activity, 1968-01
                onwards.  Our open-data stand-in for the (discontinued)
                OECD+6 monthly GDP series in DR2014 Period II.
"""

from __future__ import annotations

import pandas as pd

from .http import fetch

CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"

SERIES = {
    "INDPRO": "Industrial Production: Total Index (2017=100), monthly",
    "CPIAUCNS": "CPI-U All Items, NSA, monthly (1982-84=100)",
    "CPIAUCSL": "CPI-U All Items, SA, monthly (1982-84=100)",
    "WTISPLC": "Spot Crude Oil Price: WTI, $/bbl, monthly",
    "MCOILWTICO": "WTI, $/bbl, monthly",
    "MCOILBRENTEU": "Brent - Europe, $/bbl, monthly",
    "IGREA": "Index of Global Real Economic Activity (Kilian), monthly",
}


def series(series_id: str, *, max_age: float | None = None) -> pd.Series:
    """Return one FRED series as a date-indexed float Series."""
    path = fetch(
        CSV_URL.format(series_id=series_id), suffix=f"_{series_id}.csv", max_age=max_age
    )
    df = pd.read_csv(path)
    date_col, value_col = df.columns[0], df.columns[1]
    out = (
        df.assign(**{date_col: pd.to_datetime(df[date_col])})
        .set_index(date_col)[value_col]
        .apply(pd.to_numeric, errors="coerce")
        .dropna()
    )
    out.index = out.index.to_period("M") if _is_monthly(out.index) else out.index
    out.name = series_id
    return out


def _is_monthly(idx: pd.DatetimeIndex) -> bool:
    if len(idx) < 3:
        return False
    deltas = idx.to_series().diff().dt.days.dropna()
    return bool(((deltas >= 27) & (deltas <= 32)).mean() > 0.9)


def frame(series_ids: list[str], *, max_age: float | None = None) -> pd.DataFrame:
    """Fetch several series and align them on a common index."""
    return pd.concat([series(s, max_age=max_age) for s in series_ids], axis=1)
