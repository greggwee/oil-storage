"""Bloomberg-sourced series: ticker map plus a CSV drop-in loader.

Nothing here talks to Bloomberg directly -- ``blpapi`` needs a Terminal session
on the same machine.  Instead this module does two things:

1. :data:`TICKERS` records exactly which series we could not obtain from a free
   API, why, and the Bloomberg ticker / field to pull for each.  Run
   :func:`requests_table` to print the pull list.
2. :func:`load` reads whatever you exported, from ``data/external/bloomberg/``,
   in the simple ``date,value`` CSV shape that ``=BDH()`` produces.  Any series
   that shows up there is picked up automatically by
   :mod:`oilstorage.build` in preference to the free substitute.

If ``blpapi`` and a Terminal session *are* available, :func:`pull` will use
them; otherwise it raises with the manual instructions.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from ..config import EXTERNAL

BLOOMBERG_DIR = EXTERNAL / "bloomberg"


@dataclass(frozen=True)
class Request:
    """One series we would like from Bloomberg."""

    name: str
    ticker: str
    field: str
    frequency: str
    why: str
    substitute: str


TICKERS: dict[str, Request] = {
    "oecd6_gdp": Request(
        name="oecd6_gdp",
        ticker="OEG6GDP Index",  # verify in FLDS/SECF; OECD+6 monthly GDP volume index
        field="PX_LAST",
        frequency="monthly",
        why=(
            "DR2014's income variable for Period II is the OECD's monthly GDP "
            "index for OECD + 6 major non-member economies (Brazil, China, "
            "India, Indonesia, Russia, South Africa), constant 2005 PPP. The "
            "OECD discontinued the monthly indicator, so there is no live free "
            "feed; Bloomberg carries the history."
        ),
        substitute="FRED IGREA (Kilian global real activity) or an aggregated world IP index",
    ),
    "oecd_total_stocks": Request(
        name="oecd_total_stocks",
        ticker="OECDTOTL Index",  # IEA OMR OECD total oil stocks, million bbl
        field="PX_LAST",
        frequency="monthly",
        why=(
            "DR2014's Period II storage variable is OECD petroleum stocks, "
            "monthly from 1988/1 (quarterly before). The IEA Oil Market Report "
            "series is on Bloomberg; EIA's free API only carries OECD "
            "commercial stocks from 1997."
        ),
        substitute="EIA API v2 steo/PASC_OECD_T3 (1997+), else US total petroleum stocks",
    ),
    "world_crude_production": Request(
        name="world_crude_production",
        ticker="WOILWRLD Index",  # world crude oil production, kb/d
        field="PX_LAST",
        frequency="monthly",
        why=(
            "DR2014's Period II production variable. Available free from the "
            "EIA API v2 international route, but that needs a (free) key; "
            "Bloomberg is the alternative."
        ),
        substitute="EIA API v2 international route (free key)",
    ),
    "us_crude_stocks_historical": Request(
        name="us_crude_stocks_historical",
        ticker="DOESCRUD Index",  # US crude oil stocks; history is the issue
        field="PX_LAST",
        frequency="monthly",
        why=(
            "DR2014 Period I needs US monthly crude stocks from 1931. EIA's "
            "keyless spreadsheet download now starts in 2005; the long history "
            "lives behind the EIA API and in the Petroleum Supply Annual "
            "archives."
        ),
        substitute="EIA API v2 (free key); else US total petroleum stocks from 1956",
    ),
    "oklahoma_crude_price": Request(
        name="oklahoma_crude_price",
        ticker="",  # no standard ticker; see Commodity Research Bureau yearbooks
        field="PX_LAST",
        frequency="monthly",
        why=(
            "DR2014's Period I price is a composite of monthly crude quotes in "
            "Texas and Oklahoma, from the Commodity Research Bureau yearbooks "
            "for 1931/1-1958/12 and IMF IFS thereafter. The CRB part is not "
            "online; IFS line 76aaz covers 1959 onward."
        ),
        substitute="FRED WTISPLC (1946+), PPI crude petroleum WPU0561 (1947+)",
    ),
}


def requests_table() -> pd.DataFrame:
    """The pull list, as a frame."""
    return pd.DataFrame([vars(r) for r in TICKERS.values()]).set_index("name")


def available() -> list[str]:
    """Series already exported to ``data/external/bloomberg/``."""
    if not BLOOMBERG_DIR.exists():
        return []
    return sorted(p.stem for p in BLOOMBERG_DIR.glob("*.csv"))


def load(name: str, *, freq: str = "M") -> pd.Series:
    """Read an exported CSV as a period-indexed Series.

    Expects two columns, date then value, with or without a header -- the shape
    ``=BDH("OEG6GDP Index","PX_LAST",...)`` writes out.
    """
    path = BLOOMBERG_DIR / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Export it from Bloomberg first; "
            f"see oilstorage.sources.bloomberg.TICKERS[{name!r}]"
        )
    df = pd.read_csv(path)
    if not pd.api.types.is_string_dtype(df.columns):  # unheadered
        df = pd.read_csv(path, header=None)
    date_col, value_col = df.columns[0], df.columns[1]
    out = (
        df.assign(**{date_col: pd.to_datetime(df[date_col], errors="coerce")})
        .dropna(subset=[date_col])
        .set_index(date_col)[value_col]
        .apply(pd.to_numeric, errors="coerce")
        .dropna()
        .sort_index()
    )
    out.index = out.index.to_period(freq)
    out = out.groupby(level=0).last()
    out.name = name
    out.attrs["source"] = f"Bloomberg export ({path.name})"
    return out


def pull(name: str, start: str = "1900-01-01") -> pd.Series:  # pragma: no cover
    """Pull via ``blpapi`` if a Terminal session is reachable."""
    req = TICKERS[name]
    if not req.ticker:
        raise RuntimeError(f"{name} has no Bloomberg ticker; see .why: {req.why}")
    try:
        import blpapi  # noqa: F401
        from xbbg import blp
    except ImportError as exc:
        raise RuntimeError(
            "blpapi/xbbg not importable. Either run this on the Terminal "
            f"machine, or export with =BDH(\"{req.ticker}\",\"{req.field}\",...) "
            f"and save as data/external/bloomberg/{name}.csv"
        ) from exc
    df = blp.bdh(req.ticker, req.field, start, pd.Timestamp.today().strftime("%Y-%m-%d"))
    s = df.iloc[:, 0]
    s.index = pd.to_datetime(s.index).to_period("M")
    s = s.groupby(level=0).last()
    s.name = name
    BLOOMBERG_DIR.mkdir(parents=True, exist_ok=True)
    s.to_csv(BLOOMBERG_DIR / f"{name}.csv")
    return s
