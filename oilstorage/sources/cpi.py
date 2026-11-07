"""US consumer price deflators, annual back to 1800 and monthly back to 1913.

DR2009 works with an annual real price series starting in 1861, which needs a
deflator that predates the modern CPI.  We use the Minneapolis Fed's published
long CPI (1967 = 100), which splices:

    1800-1851  Index of Prices Paid by Vermont Farmers for Family Living
    1851-1890  Consumer Price Index, Ethel D. Hoover
    1890-1912  Cost of Living Index, Albert Rees
    1913-1977  CPI
    1978-      CPI-U

as initially compiled by the BLS for the Handbook of Labor Statistics.  The
table is committed to ``data/external/us_cpi_annual_1800_2026.csv`` because the
pre-1913 part is a fixed historical estimate, not a series that gets revised.
Values before 1913 should be read as estimates; the final year is the
Minneapolis Fed's own within-year estimate and is flagged ``is_estimate``.

Source: Federal Reserve Bank of Minneapolis, "Consumer Price Index, 1800-",
https://www.minneapolisfed.org/about-us/monetary-policy/inflation-calculator/consumer-price-index-1800-

From 1913 onward we prefer live CPI-U (FRED ``CPIAUCNS``) so that the recent end
of the sample updates itself, rescaled onto the historical index level.

Note on the deflator choice: BP/EI deflate their own real series with the US
GDP deflator (CPI before 1929), so our real levels can differ slightly from the
numbers printed in DR2009.  Persistence and volatility break tests are run on
log changes and are insensitive to the choice; see notebook 02.
"""

from __future__ import annotations

import pandas as pd

from ..config import EXTERNAL
from . import fred

ANNUAL_CSV = EXTERNAL / "us_cpi_annual_1800_2026.csv"

SPLICE_YEAR = 1913  # first year of modern CPI coverage


def historical_annual(*, drop_estimate: bool = False) -> pd.Series:
    """Minneapolis Fed long annual CPI, 1967 = 100, indexed by year."""
    df = pd.read_csv(ANNUAL_CSV)
    if drop_estimate:
        df = df[df["is_estimate"] == 0]
    out = df.set_index("year")["cpi_1967_100"].astype(float)
    out.name = "cpi"
    return out


def monthly(*, max_age: float | None = None) -> pd.Series:
    """Monthly CPI-U (NSA) from FRED, 1913-01 onwards, 1982-84 = 100."""
    return fred.series("CPIAUCNS", max_age=max_age).rename("cpi")


def annual(*, live_from: int = SPLICE_YEAR, max_age: float | None = None) -> pd.Series:
    """Annual CPI on the 1967 = 100 scale, historical before ``live_from``.

    The live CPI-U is averaged to annual frequency and rescaled so that it
    matches the historical index in the overlap, which keeps the level
    consistent while letting the recent end update with each data release.
    """
    hist = historical_annual()
    try:
        m = monthly(max_age=max_age)
    except Exception:  # offline: fall back to the committed table
        return hist

    live = m.groupby(m.index.year).mean()
    live = live[live.index >= live_from]
    overlap = sorted(set(live.index) & set(hist.index))
    if not overlap:  # pragma: no cover
        return hist
    # Rescale on three decades of overlap to damp any single-year discrepancy.
    ref = [y for y in overlap if live_from <= y <= live_from + 29] or overlap[:10]
    scale = float((hist.loc[ref] / live.loc[ref]).mean())
    live = live * scale

    out = hist.copy()
    out.loc[live.index] = live
    out.name = "cpi"
    return out.sort_index()


def annual_coverage(*, max_age: float | None = None) -> dict[int, int]:
    """Months of CPI data behind each annual average (12 = complete year)."""
    m = monthly(max_age=max_age)
    return {int(k): int(v) for k, v in m.groupby(m.index.year).size().items()}
