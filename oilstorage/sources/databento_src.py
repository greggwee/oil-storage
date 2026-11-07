"""NYMEX WTI futures from Databento, for the model's no-arbitrage condition.

Why futures at all
------------------
The storage model's interior equilibrium is the no-arbitrage condition

    P_t = beta * E_t[P_{t+1}] - C                        (DR2014 eq. 13)

which is exactly a statement about the futures curve: with ``beta = 1/(1+r)``,

    F_{t,t+1} - P_t  ~  r * P_t + C  -  (convenience yield)

So the calendar spread is a direct, market-priced read on the same object the
model's response equation pins down, and a stockout -- the binding
non-negativity constraint, ``P_t > beta E_t[P_{t+1}] - C`` -- is observable as
steep backwardation.  DR2014 could only test the model's long-run sign
predictions on monthly inventory data; the futures curve lets us check the
period-by-period arbitrage condition itself.  Notebook 05 uses this.

Implementation note
-------------------
This talks to Databento's historical REST endpoint with ``requests`` rather
than the ``databento`` SDK.  The SDK pulls in ``pyarrow``, which currently
requires NumPy >= 2 and would force an upgrade under ``statsmodels``/``arch``
in this environment; the REST API returns CSV directly and needs nothing extra.

Cost
----
Databento is metered.  ``ohlcv-1d`` for a handful of continuous contracts is a
few thousand records -- small -- but :func:`cost` will quote a pull before you
run it, and every result is cached under ``data/raw`` so a notebook re-run does
not re-bill.  Nothing in this module is called by the main pipeline; it is
opt-in.
"""

from __future__ import annotations

import io

import pandas as pd
import requests

from ..config import RAW, api_key

BASE = "https://hist.databento.com/v0"

#: CME Globex MDP 3.0 -- the venue feed carrying NYMEX energy futures.
DATASET = "GLBX.MDP3"

#: Databento continuous-contract symbology: ``CL.c.0`` is the front month by
#: calendar, ``CL.c.1`` the second, and so on.  ``.n.`` ranks by open interest
#: and ``.v.`` by volume instead.
#:
#: Use ``.c.`` for anything about the *shape* of the curve.  Open-interest
#: ranking does not walk the curve in expiry order -- a distant December
#: contract routinely carries more open interest than the second month -- so
#: ``CL.n.1`` is not the second month and differencing it against ``CL.n.0``
#: does not give a calendar spread.
def continuous_symbol(root: str = "CL", rank: int = 0, method: str = "c") -> str:
    return f"{root}.{method}.{rank}"


class DatabentoError(RuntimeError):
    pass


def _key() -> str:
    key = api_key("DATABENTO_API_KEY")
    if not key:
        raise DatabentoError(
            "DATABENTO_API_KEY is not set. Put it in .env at the repo root."
        )
    return key


def _get(path: str, params: dict, *, cache_name: str | None = None) -> str:
    """GET a Databento endpoint, returning the body, with on-disk caching."""
    cache = RAW / f"databento_{cache_name}.csv" if cache_name else None
    if cache is not None and cache.exists() and cache.stat().st_size > 0:
        return cache.read_text()
    resp = requests.get(
        f"{BASE}/{path}", params=params, auth=(_key(), ""), timeout=180
    )
    if resp.status_code == 401:
        raise DatabentoError("Databento rejected the API key (HTTP 401).")
    if resp.status_code != 200:
        raise DatabentoError(
            f"Databento {path} returned HTTP {resp.status_code}: {resp.text[:300]}"
        )
    if cache is not None:
        cache.write_text(resp.text)
    return resp.text


def cost(
    symbols: list[str] | str,
    start: str,
    end: str,
    *,
    schema: str = "ohlcv-1d",
    stype_in: str = "continuous",
) -> dict:
    """Quote the size and cost of a pull before running it."""
    syms = ",".join(symbols) if isinstance(symbols, list) else symbols
    params = dict(
        dataset=DATASET, symbols=syms, schema=schema, start=start, end=end,
        stype_in=stype_in,
    )
    size = _get("metadata.get_billable_size", params)
    price = _get("metadata.get_cost", params)
    return {"billable_bytes": int(float(size)), "cost_usd": float(price)}


def ohlcv(
    symbols: list[str] | str,
    start: str,
    end: str | None = None,
    *,
    schema: str = "ohlcv-1d",
    stype_in: str = "continuous",
    cache_name: str | None = None,
) -> pd.DataFrame:
    """Daily (or other ``schema``) bars for one or more symbols.

    Returns a tidy frame with columns ``ts``, ``symbol``, ``open``, ``high``,
    ``low``, ``close``, ``volume``.
    """
    syms = ",".join(symbols) if isinstance(symbols, list) else symbols
    if end is None:
        end = pd.Timestamp.today().strftime("%Y-%m-%d")
    if cache_name is None:
        cache_name = f"{syms.replace('.', '_').replace(',', '-')}_{schema}_{start}_{end}"
    body = _get(
        "timeseries.get_range",
        dict(
            dataset=DATASET,
            symbols=syms,
            schema=schema,
            start=start,
            end=end,
            stype_in=stype_in,
            encoding="csv",
            pretty_px="true",
            pretty_ts="true",
            map_symbols="true",
        ),
        cache_name=cache_name,
    )
    df = pd.read_csv(io.StringIO(body))
    if df.empty:
        return df
    ts_col = next(c for c in df.columns if c.startswith("ts_"))
    out = df.rename(columns={ts_col: "ts"})
    out["ts"] = pd.to_datetime(out["ts"], format="mixed", utc=True)
    if "symbol" not in out.columns:
        # Only meaningful when a single symbol was requested.
        out["symbol"] = syms
    keep = ["ts", "symbol", "open", "high", "low", "close", "volume"]
    keep = [c for c in keep if c in out.columns]
    return out[keep].sort_values(["symbol", "ts"]).reset_index(drop=True)


def curve(
    start: str,
    end: str | None = None,
    *,
    root: str = "CL",
    ranks: int = 3,
    method: str = "c",
) -> pd.DataFrame:
    """Daily settlement curve: one column per contract rank.

    ``ranks=3`` gives M1, M2, M3 -- enough for the spread and a curvature
    check.  Index is the bar date, columns are ``M1``..``Mn``.

    Each rank is requested in its own call.  A combined request returns bars
    keyed by ``instrument_id``, and the id behind a given rank changes at every
    roll, so one call per rank is what makes the mapping unambiguous.
    """
    frames = {}
    for rank in range(ranks):
        sym = continuous_symbol(root, rank, method)
        raw = ohlcv(sym, start, end, cache_name=f"{sym.replace('.', '_')}_{start}_{end}")
        if raw.empty:
            continue
        s = raw.set_index("ts")["close"]
        s = s.groupby(level=0).last()
        frames[f"M{rank + 1}"] = s
    if not frames:
        return pd.DataFrame()
    wide = pd.DataFrame(frames).sort_index()
    wide.index = wide.index.tz_convert(None).normalize()
    wide.index.name = "date"
    return wide


def carry(wide: pd.DataFrame, *, r_annual: float = 0.04) -> pd.DataFrame:
    """Spread, implied carry and a stockout flag from a futures curve.

    ``spread`` is M2 - M1 in dollars.  ``implied_carry`` is the monthly cost of
    carry the curve is paying, ``r_annual/12 * M1``; when ``spread`` falls below
    it the market is paying nothing to store -- the model's binding
    non-negativity constraint, i.e. a stockout -- and ``stockout`` is True.
    """
    out = pd.DataFrame(index=wide.index)
    out["M1"] = wide["M1"]
    if "M2" in wide:
        out["spread"] = wide["M2"] - wide["M1"]
        out["spread_pct"] = out["spread"] / wide["M1"]
        out["implied_carry"] = (r_annual / 12.0) * wide["M1"]
        out["stockout"] = out["spread"] < out["implied_carry"]
    if "M3" in wide:
        out["curvature"] = (wide["M3"] - wide["M2"]) - (wide["M2"] - wide["M1"])
    return out


def monthly(wide: pd.DataFrame) -> pd.DataFrame:
    """Month-average curve, to line up with the monthly cointegration panel."""
    m = wide.copy()
    m.index = m.index.to_period("M")
    return m.groupby(level=0).mean()
