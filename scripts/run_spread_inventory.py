"""Bouchouev's spread-inventory claims, tested on our own data.

*Virtual Barrels* makes three empirical claims about the WTI time spread and
Cushing inventories (sec. 3.4 and 6.2):

  1. they are inversely related, with a correlation of about -60%;
  2. the relationship is strongly nonlinear near the storage boundaries;
  3. inventories do not predict the spread -- the spread predicts inventories.

This matters for the Dvir-Rogoff replication because the spread is the one
object in which the accounting identity inside DR2014's regression cannot
operate: both legs are prices, and neither is built from the other variable.

Needs the cached Databento curve (``outputs/cl_curve_daily.csv``, written by
notebook 05) and EIA's keyless weekly Cushing stocks.

Caveat: Bouchouev scales inventories by Cushing's *working storage capacity*,
which makes them stationary.  That series is not wired in here, so two stand-ins
are used and both are reported:

``util``
    stocks over their **expanding** maximum -- the most Cushing has ever held
    to date.  Capacity cannot be less than that and rarely shrinks, so this is
    a lower bound on capacity and the preferred proxy.
``util_trailing``
    stocks over their trailing five-year maximum.  It tracks the build-out of
    capacity in the early 2010s more closely, but it *shrinks* when stocks stay
    low for years, which then makes low inventories look mid-range.  That
    matters after 2022 and is why the two proxies disagree there.

Usage::

    python scripts/run_spread_inventory.py
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run from a clone, no install

from oilstorage.build import spread_panel
from oilstorage.config import OUTPUTS


def build_weekly() -> pd.DataFrame:
    """The shared weekly spread/inventory panel; see ``build.spread_panel``."""
    return spread_panel()


def lead_lag(wk: pd.DataFrame, horizons=(1, 4, 8, 13, 26)) -> pd.DataFrame:
    """Which leads: does the spread predict inventory changes, or the reverse?"""
    rows = []
    for h in horizons:
        d_stocks = wk["stocks"].shift(-h) - wk["stocks"]
        d_spread = wk["spread"].shift(-h) - wk["spread"]
        rows.append(
            {
                "weeks_ahead": h,
                "spread -> future stock change": wk["spread"].corr(d_stocks),
                "stocks -> future spread change": wk["util"].corr(d_spread),
            }
        )
    return pd.DataFrame(rows).set_index("weeks_ahead")


def block_bootstrap_ci(x: pd.Series, y: pd.Series, *, block=26, reps=2000, seed=1):
    """CI for a correlation between two persistent weekly series."""
    rng = np.random.default_rng(seed)
    a, b = x.to_numpy(), y.to_numpy()
    n = a.size
    starts = np.arange(0, n - block + 1)
    out = np.empty(reps)
    for r in range(reps):
        idx = np.concatenate(
            [np.arange(s, s + block) for s in rng.choice(starts, n // block + 1)]
        )[:n]
        out[r] = np.corrcoef(a[idx], b[idx])[0, 1]
    return float(np.quantile(out, 0.025)), float(np.quantile(out, 0.975))


def main() -> None:
    wk = build_weekly()
    line = "=" * 78
    print(line)
    print("BOUCHOUEV'S SPREAD-INVENTORY CLAIMS on our data")
    print(line)
    print(f"weekly, {wk.index[0].date()} - {wk.index[-1].date()}, n = {len(wk)}")
    print("spread = M1 - M2 (positive = backwardation); stocks = Cushing crude, mb")

    # ---- claim 1: inverse relation, about -60%
    print("\n1. Inverse relationship (Bouchouev: about -60%, 2011-2022, capacity-scaled)")
    rows = []
    for label, sub in (
        ("2011-2022 (his window)", wk.loc["2011":"2022"]),
        ("full sample", wk),
        ("2011-2014", wk.loc["2011":"2014"]),
        ("2015-2019", wk.loc["2015":"2019"]),
        ("2020-2022", wk.loc["2020":"2022"]),
        ("2023-", wk.loc["2023":]),
    ):
        if len(sub) < 60:
            continue
        lo, hi = block_bootstrap_ci(sub["spread"], sub["util"])
        rows.append(
            {
                "window": label,
                "n": len(sub),
                "corr(spread, utilisation)": sub["spread"].corr(sub["util"]),
                "95% CI": f"({lo:+.2f}, {hi:+.2f})",
                "rank corr": sub["spread"].corr(sub["util"], method="spearman"),
                "corr, trailing proxy": sub["spread"].corr(sub["util_trailing"]),
                "corr, raw stocks": sub["spread"].corr(sub["stocks"]),
            }
        )
    c1 = pd.DataFrame(rows).set_index("window")
    print(c1.round(3).to_string())

    # ---- claim 2: nonlinearity near the boundaries
    print("\n2. Nonlinearity (mean spread by utilisation decile; steep at the ends)")
    wk["decile"] = pd.qcut(wk["util"], 10, labels=False) + 1
    c2 = wk.groupby("decile").agg(
        util=("util", "mean"), stocks=("stocks", "mean"),
        spread_mean=("spread", "mean"), spread_median=("spread", "median"),
        spread_sd=("spread", "std"), n=("spread", "size"),
    )
    print(c2.round(3).to_string())
    mid = c2.loc[4:7, "spread_median"]
    slope_mid = np.polyfit(c2.loc[4:7, "util"], mid, 1)[0]
    slope_lo = np.polyfit(c2.loc[1:3, "util"], c2.loc[1:3, "spread_median"], 1)[0]
    slope_hi = np.polyfit(c2.loc[8:10, "util"], c2.loc[8:10, "spread_median"], 1)[0]
    print(f"  slope of median spread on utilisation: low deciles {slope_lo:+.1f}, "
          f"middle {slope_mid:+.1f}, high {slope_hi:+.1f}  ($/bbl per unit utilisation)")
    tails = wk.loc[wk["spread"].abs().nlargest(60).index]
    print("  the 60 most extreme weekly spreads sit at utilisation: "
          f"backwardation (n={int((tails['spread'] > 0).sum())}) median "
          f"{tails.loc[tails['spread'] > 0, 'util'].median():.2f}; "
          f"contango (n={int((tails['spread'] < 0).sum())}) median "
          f"{tails.loc[tails['spread'] < 0, 'util'].median():.2f}; "
          f"sample median {wk['util'].median():.2f}")

    # ---- claim 3: which leads
    print("\n3. Lead-lag (Bouchouev: stocks do not predict the spread; the spread "
          "predicts stocks)")
    c3 = lead_lag(wk)
    print(c3.round(3).to_string())

    # ---- and DR's question, asked where the identity cannot answer it
    print("\n4. Dvir-Rogoff's regime question in spread space")
    print("   DR predict inventories and price co-move under restricted supply. In "
          "spread space\n   the storage theory predicts a NEGATIVE relation in every "
          "regime; the sub-period\n   rows in table 1 show whether that sign is stable.")
    stable = bool((c1["corr(spread, utilisation)"] < 0).all())
    print(f"   sign negative in every window: {stable}")

    wk.to_csv(OUTPUTS / "spread_inventory_weekly.csv")
    c1.to_csv(OUTPUTS / "spread_inventory_correlations.csv")
    c2.to_csv(OUTPUTS / "spread_inventory_deciles.csv")
    c3.to_csv(OUTPUTS / "spread_inventory_leadlag.csv")
    (OUTPUTS / "spread_inventory_results.json").write_text(
        json.dumps(
            {
                "sample": [str(wk.index[0].date()), str(wk.index[-1].date())],
                "n": int(len(wk)),
                "correlations": c1.reset_index().to_dict(orient="records"),
                "decile_slopes": {"low": slope_lo, "middle": slope_mid, "high": slope_hi},
                "lead_lag": c3.reset_index().to_dict(orient="records"),
                "sign_stable_across_windows": stable,
            },
            indent=2, default=str,
        )
    )
    print(f"\nwrote tables to {OUTPUTS}")


if __name__ == "__main__":
    main()
