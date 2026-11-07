"""Replicate Dvir & Rogoff (2014) on data through today.

Reproduces, with Period II extended from 2011 to the present:

  Table 1  Johansen trace tests for the cointegrating rank, by regime
  Table 2  VECM estimates of the cointegrating vector, and its signs

The headline prediction is the sign on price: negative long-run relationship
between inventories and price when supply is flexible (Period I), positive when
supply is restricted (Period II).

Usage::

    python scripts/run_cointegration.py
    python scripts/run_cointegration.py --income igrea
    python scripts/run_cointegration.py --lags 4
"""

from __future__ import annotations

import argparse
import json

import pandas as pd

from oilstorage import build
from oilstorage.config import COINT_VARS, OUTPUTS, REGIMES
from oilstorage.econ import cointegration as ci


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--income",
        default=None,
        choices=["us_ip", "igrea", "oecd6_gdp"],
        help="income proxy; default is OECD+6 GDP if exported, else US IP",
    )
    ap.add_argument("--lags", type=int, default=None, help="override the lag order")
    ap.add_argument("--criterion", default="hqic", choices=["aic", "bic", "hqic"])
    ap.add_argument("--maxlags", type=int, default=24)
    ap.add_argument("--levels", action="store_true", help="estimate in levels, not logs")
    args = ap.parse_args()

    print("=" * 78)
    print("DVIR & ROGOFF (2014), DEMAND EFFECTS AND SPECULATION -- updated")
    print("=" * 78)

    results: dict[str, object] = {}
    for regime in REGIMES:
        panel = build.monthly_panel(regime, income_source=args.income)
        print(f"\n{'=' * 78}")
        print(f"PERIOD {regime.name}: {regime.label}")
        print("=" * 78)
        print(panel.provenance())

        usable = panel.data[list(COINT_VARS)].dropna()
        if len(usable) < 60:
            print(
                f"\n  SKIPPED: only {len(usable)} usable months. "
                "See the provenance above for the binding series."
            )
            results[regime.name] = {"skipped": True, "n": int(len(usable))}
            continue

        out = ci.run_regime(
            panel.data,
            regime,
            maxlags=args.maxlags,
            criterion=args.criterion,
            k_ar_diff=args.lags,
            log=not args.levels,
        )
        print(
            f"\nsample {out['sample'][0]} - {out['sample'][1]}  "
            f"({out['n']} months, {'logs' if out['log'] else 'levels'}), "
            f"lags = {out['k_ar_diff']} (by {args.criterion.upper()})"
        )

        print("\n  Unit roots (DF-GLS)")
        ur = out["unit_roots"].reset_index()
        print(
            ur[["series", "transform", "stat", "pvalue", "rejects_unit_root_5%"]]
            .round(3)
            .to_string(index=False)
        )
        levels_reject = ur[
            (ur["transform"] == "level") & (ur["rejects_unit_root_5%"] == True)  # noqa: E712
        ]
        print(
            "  -> consistent with I(1)"
            if levels_reject.empty
            else f"  -> note: unit root rejected in levels for "
            f"{levels_reject['series'].tolist()}"
        )

        print("\n  TABLE 1  Johansen trace test")
        joh = out["johansen"]
        print(
            joh.table[["r0", "trace", "cv_5%", "cv_1%", "rejects_5%"]]
            .round(3)
            .to_string(index=False)
        )
        print(f"  selected rank at 5%: {out['rank_5%']}")
        if joh.deseasonalised:
            print("  (monthly means removed before the rank test; see module docs)")

        print("\n  TABLE 2  Cointegrating vector g, storage normalised to 1")
        est = out["vecm"]
        summary = est.summary()
        print(summary.round(4).to_string())
        stat, p = est.chi2_significance()
        print(f"  joint significance of the free coefficients: chi2 = {stat:.2f}, p = {p:.2e}")

        matches = {k: v for k, v in est.matches.items() if k != "storage"}
        print(f"\n  model sign predictions: {dict(zip(COINT_VARS, regime.expected_signs))}")
        print(f"  matched by the data:    {matches}")
        price_sign = "positive" if est.beta["price"] < 0 else "negative"
        print(
            f"  => long-run inventory-price relationship is {price_sign.upper()}, "
            f"model predicts "
            f"{'POSITIVE' if regime.expected_signs[3] < 0 else 'NEGATIVE'}"
        )

        summary.to_csv(OUTPUTS / f"table2_vecm_period{regime.name}.csv")
        joh.table.to_csv(OUTPUTS / f"table1_johansen_period{regime.name}.csv", index=False)
        usable.to_csv(OUTPUTS / f"panel_period{regime.name}.csv")
        results[regime.name] = {
            "skipped": False,
            "sample": out["sample"],
            "n": int(out["n"]),
            "lags": int(out["k_ar_diff"]),
            "rank_5pct": int(out["rank_5%"]),
            "beta": {k: float(v) for k, v in est.beta.items()},
            "tvalues": {k: (None if pd.isna(v) else float(v)) for k, v in est.tvalues.items()},
            "expected_signs": dict(zip(COINT_VARS, regime.expected_signs)),
            "sign_matches": {k: bool(v) for k, v in est.matches.items()},
            "chi2": [float(stat), float(p)],
            "sources": [vars(s) for s in panel.sources],
        }

    print("\n" + "=" * 78)
    print("THE HEADLINE: does the inventory-price sign flip across regimes?")
    print("=" * 78)
    rows = []
    for name, r in results.items():
        if r.get("skipped"):
            rows.append({"period": name, "status": "skipped (data gap)"})
            continue
        b = r["beta"]["price"]
        rows.append(
            {
                "period": name,
                "sample": f"{r['sample'][0]}-{r['sample'][1]}",
                "n": r["n"],
                "g_price": round(b, 3),
                "inventory_price_relation": "positive" if b < 0 else "negative",
                "model_predicts": (
                    "positive" if r["expected_signs"]["price"] < 0 else "negative"
                ),
                "matches": r["sign_matches"].get("price"),
            }
        )
    print(pd.DataFrame(rows).to_string(index=False))

    (OUTPUTS / "cointegration_results.json").write_text(json.dumps(results, indent=2))
    print(f"\nwrote tables to {OUTPUTS}")


if __name__ == "__main__":
    main()
