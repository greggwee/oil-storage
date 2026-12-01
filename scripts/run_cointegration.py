"""Replicate Dvir & Rogoff (2014) on data through today, and stress it.

Three parts:

  A  the paper's specification on each regime (Johansen trace, then the VECM),
     printed beside the published Table 1 and Table 2;
  B  a specification grid -- logs or levels, restricted or unrestricted
     constant, HQ or the paper's lag length -- because the paper is ambiguous
     on the first and the price sign is sensitive to the second;
  C  the accounting-identity check: how much of the four-variable vector is
     just ``storage = availability - use``.

Usage::

    python scripts/run_cointegration.py
    python scripts/run_cointegration.py --income igrea
"""

from __future__ import annotations

import argparse
import json
import warnings

import numpy as np
import pandas as pd

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run from a clone, no install

from oilstorage import build
from oilstorage.config import COINT_VARS, OUTPUTS, PERIOD_I, PERIOD_II
from oilstorage.econ import cointegration as ci

warnings.filterwarnings("ignore")

#: DR2014 Table 1 and Table 2.
PAPER = {
    "I": {"sample": "1931/3-1972/12", "n": 502, "lags": 1, "trace": (64.16, 24.97),
          "g": (-0.97, 5.22, 9.07)},
    "II": {"sample": "1975/1-2011/12", "n": 444, "lags": 4, "trace": (64.70, 34.00),
           "g": (-2.60, 37.75, -22.57)},
}

#: (label, regime, end of window or None for "through the present")
WINDOWS = [
    ("I", PERIOD_I, None),
    ("II (paper window)", PERIOD_II, "2011-12"),
    ("II (through today)", PERIOD_II, None),
]


def spec_grid(data: pd.DataFrame, regime, paper_lag: int) -> pd.DataFrame:
    """Every combination of form, deterministic term and lag choice."""
    rows = []
    for form, x in (("levels", data), ("logs", np.log(data))):
        for det in ("co", "ci"):
            hq = ci.select_lag(x, maxlags=12, deterministic=det)
            for lag in sorted({hq, paper_lag}):
                joh = ci.johansen(x, k_ar_diff=lag)
                est = ci.vecm(x, k_ar_diff=lag, deterministic=det,
                              expected_signs=regime.expected_signs)
                rows.append(
                    {
                        "form": form,
                        "constant": "unrestricted" if det == "co" else "restricted",
                        "lags": lag,
                        "lag_rule": "HQ" if lag == hq else "paper",
                        "g_avail": est.beta["availability"],
                        "g_income": est.beta["income"],
                        "g_price": est.beta["price"],
                        "t_price": est.tvalues["price"],
                        "trace_r0": joh.table["trace"].iloc[0],
                        "cointegrated_5%": bool(joh.table["rejects_5%"].iloc[0]),
                        "inventory_price": "positive" if est.beta["price"] < 0 else "negative",
                    }
                )
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--income", default=None, choices=["us_ip", "igrea", "oecd6_gdp"])
    args = ap.parse_args()
    line = "=" * 78
    results: dict[str, object] = {}
    grids = []

    for label, regime, end in WINDOWS:
        panel = build.monthly_panel(regime, income_source=args.income)
        data = panel.data[list(COINT_VARS)].dropna()
        if end:
            data = data.loc[:end]
        ref = PAPER[regime.name]
        print("\n" + line)
        print(f"PERIOD {label}: {regime.label}")
        print(line)
        print(panel.provenance())
        if len(data) < 60:
            print(f"  SKIPPED: only {len(data)} usable months")
            results[label] = {"skipped": True}
            continue
        print(f"\nours:  {data.index[0]} - {data.index[-1]}  ({len(data)} months)")
        print(f"paper: {ref['sample']} ({ref['n']} months), lags {ref['lags']}, "
              f"trace r=0 {ref['trace'][0]}, r<=1 {ref['trace'][1]}, "
              f"g = (1, {ref['g'][0]}, {ref['g'][1]}, {ref['g'][2]})")

        # ---- A: the paper's specification, both functional forms
        print("\nA. Paper's specification (unrestricted constant, seasonals, paper's lag)")
        spec = {}
        for form, log in (("levels", False), ("logs", True)):
            out = ci.run_regime(
                data, dataclass_slice(regime, data), k_ar_diff=ref["lags"], log=log
            )
            est, joh = out["vecm"], out["johansen"]
            b, t = est.beta, est.tvalues
            print(f"  {form:6s} trace r=0 {joh.table['trace'].iloc[0]:6.1f} "
                  f"(5% cv {joh.table['cv_5%'].iloc[0]:.1f}), r<=1 "
                  f"{joh.table['trace'].iloc[1]:5.1f}; rank {out['rank_5%']};  "
                  f"g = (1, {b['availability']:.3f}, {b['income']:.3f}, {b['price']:.3f})  "
                  f"t = ({t['availability']:.1f}, {t['income']:.1f}, {t['price']:.1f})")
            spec[form] = {
                "trace_r0": float(joh.table["trace"].iloc[0]),
                "trace_r1": float(joh.table["trace"].iloc[1]),
                "rank_5pct": int(out["rank_5%"]),
                "beta": {k: float(v) for k, v in b.items()},
                "t": {k: (None if pd.isna(v) else float(v)) for k, v in t.items()},
            }
            identity = out["identity"]

        # ---- B: the grid
        print("\nB. Specification grid")
        grid = spec_grid(data, regime, ref["lags"])
        print(grid.round(3).to_string(index=False))
        tally = grid["inventory_price"].value_counts().to_dict()
        n_coint = int(grid["cointegrated_5%"].sum())
        print(f"  inventory-price sign across {len(grid)} specifications: {tally}; "
              f"cointegrated at 5% in {n_coint}")
        grid.insert(0, "period", label)
        grids.append(grid)

        # ---- C: the identity
        print("\nC. Accounting identity: availability - storage = apparent use")
        print(f"  use, income and price cointegrated on their own: "
              f"{identity['use_cointegrated_5%']} (trace {identity['trace_r0']:.1f} "
              f"vs 5% cv {identity['cv_5%']:.1f})")
        iv = identity["implied_vector"]
        print(f"  vector implied by the identity plus that use relation: "
              f"(1, {iv[1]:.0f}, {iv[2]:+.2f}, {iv[3]:+.2f})")
        lv = spec["levels"]["beta"]
        print(f"  four-variable vector estimated in levels:              "
              f"(1, {lv['availability']:.2f}, {lv['income']:+.2f}, {lv['price']:+.2f})")
        if regime.name == "I":
            print(f"  DR2014 Table 2 (1931-72, their data and units):        "
                  f"(1, {ref['g'][0]}, +{ref['g'][1]}, +{ref['g'][2]})")
        print("  LR test that the four-variable vector IS (1, -1, *, *), levels, chi2(1):")
        identity_lr_by_lag = {}
        for lag in (1, 4):
            r = ci.identity_restriction_test(data, k_ar_diff=lag)
            identity_lr_by_lag[lag] = r
            br = r["beta_restricted"]
            print(f"    lags {lag}: LR {r['lr']:6.2f}, p {r['p']:.4f} "
                  f"({'rejected' if r['rejects_5%'] else 'not rejected'} at 5%); "
                  f"restricted vector (1, -1, {br['income']:+.2f}, {br['price']:+.2f})")

        results[label] = {
            "skipped": False,
            "sample": [str(data.index[0]), str(data.index[-1])],
            "n": int(len(data)),
            "paper": ref,
            "paper_spec": spec,
            "grid_price_sign_tally": tally,
            "grid_cointegrated_count": n_coint,
            "grid_size": int(len(grid)),
            "identity": {k: (list(v) if isinstance(v, tuple) else v)
                         for k, v in identity.items()},
            "identity_lr": {f"lags_{k}": v for k, v in identity_lr_by_lag.items()},
            "sources": [vars(s) for s in panel.sources],
        }
        data.to_csv(OUTPUTS / f"panel_period{regime.name}.csv")

    print("\n" + line)
    print("SUMMARY: the inventory-price sign, by window")
    print(line)
    rows = []
    for label, r in results.items():
        if r.get("skipped"):
            continue
        rows.append(
            {
                "window": label,
                "sample": f"{r['sample'][0]}..{r['sample'][1]}",
                "positive": r["grid_price_sign_tally"].get("positive", 0),
                "negative": r["grid_price_sign_tally"].get("negative", 0),
                "cointegrated_5%": f"{r['grid_cointegrated_count']}/{r['grid_size']}",
                "model_predicts": "negative" if label.startswith("I ") or label == "I" else "positive",
            }
        )
    print(pd.DataFrame(rows).to_string(index=False))
    print(
        "\nRead with the identity in mind (part C): the four-variable vector is "
        "largely\n`storage = availability - use`, so these signs describe a "
        "long-run use relation,\nnot storage behaviour. See docs/replication-audit.md."
    )

    if grids:
        pd.concat(grids).to_csv(OUTPUTS / "vecm_spec_grid.csv", index=False)
    (OUTPUTS / "cointegration_results.json").write_text(
        json.dumps(results, indent=2, default=str)
    )
    print(f"\nwrote tables to {OUTPUTS}")


def dataclass_slice(regime, data: pd.DataFrame):
    """A copy of ``regime`` whose window is exactly the data in hand."""
    import dataclasses

    return dataclasses.replace(
        regime, start=str(data.index[0]), end=str(data.index[-1])
    )


if __name__ == "__main__":
    main()
