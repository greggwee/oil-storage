"""Replicate Dvir & Rogoff (2009), "Three Epochs of Oil", on data through today.

Reproduces, with the sample extended from 2008 to the present:

  Table 1  summary statistics by epoch
  Table 2  HLT change-in-persistence tests, run twice to allow two breaks
  Table 3  Bai-Perron multiple breaks in price volatility

Usage::

    python scripts/run_epochs.py                 # full run
    python scripts/run_epochs.py --quick         # fewer Monte Carlo reps
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from oilstorage import build
from oilstorage.config import DR2009_HLT_SAMPLES, OUTPUTS
from oilstorage.econ import baiperron, hlt
from oilstorage.econ.baiperron import epoch_table


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quick", action="store_true", help="fewer Monte Carlo reps")
    ap.add_argument("--hlt-reps", type=int, default=None)
    ap.add_argument("--bp-reps", type=int, default=None)
    ap.add_argument("--max-breaks", type=int, default=5)
    ap.add_argument("--trim", type=float, default=0.15)
    args = ap.parse_args()
    hlt_reps = args.hlt_reps or (300 if args.quick else 2000)
    bp_reps = args.bp_reps or (100 if args.quick else 500)

    panel = build.annual_prices()
    price = panel.data["price_real"].dropna()
    base_year = int(price.index.max())

    print("=" * 78)
    print("DVIR & ROGOFF (2009), THREE EPOCHS OF OIL -- updated replication")
    print("=" * 78)
    print(panel.provenance())
    print(f"\nsample: {price.index.min()} - {price.index.max()}  ({len(price)} years)")
    print(f"real price in {base_year} dollars per barrel\n")

    # ---------------------------------------------------------------- Table 1
    print("-" * 78)
    print("TABLE 1  Indicators of the real oil price series, by epoch")
    print("-" * 78)
    t1 = epoch_table(price)
    print(t1.round(3).to_string())

    # ---------------------------------------------------------------- Table 2
    print("\n" + "-" * 78)
    print("TABLE 2  Testing for a change in persistence (HLT / Kim)")
    print("-" * 78)
    print(
        f"critical values simulated under both the I(0) and the I(1) null, "
        f"{hlt_reps} reps each\n"
    )
    t2: dict[str, object] = {}
    for label, (start, end, expected) in DR2009_HLT_SAMPLES.items():
        end = end if end is not None else int(price.index.max())
        sub = price.loc[start:end]
        res = hlt.run(sub, reps=hlt_reps)
        direction_stats = (
            ("MSR", "MER", "MXR") if expected == "I(1)->I(0)" else ("MS", "ME", "MX")
        )
        brk = res.break_label(expected)
        ci = res.kim_ci(expected)
        print(f"sample {start}-{end}   DR2009 expected {expected}")
        print(f"  estimated change-point: {brk}   Kim 95% CI ({ci[0]}, {ci[1]})")
        print(f"  HLT J statistic (higher-order trends): {res.J:,.1f}")
        summary = res.summary()
        print(summary.loc[list(direction_stats)].round(3).to_string())
        other = ("MS", "ME", "MX") if expected == "I(1)->I(0)" else ("MSR", "MER", "MXR")
        print("  opposite direction (should not reject):")
        print(summary.loc[list(other), ["value", "rejects"]].round(3).to_string())
        print()
        t2[label] = {
            "sample": [int(start), int(end)],
            "expected_direction": expected,
            "change_point": int(brk),
            "kim_ci": [int(ci[0]), int(ci[1])],
            "J": float(res.J),
            "stats": {k: float(v) for k, v in res.stats.items()},
            "rejects_5pct": {
                k: bool(res.rejects(k, 0.05)) for k in hlt.STAT_NAMES
            },
        }
        summary.to_csv(OUTPUTS / f"table2_hlt_{label}.csv")

    # ---------------------------------------------------------------- Table 3
    print("-" * 78)
    print("TABLE 3  Testing for multiple breaks in price volatility (Bai-Perron)")
    print("-" * 78)
    vol = baiperron.volatility(price)
    print(
        "volatility = |residual| from regressing log price growth on one lag; "
        f"{len(vol)} observations, {vol.index.min()}-{vol.index.max()}"
    )
    print(f"critical values simulated under the no-break null, {bp_reps} reps\n")
    model = baiperron.fit(
        vol, max_breaks=args.max_breaks, trim=args.trim, reps=bp_reps
    )

    cmp = pd.DataFrame({"supF(k|0)": model.sup_f, "supF(l+1|l)": model.sequential})
    if model.crit is not None:
        cmp["cv_5%_supF(k|0)"] = model.crit.loc[("supF(k|0)", 0.05)]
        cmp["cv_5%_supF(l+1|l)"] = model.crit.loc[("supF(l+1|l)", 0.05)]
    cmp["BIC"] = model.bic
    cmp["LWZ"] = model.lwz
    print(cmp.round(3).to_string())

    rules = {
        rule: model.select(rule=rule)
        for rule in ("sequential", "last_significant", "bic", "lwz")
    }
    print("\nnumber of breaks selected by each rule:", rules)
    print(
        "DR2009 use the 'last significant' rule, which Bai & Perron recommend "
        "(2003, pp. 15-16)\nwhen early and late regimes resemble each other -- "
        "exactly this series' problem."
    )

    m = rules["last_significant"] or rules["bic"]
    if m:
        print(f"\nbreak dates and segment volatility at m = {m}:")
        labels = model.break_labels(m)
        cis = model.ci(m)
        seg = model.segment_means(m)
        for (lo, hi), date in zip(cis, labels):
            print(f"  break at {date}   95% CI ({lo}, {hi})")
        print(seg.round(4).to_string(index=False))
        seg.to_csv(OUTPUTS / "table3_segments.csv", index=False)
    else:
        labels, cis = [], []

    # ------------------------------------------------------------------ save
    t1.to_csv(OUTPUTS / "table1_epochs.csv")
    cmp.to_csv(OUTPUTS / "table3_baiperron.csv")
    panel.data.to_csv(OUTPUTS / "annual_real_price.csv")
    vol.to_csv(OUTPUTS / "annual_volatility.csv")
    (OUTPUTS / "epochs_results.json").write_text(
        json.dumps(
            {
                "sample": [int(price.index.min()), int(price.index.max())],
                "base_year": base_year,
                "n_years": int(len(price)),
                "persistence": t2,
                "volatility_breaks": {
                    "selected_by_rule": rules,
                    "m_used": int(m),
                    "break_dates": [int(d) for d in labels],
                    "confidence_intervals": [[int(a), int(b)] for a, b in cis],
                },
                "paper_breaks": {
                    "persistence": [1877, 1972],
                    "volatility": [1878, 1934, 1972],
                },
            },
            indent=2,
        )
    )
    print(f"\nwrote tables and series to {OUTPUTS}")


if __name__ == "__main__":
    main()
