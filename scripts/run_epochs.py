"""Replicate Dvir & Rogoff (2009), "Three Epochs of Oil", then extend to today.

Runs every table twice:

  1. on the paper's own window (1861-2008, 2007 dollars), printed beside the
     paper's published numbers, so the replication can be checked directly;
  2. on the full sample through the present.

Tables:

  Table 1  summary statistics by epoch
  Table 2  HLT change-in-persistence tests, with volatility-robust p-values
  Table 3  Bai-Perron multiple breaks in price volatility

Usage::

    python scripts/run_epochs.py            # full run
    python scripts/run_epochs.py --quick    # fewer Monte Carlo reps; do not quote
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run from a clone, no install

from oilstorage.config import DR2009_HLT_SAMPLES, OUTPUTS
from oilstorage.econ import baiperron, hlt
from oilstorage.econ.baiperron import epoch_table
from oilstorage.sources import ei_review

# Published values, for the side-by-side check.
PAPER_T1 = pd.DataFrame(
    {
        "price_mean": [50.9, 17.2, 44.3],
        "price_sd": [25.3, 5.1, 22.3],
        "abs_growth_mean": [0.390, 0.142, 0.215],
        "abs_growth_sd": [0.275, 0.137, 0.227],
    },
    index=["1861-1877", "1878-1972", "1973-2008"],
)
PAPER_T1_EPOCHS = [("1861-1877", 1861, 1877), ("1878-1972", 1878, 1972), ("1973-2008", 1973, 2008)]
PAPER_T2 = {
    "early": {"MSR": 125.52, "MER": 261.75, "MXR": 559.82, "break": 1877},
    "late": {"MS": 35.60, "ME": 146.36, "MX": 320.61, "break": 1972},
}
PAPER_T3 = {
    "breaks": [1878, 1934, 1972],
    "means": [0.381, 0.195, 0.061, 0.221],
    "t": [9.4, 9.1, 2.3, 8.2],
    "supF": [22.70, 14.61, 15.97],
    "seq": [6.39, 32.07, 3.30],
}


def persistence_block(price: pd.Series, *, reps: int, wild_reps: int, end: int) -> dict:
    """Table 2 on both sub-samples, with robust p-values."""
    out: dict[str, object] = {}
    for label, (start, stop, expected) in DR2009_HLT_SAMPLES.items():
        stop = stop if stop is not None else end
        sub = price.loc[start:stop]
        res = hlt.run(sub, reps=reps, wild_reps=wild_reps)
        focus = ("MSR", "MER", "MXR") if expected == "I(1)->I(0)" else ("MS", "ME", "MX")
        brk = res.break_label(expected)
        summary = res.summary()
        print(f"\nsample {start}-{stop}   DR2009: {expected}")
        print(f"  change-point (first year of new regime): {brk}")
        cols = [c for c in summary.columns if c.startswith(("value", "cv_", "rejects", "wild_p"))]
        print(summary.loc[list(focus), cols].round(3).to_string())
        robust = bool(summary.loc[list(focus), "rejects_robust"].any())
        print(
            "  => volatility-robust verdict: "
            + ("a change in persistence is supported" if robust
               else "NOT supported -- the I(1) null survives once the data's "
                    "volatility pattern is preserved")
        )
        out[label] = {
            "sample": [int(start), int(stop)],
            "expected_direction": expected,
            "change_point": int(brk),
            "stats": {k: float(res.stats[k]) for k in focus},
            "rejects_constant_variance": {k: bool(res.rejects(k, 0.05)) for k in focus},
            "wild_p": {
                null: {k: float(res.wild.loc[null, k]) for k in focus}
                for null in res.wild.index
            },
            "rejects_robust": robust,
        }
    return out


def volatility_block(price: pd.Series, *, reps: int, max_breaks: int, trim: float) -> dict:
    """Table 3."""
    vol = baiperron.volatility(price)
    model = baiperron.fit(vol, max_breaks=max_breaks, trim=trim, reps=reps)
    tab = pd.DataFrame(
        {
            "supF(k|0)": model.sup_f,
            "cv5%": model.crit.loc[("supF(k|0)", 0.05)],
            "supF(l+1|l)": model.sequential,
            "cv5% seq": model.crit.loc[("supF(l+1|l)", 0.05)],
            "BIC": model.bic,
            "LWZ": model.lwz,
        }
    ).dropna(how="all")
    print(tab.round(3).to_string())
    rules = {r: model.select(rule=r) for r in ("sequential", "last_significant", "bic", "lwz")}
    print("breaks selected by each rule:", rules)
    m = rules["last_significant"] or rules["bic"]
    seg = model.segment_means(m) if m else pd.DataFrame()
    labels = model.break_labels(m) if m else []
    cis = model.ci(m) if m else []
    if m:
        print(f"\nat m = {m} (break date = last year of the old regime):")
        for d, (lo, hi) in zip(labels, cis):
            print(f"  break {d}   95% CI ({lo}, {hi})")
        print(seg.round(4).to_string(index=False))
    return {
        "model": model,
        "table": tab,
        "segments": seg,
        "rules": rules,
        "m": int(m),
        "breaks": [int(d) for d in labels],
        "ci": [[int(a), int(b)] for a, b in cis],
        "volatility": vol,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quick", action="store_true", help="fewer Monte Carlo reps")
    ap.add_argument("--max-breaks", type=int, default=5)
    ap.add_argument("--trim", type=float, default=baiperron.DEFAULT_TRIM)
    args = ap.parse_args()
    hlt_reps = 300 if args.quick else 2000
    wild_reps = 200 if args.quick else 1000
    bp_reps = 150 if args.quick else 500

    line = "=" * 78
    print(line)
    print("PART A  REPLICATION CHECK on the paper's window, 1861-2008, 2007 dollars")
    print(line)
    p07 = ei_review.real_annual(base_year=2007)["price_real"].loc[1861:2008]

    print("\nTABLE 1  (paper | ours)")
    ours = epoch_table(p07, PAPER_T1_EPOCHS)[PAPER_T1.columns]
    side = pd.concat({"paper": PAPER_T1, "ours": ours.round(3)}, axis=1)
    print(side.to_string())

    print("\nTABLE 2  change in persistence")
    print("paper, early window: MSR 125.52  MER 261.75  MXR 559.82   break 1877")
    print("paper, late  window: MS   35.60  ME  146.36  MX  320.61   break 1972")
    t2_paper_window = persistence_block(p07, reps=hlt_reps, wild_reps=wild_reps, end=2008)

    print("\nTABLE 3  breaks in volatility")
    print(f"paper: breaks {PAPER_T3['breaks']}  means {PAPER_T3['means']}  t {PAPER_T3['t']}")
    print(f"       supF(k|0) {PAPER_T3['supF']}  supF(l+1|l) {PAPER_T3['seq']}  "
          "rules: sequential 1, BIC 3, LWZ 1")
    t3_paper_window = volatility_block(
        p07, reps=bp_reps, max_breaks=args.max_breaks, trim=args.trim
    )

    print("\n" + line)
    print("PART B  UPDATED SAMPLE, through the present")
    print(line)
    full = ei_review.real_annual()
    price = full["price_real"].dropna()
    base_year = full.attrs.get("base_year")
    end = int(price.index.max())
    print(f"sample {price.index.min()}-{end} ({len(price)} years), {base_year} dollars; "
          f"years appended from FRED Brent: {full.attrs.get('extended_years')}")

    print("\nTABLE 1  by DR2009 epoch")
    t1 = epoch_table(price)
    print(t1.round(3).to_string())

    print("\nTABLE 2  change in persistence")
    t2 = persistence_block(price, reps=hlt_reps, wild_reps=wild_reps, end=end)

    print("\nTABLE 3  breaks in volatility")
    t3 = volatility_block(price, reps=bp_reps, max_breaks=args.max_breaks, trim=args.trim)

    print("\nPersistence measured directly (AR(1) on log real price, by volatility regime)")
    logp = np.log(price)
    edges = [int(price.index.min()), *[b + 1 for b in t3["breaks"]], end + 1]
    rows = []
    for a, b in zip(edges[:-1], edges[1:]):
        y = logp.loc[a : b - 1].to_numpy()
        X = np.column_stack([np.ones(y.size - 1), y[:-1]])
        rho = float(np.linalg.lstsq(X, y[1:], rcond=None)[0][1])
        rows.append({"start": a, "end": b - 1, "n": y.size, "ar1": rho})
    direct = pd.DataFrame(rows)
    print(direct.round(3).to_string(index=False))

    # ------------------------------------------------------------------ save
    t1.to_csv(OUTPUTS / "table1_epochs.csv")
    side.to_csv(OUTPUTS / "table1_paper_window_check.csv")
    t3["table"].to_csv(OUTPUTS / "table3_baiperron.csv")
    t3["segments"].to_csv(OUTPUTS / "table3_segments.csv", index=False)
    t3_paper_window["table"].to_csv(OUTPUTS / "table3_baiperron_paper_window.csv")
    t3_paper_window["segments"].to_csv(OUTPUTS / "table3_segments_paper_window.csv", index=False)
    direct.to_csv(OUTPUTS / "persistence_by_regime.csv", index=False)
    full.to_csv(OUTPUTS / "annual_real_price.csv")
    t3["volatility"].to_csv(OUTPUTS / "annual_volatility.csv")

    def _t3(d: dict) -> dict:
        return {k: d[k] for k in ("rules", "m", "breaks", "ci")} | {
            "segment_means": [float(v) for v in d["segments"]["mean"]] if d["m"] else []
        }

    (OUTPUTS / "epochs_results.json").write_text(
        json.dumps(
            {
                "quick_run": bool(args.quick),
                "trim": args.trim,
                "paper_window": {
                    "sample": [1861, 2008],
                    "persistence": t2_paper_window,
                    "volatility": _t3(t3_paper_window),
                    "paper_values": {"table2": PAPER_T2, "table3": PAPER_T3},
                },
                "updated": {
                    "sample": [int(price.index.min()), end],
                    "base_year": base_year,
                    "persistence": t2,
                    "volatility": _t3(t3),
                    "ar1_by_regime": direct.to_dict(orient="records"),
                },
            },
            indent=2,
            default=str,
        )
    )
    print(f"\nwrote tables and series to {OUTPUTS}")


if __name__ == "__main__":
    main()
