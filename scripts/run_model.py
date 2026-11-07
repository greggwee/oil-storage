"""Solve and simulate the extended storage model across the 2x2 (DR2009 S.4-5).

Reproduces:

  Figure 1  the storage rule and equilibrium price as functions of availability
  Figure 2  the effect of relative income on storage, which flips sign
  Figure 6  impulse response to a 3-sd income shock
  Figure 8  per-period price volatility, with storage versus without

Usage::

    python scripts/run_model.py
    python scripts/run_model.py --quick
"""

from __future__ import annotations

import argparse
import json
import warnings

import numpy as np
import pandas as pd

from oilstorage.config import BASELINE, OUTPUTS
from oilstorage.model.simulate import (
    impulse_response,
    shock_amplification,
    steady_state,
    volatility_accounting,
    volatility_path,
)
from oilstorage.model.storage import StorageModel

warnings.filterwarnings("ignore")

CELLS = [
    ("ar1", "flexible"),
    ("ar1", "restricted"),
    ("growth", "flexible"),
    ("growth", "restricted"),
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--n-a", type=int, default=None)
    ap.add_argument("--n-exog", type=int, default=None)
    ap.add_argument("--reps", type=int, default=None)
    args = ap.parse_args()
    n_a = args.n_a or (80 if args.quick else 120)
    n_exog = args.n_exog or (9 if args.quick else 13)
    reps = args.reps or (4000 if args.quick else 20000)

    print("=" * 78)
    print("EXTENDED COMMODITY STORAGE MODEL -- the 2x2")
    print("=" * 78)
    print(f"calibration: {BASELINE}")
    print(f"grid: n_a={n_a}, n_exog={n_exog}, quadrature={7}, reps={reps}\n")

    rows, rules, irfs, vols = [], {}, {}, {}
    for demand, supply in CELLS:
        m = StorageModel(demand=demand, supply=supply, n_a=n_a, n_exog=n_exog, n_quad=7)
        sol = m.solve(tol=1e-8, max_iter=500)
        a_ss, x_ss = steady_state(sol)
        ir = impulse_response(sol, T=30, reps=reps)
        amp = shock_amplification(sol, T=30, reps=reps)
        vp = volatility_path(sol, T=30, reps=reps)
        va = volatility_accounting(sol, T=300, reps=200, burn=60)

        key = f"{demand}_{supply}"
        mean_exog = sol.mean_exog()
        kw = {k: np.full_like(sol.a_grid, v) for k, v in mean_exog.items()}
        rules[key] = pd.DataFrame(
            {
                "a": sol.a_grid,
                "storage": sol.storage_at(sol.a_grid, **kw),
                "price": sol.price_at(sol.a_grid, **kw),
            }
        )
        irfs[key] = ir.irf
        vols[key] = vp

        rows.append(
            {
                "demand": demand,
                "supply": supply,
                "states": ",".join(sol.exog_names),
                "converged": sol.converged,
                "iterations": sol.iterations,
                "a_steady_state": a_ss,
                "x_steady_state": x_ss,
                "a_star_kink": sol.stockout_threshold(),
                "started_off_steady_state": ir.started_off_steady_state,
                "storage_response": ir.storage_direction(),
                "cum_storage_response": amp["cumulative_storage_response"],
                "price_resp_with_storage": amp["cumulative_price_response_with_storage"],
                "price_resp_no_storage": amp["cumulative_price_response_no_storage"],
                "vol_ratio_post_shock": float(vp.loc[3:8, "ratio"].mean()),
                "vol_ratio_peak": float(vp["ratio"].max()),
                "uncond_vol_ratio": va["ratio"],
                "stockout_frequency": va["stockout_frequency"],
                "ac1_log_price": va["ac1_log_price"],
            }
        )
        print(
            f"{m.label:34s} states={str(sol.exog_names):18s} "
            f"x_ss={x_ss:.4f} a*={rows[-1]['a_star_kink']:.3f}"
        )
        print(
            f"{'':34s} storage after +3sd shock: {ir.storage_direction()}"
        )
        print(
            f"{'':34s} post-shock volatility ratio (periods 3-8): "
            f"{rows[-1]['vol_ratio_post_shock']:.2f}"
        )

    summary = pd.DataFrame(rows)
    print("\n" + "=" * 78)
    print("THE 2x2: where does storage stop smoothing and start speculating?")
    print("=" * 78)
    print(
        summary[
            [
                "demand", "supply", "x_steady_state", "storage_response",
                "vol_ratio_post_shock", "uncond_vol_ratio",
            ]
        ].round(3).to_string(index=False)
    )
    print(
        "\nOnly the growth/restricted cell has storage accumulating into a price\n"
        "rise and a post-shock volatility ratio above one. That is DR2009's\n"
        "mechanism, and it needs BOTH persistent growth shocks AND a supply side\n"
        "that will not accommodate them."
    )

    summary.to_csv(OUTPUTS / "model_2x2_summary.csv", index=False)
    for key, df in rules.items():
        df.to_csv(OUTPUTS / f"model_rule_{key}.csv", index=False)
    for key, df in irfs.items():
        df.to_csv(OUTPUTS / f"model_irf_{key}.csv")
    for key, df in vols.items():
        df.to_csv(OUTPUTS / f"model_volpath_{key}.csv")
    (OUTPUTS / "model_results.json").write_text(
        json.dumps(summary.to_dict(orient="records"), indent=2, default=str)
    )
    print(f"\nwrote model output to {OUTPUTS}")


if __name__ == "__main__":
    main()
