"""Solve and simulate the extended storage model (DR2009 S.4-5, DR2014 S.2).

Two parts, because the two papers use different parameters:

  A  DR2009's Section 5 at the calibration its figures are drawn with
     (``config.DR2009_FIGURES``), printed beside values read off the paper's
     Figures 6 and 8.  This is the replication check.
  B  The 2x2 -- two demand processes crossed with two supply regimes -- at
     DR2014's footnote-8 calibration (``config.BASELINE``).

Every experiment starts at the deterministic steady state.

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

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run from a clone, no install

from oilstorage.config import BASELINE, DR2009_FIGURES, DR2009_SHOCK, OUTPUTS
from oilstorage.model.simulate import (
    _no_storage_path,
    _paths,
    impulse_response,
    steady_state,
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

#: Read off DR2009 Figure 6 (periods 1-5) and Figure 8 ("periods out" 1-4).
PAPER_FIG6 = {
    "availability": [1.0, 1.165, 1.135, 1.11, 1.095],
    "storage": [0.0, 0.021, 0.013, 0.0065, 0.0034],
    "price": [1.0, 0.755, 0.79, 0.82, 0.84],
    "production": [1.30, 1.19, 1.142, 1.12, 1.11],
}
PAPER_FIG8 = {
    "with_storage": [0.0271, 0.0211, 0.0178, 0.0160],
    "no_storage": [0.0123, 0.0154, 0.0158, 0.0158],
}


def part_a(n_a: int, n_exog: int, reps: int) -> dict:
    line = "=" * 78
    print(line)
    print("PART A  DR2009 Section 5 at the calibration its figures use")
    print(line)
    print(f"calibration: {DR2009_FIGURES}")
    print(f"shock: {DR2009_SHOCK} in the growth rate (the paper calls it three sd; "
          f"it is {DR2009_SHOCK / DR2009_FIGURES.sigma_nu:.0f} at the stated sd)\n")
    out: dict[str, object] = {}
    for phi in (0.45, 0.50):
        import dataclasses

        cal = dataclasses.replace(DR2009_FIGURES, phi=phi)
        m = StorageModel(
            demand="growth", supply="restricted", cal=cal, n_a=n_a, n_exog=n_exog,
            n_quad=7, a_min=0.5, a_max=2.2, exog_span=9.5, logy_span=0.5,
        )
        sol = m.solve(tol=1e-8, max_iter=600)
        a_ss, x_ss = steady_state(sol)

        # Figure 6: deterministic path from the paper's start (a = 1, x = 0).
        det = np.zeros((1, 8))
        det[0, 0] = DR2009_SHOCK
        fig6 = _paths(sol, det, 1.0)
        none = _no_storage_path(sol, det, 1.0)
        print(f"persistence {phi}:  steady state a = {a_ss:.4f}, x = {x_ss:.4f}, "
              f"kink a* = {sol.stockout_threshold():.3f}  (paper: a = 1.275, x ~ 0)")
        print("  FIGURE 6          period 1     2      3      4      5")
        for key in ("availability", "storage", "price", "production"):
            print(f"    {key:13s} ours  {np.round(fig6[key][0, :5], 4)}")
            print(f"    {'':13s} paper {PAPER_FIG6[key]}")
        print(f"    {'price, no stg':13s} ours  {np.round(none[0, :5], 4)}   paper: 1.0, .737, .80, .83")

        # Figure 8: stochastic, from the steady state, shock opens the run.
        vp = volatility_path(sol, T=30, reps=reps, shock=DR2009_SHOCK)
        print("  FIGURE 8          residual measure      |  true dispersion (sd of growth)")
        print("    period   with    none    ratio        |   with    none    ratio")
        for t in range(3, 9):
            r = vp.loc[t]
            print(f"      {t:2d}    {r['with_storage']:.4f}  {r['no_storage']:.4f}  {r['ratio']:5.2f}"
                  f"        |  {r['sd_with']:.4f}  {r['sd_no']:.4f}  {r['sd_ratio']:5.2f}")
        print(f"    paper, periods out 1-4: with {PAPER_FIG8['with_storage']}")
        print(f"                            none {PAPER_FIG8['no_storage']}   ratio 2.20 1.37 1.13 1.01")
        print(f"    off-grid share of simulated states: {vp.attrs['off_grid_share']:.4f}\n")
        vp.to_csv(OUTPUTS / f"model_dr2009_fig8_phi{int(phi * 100)}.csv")
        out[f"phi_{phi}"] = {
            "steady_state": [a_ss, x_ss],
            "kink": sol.stockout_threshold(),
            "fig6_storage": [float(v) for v in fig6["storage"][0, :5]],
            "fig6_price": [float(v) for v in fig6["price"][0, :5]],
            "fig8_peak_ratio": float(vp["ratio"].max()),
            "fig8_peak_sd_ratio": float(vp["sd_ratio"].max()),
        }
    return out


def part_b(n_a: int, n_exog: int, reps: int) -> pd.DataFrame:
    line = "=" * 78
    print(line)
    print("PART B  The 2x2 at DR2014's footnote-8 calibration, from the steady state")
    print(line)
    print(f"calibration: {BASELINE}\n")
    rows = []
    for demand, supply in CELLS:
        kw = dict(n_a=n_a, n_exog=n_exog, n_quad=7)
        if demand == "growth":
            kw["exog_span"] = 5.0
            if supply == "restricted":
                kw["logy_span"] = 0.6
        m = StorageModel(demand=demand, supply=supply, cal=BASELINE, **kw)
        sol = m.solve(tol=1e-8, max_iter=600)
        a_ss, x_ss = steady_state(sol)
        ir = impulse_response(sol, T=30, reps=reps, shock_period=1)
        vp = volatility_path(sol, T=30, reps=reps)
        key = f"{demand}_{supply}"

        kw_rule = {k: np.full_like(sol.a_grid, v) for k, v in sol.mean_exog().items()}
        pd.DataFrame(
            {
                "a": sol.a_grid,
                "storage": sol.storage_at(sol.a_grid, **kw_rule),
                "price": sol.price_at(sol.a_grid, **kw_rule),
            }
        ).to_csv(OUTPUTS / f"model_rule_{key}.csv", index=False)
        ir.irf.to_csv(OUTPUTS / f"model_irf_{key}.csv")
        vp.to_csv(OUTPUTS / f"model_volpath_{key}.csv")

        # AR(1) of log price over a horizon short enough to stay on the grid.
        rng = np.random.default_rng(11)
        sims = _paths(sol, rng.standard_normal((4000, 40)) * m.shock_sd, a_ss)
        lp = np.log(sims["price"])
        lp = lp - lp.mean(axis=1, keepdims=True)
        den = (lp ** 2).sum(axis=1)
        ac1 = float(np.mean((lp[:, 1:] * lp[:, :-1]).sum(axis=1)[den > 0] / den[den > 0]))

        rows.append(
            {
                "demand": demand,
                "supply": supply,
                "states": ",".join(sol.exog_names),
                "a_steady_state": a_ss,
                "x_steady_state": x_ss,
                "a_star_kink": sol.stockout_threshold(),
                "storage_response": ir.storage_direction(),
                "cum_storage_response": float(ir.irf["storage"].iloc[1:9].sum()),
                "resid_vol_ratio_p3_6": float(vp.loc[3:6, "ratio"].mean()),
                "resid_vol_ratio_peak": float(vp.loc[3:10, "ratio"].max()),
                "dispersion_ratio_p3_6": float(vp.loc[3:6, "sd_ratio"].mean()),
                "ac1_log_price_T40": ac1,
                "off_grid_share": float(vp.attrs["off_grid_share"]),
            }
        )
        r = rows[-1]
        print(f"{m.label:34s} x_ss = {x_ss:.4f}  a* = {r['a_star_kink']:.3f}")
        print(f"{'':34s} storage after +3sd shock: {r['storage_response']}")
        print(f"{'':34s} volatility ratio, periods 3-6: residual measure "
              f"{r['resid_vol_ratio_p3_6']:.2f}, true dispersion {r['dispersion_ratio_p3_6']:.2f}")

    summary = pd.DataFrame(rows)
    print("\n" + line)
    print("THE 2x2: where does storage stop smoothing and start amplifying?")
    print(line)
    cols = ["demand", "supply", "x_steady_state", "storage_response",
            "resid_vol_ratio_p3_6", "dispersion_ratio_p3_6", "ac1_log_price_T40"]
    print(summary[cols].round(3).to_string(index=False))
    print(
        "\nOnly the growth/restricted cell has storage rising after the shock and "
        "both\nvolatility ratios above one. The size depends on the calibration and "
        "on the\nmeasure: see Part A and docs/replication-audit.md."
    )
    return summary


def part_c() -> pd.DataFrame:
    """Demand elasticity sweep: Bouchouev's degeneracy argument (Virtual Barrels
    Fig. 3.3) checked in the one-boundary model, at BASELINE otherwise.

    p(a)/p(1)     the price curve normalised at a = 1, at both tails
    slope ratio   d log p / d log a at a = 1, over the demand curve's own -gamma:
                  how far storage flattens the middle of the curve
    x_ss          steady-state storage, in periods of trend supply
    """
    import dataclasses

    print("=" * 78)
    print("C. Demand elasticity sweep, one boundary (stationary demand, BASELINE otherwise)")
    print("=" * 78)
    rows = []
    for supply in ("flexible", "restricted"):
        for gamma in (2.0, 5.0, 10.0, 20.0):
            cal = dataclasses.replace(BASELINE, gamma=gamma)
            sol = StorageModel(demand="ar1", supply=supply, cal=cal).solve(tol=1e-8, max_iter=2000)
            ex = sol.mean_exog()

            def p(a: float) -> float:
                return float(np.ravel(sol.price_at(np.array([a]), **ex))[0])

            slope = (np.log(p(1.1)) - np.log(p(0.9))) / (np.log(1.1) - np.log(0.9))
            _, x_ss = steady_state(sol)
            rows.append({
                "supply": supply, "gamma": gamma, "elasticity": -1.0 / gamma,
                "p(0.6)/p(1)": p(0.6) / p(1.0), "p(1.4)/p(1)": p(1.4) / p(1.0),
                "slope ratio": slope / -gamma, "kink a*": sol.stockout_threshold(),
                "x_ss (periods of supply)": x_ss / cal.Zbar, "converged": sol.converged,
            })
    table = pd.DataFrame(rows)
    print(table.round(3).to_string(index=False))
    return table


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    n_a, n_exog, reps = (80, 11, 4000) if args.quick else (120, 15, 20000)

    a = part_a(n_a, n_exog, reps)
    print()
    b = part_b(n_a, n_exog, reps)
    print()
    c = part_c()

    b.to_csv(OUTPUTS / "model_2x2_summary.csv", index=False)
    c.to_csv(OUTPUTS / "model_gamma_sweep.csv", index=False)
    (OUTPUTS / "model_results.json").write_text(
        json.dumps(
            {"quick_run": bool(args.quick), "dr2009_figures": a,
             "two_by_two": b.to_dict(orient="records"),
             "gamma_sweep": c.to_dict(orient="records")},
            indent=2, default=str,
        )
    )
    print(f"\nwrote model output to {OUTPUTS}")


if __name__ == "__main__":
    main()
