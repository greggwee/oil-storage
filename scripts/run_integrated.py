"""The integrated model: Dvir-Rogoff structure in Bouchouev's coordinates.

Order matters here, so the script enforces it:

  A  PREDICTIONS.  Solve the two-boundary structural model in each of the four
     demand/supply cells and express it as Bouchouev would: capacity
     utilisation, the futures spread, the inventory process they imply.  No
     data is touched in this part.
  B  DATA.  The same moments for weekly Cushing inventories and the WTI spread.
  C  THE SQUEEZE MODEL, one factor against two.  Bouchouev's formula with the
     book's level-only inventory process, and with the level-plus-flow process
     that part A says restricted supply produces.  Fitted on 2011-2018,
     scored on 2019-2022.
  D  A DATED SUPPLY REGIME.  Does the flow signature move with measured US
     supply elasticity?  Indicative only: few independent windows.

Nothing here uses the levels regression of storage on availability, so the
accounting identity documented in docs/replication-audit.md cannot enter.

Usage::

    python scripts/run_integrated.py
    python scripts/run_integrated.py --quick
"""

from __future__ import annotations

import argparse
import json
import warnings

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run from a clone, no install

from oilstorage.build import spread_panel
from oilstorage.config import INTEGRATED, INTEGRATED_XMAX, OUTPUTS
from oilstorage.model import squeeze as sq
from oilstorage.model.simulate import implied_curve, steady_state
from oilstorage.model.storage import StorageModel
from oilstorage.sources import cpi, eia, fred

warnings.filterwarnings("ignore")
pd.set_option("display.width", 200)

CELLS = [("ar1", "flexible"), ("ar1", "restricted"), ("growth", "flexible"), ("growth", "restricted")]
LINE = "=" * 78


# --------------------------------------------------------------------------- A
def predictions(quick: bool) -> tuple[pd.DataFrame, dict]:
    print(LINE)
    print("A. PREDICTIONS of the two-boundary structural model (no data used)")
    print(LINE)
    print(f"calibration: {INTEGRATED}")
    print(f"capacity x_max = {INTEGRATED_XMAX} of one period's trend supply; "
          f"demand elasticity {INTEGRATED.demand_elasticity}\n")
    rows, sols = [], {}
    for demand, supply in CELLS:
        kw = dict(n_a=130 if quick else 150, n_exog=11 if quick else 13, n_quad=7,
                  a_min=0.75, a_max=1.9)
        sim = dict(T=300, reps=120 if quick else 300, burn=40)
        if demand == "growth":
            # log relative income is a random walk in the restricted cell, so
            # keep the horizon short enough to stay on the grid.
            kw["exog_span"] = 4.0
            sim = dict(T=70, reps=400 if quick else 1200, burn=10)
            if supply == "restricted":
                kw.update(logy_span=0.35, n_exog=11, n_a=130)
        m = StorageModel(demand=demand, supply=supply, cal=INTEGRATED,
                         x_max=INTEGRATED_XMAX, **kw)
        sol = m.solve(tol=1e-7, max_iter=800)
        sols[(demand, supply)] = sol
        c = implied_curve(sol, **sim)
        mom = sq.curve_moments(c["util"], c["spread_pct"])
        ou = sq.fit_ou(c["util"], dt=1.0)
        rows.append({
            "demand": demand, "supply": supply,
            "mean_util": float(c["util"].mean()),
            "P(stockout)": float((c["util"] <= 1e-6).mean()),
            "P(full)": float((c["util"] >= 1 - 1e-6).mean()),
            "ar1": mom["ar1"], "half_life": ou.half_life,
            "flow_phi": mom["flow_phi"], "corr": mom["corr"],
            "r2_level": mom.get("r2_level"), "r2_level+flow": mom.get("r2_both"),
            "t_flow": mom.get("t_flow"),
            "u_backw": mom["u_backwardation"], "u_cont": mom["u_contango"],
            "off_grid": c["off_grid_share"],
        })
    table = pd.DataFrame(rows).set_index(["demand", "supply"])
    print(table.round(3).to_string())
    print("""
Reading the table (one period of the model is not one week; compare shapes):
  ar1 / flow_phi   persistence of inventory levels / of inventory CHANGES
  corr             spread against utilisation
  r2_level(+flow)  how much of the spread the level explains, then level + flow
  u_backw / u_cont utilisation at the most extreme backwardations / contangos

What the table says the model predicts (read off it, before any data):""")
    t = table
    flex, rest = t.xs("flexible", level="supply"), t.xs("restricted", level="supply")
    neg = int((t["corr"] < 0).sum())
    print(f"  P1  the spread falls with utilisation in {neg} of {len(t)} cells"
          + ("" if neg == len(t) else
             "; it does NOT in " + ", ".join(f"{d}/{s}" for d, s in t.index[t["corr"] >= 0])
             + ", where a drifting income state moves both"))
    both = t["u_backw"].notna() & (t["u_backw"] < t["mean_util"]) & (t["u_cont"] > t["mean_util"])
    print(f"  P2  extreme spreads sit at the two boundaries in {int(both.sum())} of {len(t)} cells "
          "(the others never fill their capacity)")
    print(f"  P3  restricted supply: inventory AR(1) {rest['ar1'].min():.2f}-{rest['ar1'].max():.2f}, "
          f"flow persistence {rest['flow_phi'].min():.2f}-{rest['flow_phi'].max():.2f};\n"
          f"      flexible supply:   inventory AR(1) {flex['ar1'].min():.2f}-{flex['ar1'].max():.2f}, "
          f"flow persistence {flex['flow_phi'].min():.2f}-{flex['flow_phi'].max():.2f}")
    gain_r = (rest["r2_level+flow"] - rest["r2_level"])
    gain_f = (flex["r2_level+flow"] - flex["r2_level"])
    print(f"  P4  the level alone explains {rest['r2_level'].min():.2f}-{rest['r2_level'].max():.2f} of the "
          f"spread under restricted supply against {flex['r2_level'].min():.2f}-{flex['r2_level'].max():.2f} "
          f"under flexible;\n      adding the flow gains {gain_r.min():.3f}-{gain_r.max():.3f} and "
          f"{gain_f.min():.3f}-{gain_f.max():.3f} respectively -- small in both")

    # Bridge 1, shown at one state: the deferred spread as squeeze probabilities.
    sol = sols[("ar1", "restricted")]
    d = sol.spread_decomposition()
    e_mid = d["deferred"].shape[1] // 2
    print("\nBridge 1 at the mean income state, stationary demand / restricted supply:")
    print("  the deferred spread = P(stockout) x upside squeeze + P(full) x downside squeeze + P(interior) x (-carry)")
    show = []
    for u in (0.02, 0.25, 0.5, 0.75, 0.98):
        i = int(np.argmin(np.abs(sol.storage[:, e_mid] - u * INTEGRATED_XMAX)))
        show.append({"utilisation": sol.storage[i, e_mid] / INTEGRATED_XMAX,
                     "P(stockout)": d["pi_low"][i, e_mid], "P(full)": d["pi_high"][i, e_mid],
                     "from stockout": d["low"][i, e_mid], "from full": d["high"][i, e_mid],
                     "from interior": d["interior"][i, e_mid], "deferred spread": d["deferred"][i, e_mid]})
    print(pd.DataFrame(show).round(4).to_string(index=False))
    return table, sols


# --------------------------------------------------------------------------- B
def data_moments(wk: pd.DataFrame) -> pd.DataFrame:
    print("\n" + LINE)
    print("B. DATA: weekly Cushing utilisation and the WTI M1-M2 spread")
    print(LINE)
    print("the spread is in $/bbl (the percentage spread is unusable in April 2020, when the\n"
          "front price went to zero and below); flow_phi_sa removes week-of-year means first,\n"
          "to check the persistence is not just the seasonal cycle\n")
    # Seasonally adjusted flow: take out the average change for each week of the year.
    flow = wk["util"].diff()
    seasonal = flow.groupby(flow.index.isocalendar().week).transform("mean")
    sa_level = (flow - seasonal).fillna(0.0).cumsum()
    rows = []
    for label, sub in (("2011-2022", wk.loc["2011":"2022"]), ("2011-2014", wk.loc["2011":"2014"]),
                       ("2015-2019", wk.loc["2015":"2019"]), ("2020-2022", wk.loc["2020":"2022"]),
                       ("2023-2026", wk.loc["2023":])):
        for step, tag in ((1, "weekly"), (4, "4-weekly")):
            s = sub.iloc[::step]
            if len(s) < 40:
                continue
            mom = sq.curve_moments(s["util"].to_numpy(), s["spread"].to_numpy())
            sa = sq.fit_flow(sa_level.reindex(s.index).to_numpy())
            rows.append({"window": label, "sampling": tag, "n": len(s),
                         "ar1": mom["ar1"], "flow_phi": mom["flow_phi"], "flow_phi_sa": sa.phi,
                         "corr": mom["corr"],
                         "r2_level": mom.get("r2_level"), "r2_level+flow": mom.get("r2_both"),
                         "t_flow": mom.get("t_flow"),
                         "u_backw": mom["u_backwardation"], "u_cont": mom["u_contango"],
                         "u_median": mom["u_median"]})
    table = pd.DataFrame(rows).set_index(["window", "sampling"])
    print(table.round(3).to_string())
    return table


# --------------------------------------------------------------------------- C
def squeeze_horse_race(wk: pd.DataFrame) -> pd.DataFrame:
    print("\n" + LINE)
    print("C. THE SQUEEZE MODEL: one factor (level) against two (level + flow)")
    print(LINE)
    d = wk.copy()
    d["flow"] = d["util"].diff()
    d = d.dropna()
    train, test, late = d.loc["2011":"2018"], d.loc["2019":"2022"], d.loc["2023":]
    ou = sq.fit_ou(train["util"].to_numpy())
    fl = sq.fit_flow(train["util"].to_numpy())
    print(f"fitted on 2011-2018 (n={len(train)}), scored on 2019-2022 (n={len(test)}) "
          f"and 2023-2026 (n={len(late)})")
    print(f"one factor : AR(1) {ou.b:.4f}")
    print(f"two factor : flow persistence {fl.phi:.3f}, pull of the level {fl.kappa:.4f} per week")
    lo, hi = float(train["util"].min()), float(train["util"].max())

    def r2(y, f):
        return 1 - ((y - f) ** 2).sum() / ((y - y.mean()) ** 2).sum()

    def one(df, h):
        m = ou.xbar + ou.b ** h * (df["util"].to_numpy() - ou.xbar)
        return m, np.sqrt(ou.resid_sd ** 2 * (1 - ou.b ** (2 * h)) / (1 - ou.b ** 2))

    def two(df, h):
        m, v = fl.moments(df["util"].to_numpy(), df["flow"].to_numpy(), h)
        return m, np.sqrt(v)

    print("\nforecast sd of utilisation by horizon, against what happened:")
    for h in (4, 13, 26):
        real = (train["util"].shift(-h) - train["util"]).std()
        print(f"  {h:2d} weeks: one factor {one(train, h)[1]:.3f}   two factor "
              f"{two(train, h)[1]:.3f}   realised {real:.3f}")

    rows = []
    for h in (4, 13, 26):
        for name, f in (("one factor", one), ("two factor", two)):
            fit = sq.fit_boundary_curve(train["spread"].to_numpy(), *f(train, h), lo, hi)
            rows.append({"model": f"squeeze, {name}", "horizon_weeks": h, "R2 train": fit.r2,
                         "R2 2019-22": r2(test["spread"].to_numpy(), sq.apply_boundary_curve(fit, *f(test, h))),
                         "R2 2023-26": r2(late["spread"].to_numpy(), sq.apply_boundary_curve(fit, *f(late, h)))})
    # linear benchmarks, also fitted on the training window only
    for name, cols in (("linear, level", ["util"]), ("linear, level + flow", ["util", "flow4"])):
        def X(df):
            x = df.assign(flow4=df["util"] - df["util"].shift(4)).dropna()
            return np.column_stack([np.ones(len(x))] + [x[c].to_numpy() for c in cols]), x["spread"].to_numpy()
        Xt, yt = X(train)
        b = np.linalg.lstsq(Xt, yt, rcond=None)[0]
        row = {"model": name, "horizon_weeks": np.nan, "R2 train": r2(yt, Xt @ b)}
        for tag, df in (("R2 2019-22", test), ("R2 2023-26", late)):
            Xo, yo = X(df)
            row[tag] = r2(yo, Xo @ b)
        rows.append(row)
    table = pd.DataFrame(rows)
    print("\n" + table.round(3).to_string(index=False))

    # How robust is the two-factor gain?  Same fits; only the scoring changes.
    y = test["spread"].to_numpy()
    spring_2020 = (test.index >= "2020-03-01") & (test.index <= "2020-06-30")
    rng = np.random.default_rng(7)
    block, reps = 13, 4000
    starts = np.arange(0, len(y) - block + 1)
    draws = [np.concatenate([np.arange(s, s + block) for s in rng.choice(starts, len(y) // block + 1)])[:len(y)]
             for _ in range(reps)]
    robust = []
    for h in (4, 13, 26):
        p1, p2 = (sq.apply_boundary_curve(sq.fit_boundary_curve(train["spread"].to_numpy(), *f(train, h), lo, hi),
                                          *f(test, h)) for f in (one, two))
        g = np.array([r2(y[i], p2[i]) - r2(y[i], p1[i]) for i in draws])
        keep = ~spring_2020
        robust.append({"horizon_weeks": h, "gain 2019-22": r2(y, p2) - r2(y, p1),
                       "90% CI lo": float(np.quantile(g, 0.05)), "90% CI hi": float(np.quantile(g, 0.95)),
                       "share of draws > 0": float((g > 0).mean()),
                       "gain excl. Mar-Jun 2020": r2(y[keep], p2[keep]) - r2(y[keep], p1[keep])})
    robust = pd.DataFrame(robust)
    print("\nout-of-sample R2 gain of two factor over one factor, 2019-2022 "
          f"(moving-block bootstrap, {block}-week blocks):")
    print(robust.round(3).to_string(index=False))
    return table, robust


# --------------------------------------------------------------------------- D
def supply_regime(wk: pd.DataFrame) -> pd.DataFrame:
    print("\n" + LINE)
    print("D. A DATED SUPPLY REGIME (indicative: windows overlap and are few)")
    print(LINE)
    prod = eia.dnav("us_production")
    prod = prod / prod.index.days_in_month                       # kbbl per day
    px = fred.series("WTISPLC")
    real = (px / cpi.monthly().reindex(px.index)).dropna()
    m = pd.concat([np.log(prod).rename("q"), np.log(real).rename("p")], axis=1).dropna()
    m["dq"] = m["q"].diff(12)                                    # annual output growth
    m["dp_lag"] = m["p"].diff(12).shift(6)                       # price growth, 6 months earlier
    m.index = m.index.to_timestamp(how="end").normalize()

    rows = []
    starts = pd.date_range("2011-07-01", wk.index[-1] - pd.DateOffset(years=4), freq="12MS")
    for start in starts:
        end = start + pd.DateOffset(years=4)
        w = wk.loc[start:end]
        mm = m.loc[start:end].dropna()
        if len(w) < 150 or len(mm) < 36:
            continue
        X = np.column_stack([np.ones(len(mm)), mm["dp_lag"]])
        elasticity = float(np.linalg.lstsq(X, mm["dq"], rcond=None)[0][1])
        mom = sq.curve_moments(w["util"].to_numpy(), w["spread"].to_numpy())
        rows.append({"window": f"{start:%Y-%m}..{end:%Y-%m}", "supply_elasticity": elasticity,
                     "flow_phi": mom["flow_phi"], "ar1": mom["ar1"], "corr": mom["corr"],
                     "flow_gain_r2": mom["r2_both"] - mom["r2_level"]})
    table = pd.DataFrame(rows).set_index("window")
    print("supply elasticity = response of annual US crude output growth to real price growth "
          "six months earlier,\nestimated inside each four-year window")
    print(table.round(3).to_string())
    if len(table) >= 4:
        rc = table.corr(method="spearman")["supply_elasticity"]
        print(f"\nrank correlation with supply elasticity across {len(table)} overlapping windows: "
              f"flow_phi {rc['flow_phi']:+.2f}, corr {rc['corr']:+.2f}, flow_gain_r2 {rc['flow_gain_r2']:+.2f}")
        print("the model predicts all three NEGATIVE: more elastic supply => less persistent flows,\n"
              "a tighter (more negative) level relation, and less information in the flow.")
    return table


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    pred, _ = predictions(args.quick)
    wk = spread_panel()
    data = data_moments(wk)
    race, robust = squeeze_horse_race(wk)
    regime = supply_regime(wk)

    pred.to_csv(OUTPUTS / "integrated_predictions.csv")
    data.to_csv(OUTPUTS / "integrated_data_moments.csv")
    race.to_csv(OUTPUTS / "integrated_squeeze_race.csv", index=False)
    robust.to_csv(OUTPUTS / "integrated_squeeze_gain.csv", index=False)
    regime.to_csv(OUTPUTS / "integrated_supply_regime.csv")
    (OUTPUTS / "integrated_results.json").write_text(json.dumps({
        "quick_run": bool(args.quick),
        "predictions": pred.reset_index().to_dict(orient="records"),
        "data": data.reset_index().to_dict(orient="records"),
        "squeeze_race": race.to_dict(orient="records"),
        "squeeze_gain": robust.to_dict(orient="records"),
        "supply_regime": regime.reset_index().to_dict(orient="records"),
    }, indent=2, default=str))
    print(f"\nwrote tables to {OUTPUTS}")


if __name__ == "__main__":
    main()
