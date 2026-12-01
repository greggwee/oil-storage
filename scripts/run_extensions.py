"""Bouchouev first: does each Dvir-Rogoff insight improve the squeeze model?

Implements the evaluation fixed in docs/dr-extends-bouchouev.md (sections 3-4)
before any result was seen:

  B0  Bouchouev's one-factor inventory process
  E1  + persistent flow (supply rigidity)
  E2  + the demand state (PADD 2 refinery runs vs seasonal norm)
  E3  + volatility regimes (trailing shock volatility scales the uncertainty)
  E4  E1 + E2 + E3

Each is an inventory forecast plugged into the book's eq. (3.12) boundary curve,
fitted on 2011-2018 and scored on 2019-2022 (2023-2026 reported, no verdict).

Usage::

    python scripts/run_extensions.py
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run from a clone, no install

from oilstorage.build import extension_panel
from oilstorage.config import OUTPUTS
from oilstorage.model import extensions as ex
from oilstorage.model import squeeze as sq

warnings.filterwarnings("ignore")
pd.set_option("display.width", 200)
LINE = "=" * 78
PRIMARY_H, SECONDARY_H = 4, 13
DEMANDS = {"d_padd2": "PADD 2 refinery input (primary)", "d_us_ref": "US refinery input",
           "d_products": "US products supplied", "d_ip": "US industrial production"}


def main() -> None:
    p = extension_panel()
    x = p["util"].to_numpy()
    y = p["spread"].to_numpy()
    idx = p.index
    train = np.asarray((idx >= "2011-01-01") & (idx <= "2018-12-31"))
    test = np.asarray((idx >= "2019-01-01") & (idx <= "2022-12-31"))
    late = np.asarray(idx >= "2023-01-01")
    spring = np.asarray((idx >= "2020-03-01") & (idx <= "2020-06-30"))
    lo, hi = float(x[train].min()), float(x[train].max())

    print(LINE)
    print("BOUCHOUEV FIRST: Dvir-Rogoff insights as extensions of the squeeze model")
    print(LINE)
    print(f"weekly {idx[0].date()} - {idx[-1].date()}; train n={train.sum()}, "
          f"test n={test.sum()}, 2023-26 n={late.sum()}")

    # ---- the inventory processes, fitted on the training window only
    def tr(v):
        return np.where(train, v, np.nan)

    b0 = ex.fit_process(tr(x), flow=False)
    e1 = ex.fit_process(tr(x))
    e2 = {k: ex.fit_process(tr(x), demand=tr(p[k].to_numpy())) for k in DEMANDS}

    # E3: trailing volatility of E1's one-step shocks, relative to training
    r1 = e1.flow_residuals(x)
    train_rms = float(np.sqrt(np.nanmean(r1[train] ** 2)))
    scale = ex.volatility_scale(r1, train_rms=train_rms)
    scale_filled = np.where(np.isfinite(scale), scale, 1.0)   # neutral before 26 shocks exist
    print(f"E3 scale: undefined (set to 1) for the first {int(np.isnan(scale).sum())} weeks of "
          f"the panel; range in test {np.nanmin(scale[test]):.2f}-{np.nanmax(scale[test]):.2f}")

    # ---- (a) mechanism checks on the training window
    print("\n(a) MECHANISM, training window 2011-2018")
    mech = {"E1": {"phi": float(e1.coef.loc["f", "coef"]), "t_hac": float(e1.coef.loc["f", "t_hac"])}}
    print(f"  E1 flow persistence phi {mech['E1']['phi']:.3f} (HAC t {mech['E1']['t_hac']:+.2f})")
    for k, label in DEMANDS.items():
        c = e2[k].coef.loc["d"]
        rho = e2[k].demand_coef.loc["d", "coef"]
        mech[k] = {"delta": float(c["coef"]), "t_hac": float(c["t_hac"]), "rho": float(rho)}
        print(f"  E2 {label:34s} delta {c['coef']:+.5f} (HAC t {c['t_hac']:+.2f}), "
              f"demand persistence rho {rho:.3f}")
    m1, _ = e1.moments(x, PRIMARY_H)
    err = np.r_[x[PRIMARY_H:] - m1[:-PRIMARY_H], np.full(PRIMARY_H, np.nan)]
    ok = train & np.isfinite(err) & np.isfinite(scale)
    slope = ex.hac_ols(err[ok] ** 2, np.column_stack([np.ones(ok.sum()), scale[ok] ** 2]),
                       lags=8, names=["const", "s2"]).loc["s2"]
    mech["E3"] = {"slope": float(slope["coef"]), "t_hac": float(slope["t_hac"])}
    print(f"  E3 squared 4-week forecast error on s(t)^2: slope {slope['coef']:+.6f} "
          f"(HAC t {slope['t_hac']:+.2f})")

    # ---- forecasts and squeeze fits
    def forecast(name, h):
        if name == "B0":
            m, sd = b0.moments(x, h)
            return m, np.full_like(m, sd)
        if name == "E1":
            m, sd = e1.moments(x, h)
            return m, np.full_like(m, sd)
        if name == "E3":
            m, sd = e1.moments(x, h)
            return m, sd * scale_filled
        if name.startswith("E2"):
            k = name.split(":")[1]
            m, sd = e2[k].moments(x, h, demand=p[k].to_numpy())
            return m, np.full_like(m, sd)
        if name == "E4":
            m, sd = e2["d_padd2"].moments(x, h, demand=p["d_padd2"].to_numpy())
            return m, sd * scale_filled
        raise KeyError(name)

    models = ["B0", "E1", "E2:d_padd2", "E3", "E4"] + [f"E2:{k}" for k in DEMANDS if k != "d_padd2"]
    preds, rows = {}, []
    for h in (PRIMARY_H, SECONDARY_H):
        for name in models:
            m, w = forecast(name, h)
            use = train & np.isfinite(m)
            fit = sq.fit_boundary_curve(y[use], m[use], w[use], lo, hi)
            pr = sq.apply_boundary_curve(fit, np.where(np.isfinite(m), m, np.nanmean(m)), w)
            preds[(name, h)] = pr
            rows.append({"model": name, "horizon": h, "R2 train": fit.r2,
                         "R2 2019-22": ex.r2_oos(y[test], pr[test]),
                         "R2 2019-22 excl. spring 2020": ex.r2_oos(y[test & ~spring], pr[test & ~spring]),
                         "R2 2023-26": ex.r2_oos(y[late], pr[late])})
    squeeze_table = pd.DataFrame(rows)

    # ---- linear counterparts
    flow4 = np.r_[np.full(4, np.nan), x[4:] - x[:-4]]
    lin_specs = {"L1 level + flow": [x, flow4],
                 "L2 + demand (PADD 2)": [x, flow4, p["d_padd2"].to_numpy()],
                 "L3 + volatility scale": [x, flow4, scale_filled],
                 "L4 + both": [x, flow4, p["d_padd2"].to_numpy(), scale_filled]}
    lin_rows = []
    for name, cols in lin_specs.items():
        X = np.column_stack([np.ones(len(x))] + cols)
        use = train & np.isfinite(X).all(axis=1)
        b = np.linalg.lstsq(X[use], y[use], rcond=None)[0]
        pr = X @ b
        preds[(name, None)] = pr
        t_ok, l_ok = test & np.isfinite(pr), late & np.isfinite(pr)
        lin_rows.append({"model": name, "R2 train": ex.r2_oos(y[use], pr[use]),
                         "R2 2019-22": ex.r2_oos(y[t_ok], pr[t_ok]),
                         "R2 2019-22 excl. spring 2020": ex.r2_oos(y[t_ok & ~spring], pr[t_ok & ~spring]),
                         "R2 2023-26": ex.r2_oos(y[l_ok], pr[l_ok])})
    linear_table = pd.DataFrame(lin_rows)

    print("\nSQUEEZE MODELS (Bouchouev eq. 3.12 with each inventory forecast)")
    print(squeeze_table.round(3).to_string(index=False))
    print("\nLINEAR COUNTERPARTS")
    print(linear_table.round(3).to_string(index=False))

    # ---- (b) accuracy: gains over E1 at the primary horizon
    print(f"\n(b) ACCURACY: out-of-sample gain over E1 at {PRIMARY_H} weeks, 2019-2022 "
          "(13-week moving-block bootstrap)")
    yt = y[test]
    gains = {}
    # E1 is the base the others build on; its own gain over Bouchouev's B0 first
    g = ex.block_bootstrap_gain(yt, preds[("B0", PRIMARY_H)][test], preds[("E1", PRIMARY_H)][test])
    g["gain excl. spring 2020"] = (ex.r2_oos(y[test & ~spring], preds[("E1", PRIMARY_H)][test & ~spring])
                                   - ex.r2_oos(y[test & ~spring], preds[("B0", PRIMARY_H)][test & ~spring]))
    gains["E1 (vs B0)"] = g
    for name in ["E2:d_padd2", "E3", "E4", "E2:d_us_ref", "E2:d_products", "E2:d_ip"]:
        base, new = preds[("E1", PRIMARY_H)], preds[(name, PRIMARY_H)]
        g = ex.block_bootstrap_gain(yt, base[test], new[test])
        g["gain excl. spring 2020"] = (ex.r2_oos(y[test & ~spring], new[test & ~spring])
                                       - ex.r2_oos(y[test & ~spring], base[test & ~spring]))
        gains[name] = g
    for name in ["L2 + demand (PADD 2)", "L3 + volatility scale", "L4 + both"]:
        base, new = preds[("L1 level + flow", None)], preds[(name, None)]
        ok = test & np.isfinite(base) & np.isfinite(new)
        g = ex.block_bootstrap_gain(y[ok], base[ok], new[ok])
        ok2 = ok & ~spring
        g["gain excl. spring 2020"] = ex.r2_oos(y[ok2], new[ok2]) - ex.r2_oos(y[ok2], base[ok2])
        gains[name + " (vs L1)"] = g
    gain_table = pd.DataFrame(gains).T
    print(gain_table.round(3).to_string())

    # ---- tails
    thr = float(np.quantile(np.abs(y[train]), 0.9))
    tail = test & (np.abs(y) >= thr)
    tail_rows = {name: float(np.mean(np.abs(y[tail] - preds[(name, PRIMARY_H)][tail])))
                 for name in ["B0", "E1", "E2:d_padd2", "E3", "E4"]}
    tail_rows["L1 level + flow"] = float(np.nanmean(np.abs(y[tail] - preds[("L1 level + flow", None)][tail])))
    print(f"\nTAILS: mean absolute error on the {int(tail.sum())} test weeks with |spread| >= "
          f"{thr:.2f} (training 90th percentile)")
    print("  " + "   ".join(f"{k} {v:.2f}" for k, v in tail_rows.items()))

    # ---- verdicts, by the rule fixed in advance
    def verdict(mech_ok: bool, g: dict) -> str:
        acc_ok = g["gain"] > 0 and g["lo90"] > 0
        if not mech_ok:
            return "NOT SUPPORTED"
        return "SUPPORTED" if acc_ok else "MECHANISM ONLY"

    e2_mech = mech["d_padd2"]["delta"] < 0 and abs(mech["d_padd2"]["t_hac"]) > 2
    e3_mech = mech["E3"]["slope"] > 0 and mech["E3"]["t_hac"] > 2
    verdicts = {"E2 demand state": verdict(e2_mech, gains["E2:d_padd2"]),
                "E3 volatility regimes": verdict(e3_mech, gains["E3"])}
    print("\nVERDICTS (rule in docs/dr-extends-bouchouev.md section 4)")
    for k, v in verdicts.items():
        print(f"  {k:24s} {v}")

    # ---- EXPLORATORY: added after the pre-registered results above were seen.
    # Industrial production was one of four secondary demand measures and the
    # only one whose gain cleared zero.  These checks ask how far to trust that.
    print("\nEXPLORATORY (added after the results above were seen; not part of any verdict)")
    explore = {}
    g = ex.block_bootstrap_gain(yt, preds[("E1", PRIMARY_H)][test], preds[("E2:d_ip", PRIMARY_H)][test],
                                extra_quantiles=(0.0125,))
    explore["IP, 4 weeks, Bonferroni lower bound (4 measures, 90% family)"] = g["q0.0125"]
    print(f"  IP gain at 4 weeks {g['gain']:+.3f}; lower bound of a 97.5% interval "
          f"(Bonferroni over the four demand measures) {g['q0.0125']:+.3f}")
    g13 = ex.block_bootstrap_gain(yt, preds[("E1", SECONDARY_H)][test], preds[("E2:d_ip", SECONDARY_H)][test])
    explore["IP, 13 weeks"] = g13
    print(f"  IP gain at 13 weeks {g13['gain']:+.3f}, 90% interval ({g13['lo90']:+.3f}, {g13['hi90']:+.3f})")
    X1 = np.column_stack([np.ones(len(x)), x, flow4])
    X2 = np.column_stack([X1, p["d_ip"].to_numpy()])
    use = train & np.isfinite(X2).all(axis=1)
    pl1 = X1 @ np.linalg.lstsq(X1[use], y[use], rcond=None)[0]
    pl2 = X2 @ np.linalg.lstsq(X2[use], y[use], rcond=None)[0]
    okl = test & np.isfinite(pl1)
    gl = ex.block_bootstrap_gain(y[okl], pl1[okl], pl2[okl])
    explore["linear + IP vs L1"] = gl
    print(f"  linear level + flow + IP vs level + flow: gain {gl['gain']:+.3f}, "
          f"90% interval ({gl['lo90']:+.3f}, {gl['hi90']:+.3f})")
    for yr in (2019, 2020, 2021, 2022):
        m = test & (idx.year == yr)
        d_gain = ex.r2_oos(y[m], preds[("E2:d_ip", PRIMARY_H)][m]) - ex.r2_oos(y[m], preds[("E1", PRIMARY_H)][m])
        explore[f"IP gain {yr}"] = d_gain
    print("  IP gain at 4 weeks by year: " + ", ".join(
        f"{yr} {explore[f'IP gain {yr}']:+.3f}" for yr in (2019, 2020, 2021, 2022)))

    squeeze_table.to_csv(OUTPUTS / "extensions_squeeze.csv", index=False)
    linear_table.to_csv(OUTPUTS / "extensions_linear.csv", index=False)
    gain_table.to_csv(OUTPUTS / "extensions_gains.csv")
    (OUTPUTS / "extensions_results.json").write_text(json.dumps({
        "sample": [str(idx[0].date()), str(idx[-1].date())],
        "n": {"train": int(train.sum()), "test": int(test.sum()), "late": int(late.sum())},
        "mechanism": mech, "gains": gains, "tails": {"threshold": thr, "n": int(tail.sum()), "mae": tail_rows},
        "verdicts": verdicts,
        "exploratory": explore,
        "process": {"E1": e1.coef["coef"].to_dict(), "E2_padd2": e2["d_padd2"].coef["coef"].to_dict()},
    }, indent=2, default=float))
    print(f"\nwrote tables to {OUTPUTS}")


if __name__ == "__main__":
    main()
