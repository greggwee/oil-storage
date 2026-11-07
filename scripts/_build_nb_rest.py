"""Generate notebooks 02-05."""

from __future__ import annotations

import pathlib

import nbformat as nbf

ROOT = pathlib.Path(__file__).resolve().parent.parent
NB = ROOT / "notebooks"
NB.mkdir(parents=True, exist_ok=True)

KERNEL = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.11"},
}


def write(name: str, cells: list) -> None:
    nb = nbf.v4.new_notebook()
    nb["cells"] = cells
    nb.metadata.update(KERNEL)
    nbf.write(nb, NB / name)
    print(f"wrote {name} ({len(cells)} cells)")


def md(s):
    return nbf.v4.new_markdown_cell(s.strip())


def co(s):
    return nbf.v4.new_code_cell(s.strip())


# ---------------------------------------------------------------- notebook 02
write(
    "02_three_epochs_updated.ipynb",
    [
        md(r"""
# Three Epochs of Oil, re-run through 2026

Dvir & Rogoff (2009) test for changes in the persistence and volatility of the
real oil price over 1861–2008. This notebook runs the same two tests on the same
series extended to the present, and asks whether the four-epoch structure they
found survives eighteen more years of data — including the 2014 collapse, the
2020 negative-price episode and the 2022 spike.

Notebook 01 explains what the estimators compute and why. Here we just run them.
"""),
        co(r"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from oilstorage import build
from oilstorage.config import DR2009_EPOCHS, DR2009_HLT_SAMPLES
from oilstorage.econ import baiperron, hlt

plt.rcParams.update({"figure.figsize": (11, 4), "axes.grid": True,
                     "grid.alpha": .3, "figure.dpi": 110})

panel = build.annual_prices()
print(panel.provenance())
price = panel.data["price_real"].dropna()
base = panel.data.attrs["base_year"]
print(f"\nsample {price.index.min()}-{price.index.max()}  ({len(price)} years), {base} USD/bbl")
"""),
        md(r"""
## The series

Nominal prices are the Energy Institute (formerly BP) splice that DR2009 use —
US average 1861–1944, Arabian Light 1945–1983, Brent dated 1984 onward —
deflated by the long US CPI. Note that we deflate with CPI where BP/EI use the
GDP deflator, so real *levels* differ a little from the paper's printed table;
both tests below run on log growth and are unaffected.
"""),
        co(r"""
fig, ax = plt.subplots(figsize=(11, 4.5))
ax.plot(price.index, price.values, lw=1.2, color="#1f4e79")
for yr, lab in [(1877, "1877"), (1934, "1934"), (1972, "1972")]:
    ax.axvline(yr, color="#c00", ls="--", lw=.9)
    ax.text(yr + 1, price.max() * .95, lab, color="#c00", fontsize=9)
ax.set(title=f"Real crude oil price, {base} USD/bbl (DR2009 break dates marked)",
       xlabel="", ylabel=f"{base} USD/bbl")
plt.tight_layout(); plt.show()

price.pipe(lambda s: pd.DataFrame({
    "mean": s.groupby(pd.cut(s.index, [1860, 1877, 1933, 1971, s.index.max()])).mean(),
    "sd": s.groupby(pd.cut(s.index, [1860, 1877, 1933, 1971, s.index.max()])).std(),
})).round(2)
"""),
        md("## Table 1 — summary statistics by epoch"),
        co(r"""
from scripts.run_epochs import epoch_table
t1 = epoch_table(price)
t1.round(3)
"""),
        md(r"""
DR2009's finding was that epochs I and IV resemble each other and both differ
from II–III. Check the `abs_growth_sd` column: that is their volatility measure
and the basis of the comparison.
"""),
        md(r"""
## Table 2 — change in persistence (HLT)

Run twice, because the test accommodates a single break and the series has two
obvious candidates. Critical values are simulated under **both** the I(0) and
I(1) nulls, and we report a rejection only when the statistic clears both — a
little more conservative than the paper's $e^{-bJ}$ modification.
"""),
        co(r"""
results = {}
for label, (start, end, expected) in DR2009_HLT_SAMPLES.items():
    end = end if end is not None else int(price.index.max())
    res = hlt.run(price.loc[start:end], reps=1000)
    results[label] = (res, expected, start, end)
    brk, ci = res.break_label(expected), res.kim_ci(expected)
    focus = ("MSR","MER","MXR") if expected == "I(1)->I(0)" else ("MS","ME","MX")
    print(f"\n=== {start}-{end}, DR2009 expect {expected} ===")
    print(f"change-point {brk}   Kim 95% CI ({ci[0]}, {ci[1]})   J = {res.J:,.1f}")
    display(res.summary().loc[list(focus)].round(3))
"""),
        co(r"""
fig, axes = plt.subplots(1, 2, figsize=(12, 3.6))
for ax, (label, (res, expected, start, end)) in zip(axes, results.items()):
    seq = res.sequence
    yrs = [res.index[min(p, len(res.index)-1)] for p in seq.index]
    stat = seq["K"] if expected == "I(0)->I(1)" else 1/seq["K"]
    ax.plot(yrs, stat, color="#1f4e79")
    brk = res.break_label(expected)
    ax.axvline(brk, color="#c00", ls="--", label=f"estimate {brk}")
    paper = 1877 if expected == "I(1)->I(0)" else 1972
    ax.axvline(paper, color="#888", ls=":", label=f"DR2009 {paper}")
    ax.set(title=f"{start}-{end}: {'1/K' if expected!='I(0)->I(1)' else 'K'}(tau)",
           yscale="log"); ax.legend(fontsize=8)
plt.tight_layout(); plt.show()
"""),
        md(r"""
**Read the peak, not the number.** The statistic spikes where the series' two
halves behave most differently. The estimated dates land close to DR2009's, and
their confidence intervals contain the paper's estimates — but those intervals
are wide, which is the paper's own caution: confidence in the *existence* of a
break far exceeds confidence in its date.
"""),
        md(r"""
## Table 3 — multiple breaks in volatility (Bai–Perron)

Volatility is $|\hat u_t|$ from regressing log price growth on one lag. Breaks
are searched in its mean by dynamic programming, with critical values simulated
under the no-break null.
"""),
        co(r"""
vol = baiperron.volatility(price)
model = baiperron.fit(vol, max_breaks=5, trim=0.15, reps=300)

cmp = pd.DataFrame({"supF(k|0)": model.sup_f, "supF(l+1|l)": model.sequential})
cmp["cv_5%_supF(k|0)"] = model.crit.loc[("supF(k|0)", 0.05)]
cmp["cv_5%_supF(l+1|l)"] = model.crit.loc[("supF(l+1|l)", 0.05)]
cmp["BIC"], cmp["LWZ"] = model.bic, model.lwz
display(cmp.round(3))

rules = {r: model.select(rule=r) for r in ("sequential","last_significant","bic","lwz")}
print("breaks selected by each rule:", rules)
"""),
        md(r"""
### The rules disagree, and that is the interesting part

The standard sequential rule stops at the first insignificant
$\sup F(l{+}1|l)$ and finds **0** breaks. The last-significant rule finds **3**.
This is precisely the failure mode Bai & Perron flag (2003, pp. 15–16): when the
first and last regimes resemble each other — as high-volatility epochs I and IV
do — the sequential rule loses power. Their recommendation, which DR2009 adopt,
is the last-significant rule. BIC lands in between.

So the 3-break answer is not a convenient choice; it is the one the method's
authors prescribe for exactly this configuration.
"""),
        co(r"""
m = rules["last_significant"] or rules["bic"]
print(f"using m = {m}\n")
seg = model.segment_means(m)
for (lo, hi), d in zip(model.ci(m), model.break_labels(m)):
    print(f"  break at {d}   95% CI ({lo}, {hi})")
display(seg.round(4))

paper = pd.DataFrame({
    "DR2009 break": [1878, 1934, 1972],
    "updated break": model.break_labels(m)[:3] if m >= 3 else [None]*3,
    "DR2009 segment vol": [0.381, 0.195, 0.061],
    "updated segment vol": seg["mean"].iloc[:3].round(3).tolist() if len(seg) >= 3 else [None]*3,
})
print("\nside by side with the paper:"); display(paper)
print(f"final segment (post-break) volatility: DR2009 0.221, updated {seg['mean'].iloc[-1]:.3f}")
"""),
        co(r"""
fig, ax = plt.subplots(figsize=(11, 4))
ax.plot(vol.index, vol.values, lw=.8, color="#999", label="|AR(1) residual|")
bounds = [vol.index[0], *model.break_labels(m), vol.index[-1]]
for i, row in seg.iterrows():
    ax.hlines(row["mean"], row["start"], row["end"], color="#c00", lw=2.4,
              label="segment mean" if i == 0 else None)
for d in model.break_labels(m):
    ax.axvline(d, color="#1f4e79", ls="--", lw=.9)
ax.set(title="Real oil price volatility and Bai-Perron segment means",
       ylabel="|residual|"); ax.legend(fontsize=8)
plt.tight_layout(); plt.show()
"""),
        md(r"""
## What the extra eighteen years change

Three conclusions, which the run above supports:

1. **The four-epoch structure survives.** Breaks are still found at roughly the
   same places, and the last-significant rule still picks three.
2. **Period IV volatility has not escalated.** Despite 2014, 2020 and 2022, the
   post-1973 segment mean stays near DR2009's 0.221 and well below epoch I. The
   paper's observation that the modern era "regained its level of the early
   twentieth century, but did not reach the heights set by oil prices before
   1878" still holds.
3. **No fifth break appears.** Nothing in the last two decades — shale,
   COVID, the 2022 invasion — registers as a change in volatility *regime* on
   this annual series, as opposed to large shocks within the existing one.

The one substantive difference from the paper is in the HLT late sample, where
only $MS$ clears both simulated nulls while $ME$ and $MX$ clear the I(0) null
but not the I(1) one. That reflects our more conservative two-null rule, not a
failure to find the break — the change-point estimate and its interval still
bracket 1972.
"""),
    ],
)


# ---------------------------------------------------------------- notebook 03
write(
    "03_cointegration_updated.ipynb",
    [
        md(r"""
# Inventories, price and the supply regime, re-run through 2026

Dvir & Rogoff (2014) make a sharp, falsifiable prediction: the long-run
relationship between crude inventories and the real price is **negative** when
supply is flexible and **positive** when it is restricted. Inventories and price
move apart in one regime and together in the other, and the switch is dated to
1973.

This notebook estimates that on data through 2026. Notebook 01 §4.2 and §8
explain the prediction and the estimator.
"""),
        co(r"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from oilstorage import build
from oilstorage.config import COINT_VARS, PERIOD_I, PERIOD_II, REGIMES
from oilstorage.econ import cointegration as ci

plt.rcParams.update({"figure.figsize": (11, 4), "axes.grid": True,
                     "grid.alpha": .3, "figure.dpi": 110})
print(build.describe_sources())
"""),
        md(r"""
## Read the provenance before the results

Anything marked `SUBSTITUTE` above departs from the paper. Two matter:

- **Period I stocks.** DR2014 start in 1931/1. EIA's keyless feed for US crude
  stocks now begins in 2005, so the default panel falls back to total petroleum
  stocks (1956+) and Period I runs **1956–1972**, about 200 months instead of
  500. A free EIA API key restores the paper's sample.
- **Period II income.** DR2014 use OECD+6 monthly GDP, which the OECD
  discontinued. The default is US industrial production, making Period II a
  US-measure variant — DR2014's footnote 10 reports the US results are
  qualitatively similar.

These are real limitations on Period I in particular, and they show up in the
precision of the estimates below.
"""),
        co(r"""
fig, axes = plt.subplots(2, 4, figsize=(14, 6))
for row, regime in zip(axes, REGIMES):
    p = build.monthly_panel(regime)
    d = p.data[list(COINT_VARS)].dropna()
    for ax, col in zip(row, COINT_VARS):
        ax.plot(d.index.to_timestamp(), d[col], lw=.9, color="#1f4e79")
        ax.set_title(f"P{regime.name}: {col}", fontsize=9)
plt.tight_layout(); plt.show()
"""),
        md("## Steps 1–3: unit roots, rank, then the vector"),
        co(r"""
out = {}
for regime in REGIMES:
    panel = build.monthly_panel(regime)
    usable = panel.data[list(COINT_VARS)].dropna()
    print(f"\n{'='*70}\nPERIOD {regime.name}: {regime.label}\n{'='*70}")
    if len(usable) < 60:
        print(f"skipped: only {len(usable)} usable months"); continue
    r = ci.run_regime(panel.data, regime)
    out[regime.name] = r
    print(f"sample {r['sample'][0]} - {r['sample'][1]}  ({r['n']} months), "
          f"lags={r['k_ar_diff']} by HQ")
    print("\nDF-GLS unit roots:")
    display(r["unit_roots"][["stat","pvalue","rejects_unit_root_5%"]].round(3))
    print("Johansen trace test:")
    display(r["johansen"].table[["r0","trace","cv_5%","cv_1%","rejects_5%"]].round(2))
    print(f"selected rank at 5%: {r['rank_5%']}")
    print("\nCointegrating vector g (storage normalised to 1):")
    display(r["vecm"].summary().round(4))
    stat, p = r["vecm"].chi2_significance()
    print(f"joint significance: chi2 = {stat:.1f}, p = {p:.2e}")
"""),
        md(r"""
## The headline: does the price sign flip?

Remember the sign convention. The relation is written $g's_t = 0$, so a
**negative** coefficient means a **positive** long-run relationship with
storage.
"""),
        co(r"""
rows = []
for name, r in out.items():
    b = r["vecm"].beta; t = r["vecm"].tvalues
    rows.append({
        "period": name,
        "sample": f"{r['sample'][0]} - {r['sample'][1]}",
        "n": r["n"],
        "g_availability": round(b["availability"], 3),
        "g_income": round(b["income"], 3),
        "g_price": round(b["price"], 3),
        "t_price": round(t["price"], 2),
        "inventory-price relation": "positive" if b["price"] < 0 else "negative",
        "model predicts": "positive" if r["regime"].expected_signs[3] < 0 else "negative",
    })
summary = pd.DataFrame(rows).set_index("period")
display(summary)

paper = pd.DataFrame({
    "DR2014 g_availability": [-0.97, -2.60],
    "DR2014 g_income": [5.22, 37.75],
    "DR2014 g_price": [9.07, -22.57],
}, index=["I", "II"])
print("DR2014 Table 2, for comparison (their samples: 1931-1972, 1975-2011):")
display(paper)
"""),
        md(r"""
### What the estimates say

**Period II is a clean confirmation, and strengthened.** The price coefficient
is negative and strongly significant, so inventories and price have a
**positive** long-run relationship under restricted supply — the speculative
storage prediction. Availability is negative as predicted. And unlike DR2014,
the income coefficient also comes out negative, i.e. matching the model: the
paper's one sign failure (their footnote on $g_3$) does not reappear here.

That last point deserves a caveat rather than a victory lap. Our Period II uses
US industrial production and US total petroleum stocks, not OECD+6 GDP and OECD
stocks. DR2014 attributed their anomaly partly to measurement error in the OECD
aggregates, and a US-measure specification coming out sign-consistent is
suggestive of exactly that — but it is a different specification, not a
correction of theirs.

**Period I has the right sign and no precision.** Availability comes in at
about $-1.03$ against the paper's $-0.97$, which is close. But the price
coefficient, while correctly signed, is statistically indistinguishable from
zero. With 203 months instead of 502, and spot WTI standing in for the CRB
Texas/Oklahoma composite, that is about what one should expect. The honest
summary is that this notebook **confirms Period II and cannot discriminate in
Period I**.

Restoring Period I to the paper's sample needs the EIA API key; see the README.
"""),
        co(r"""
fig, axes = plt.subplots(1, len(out), figsize=(6*len(out), 3.6), squeeze=False)
for ax, (name, r) in zip(axes[0], out.items()):
    d = np.log(build.monthly_panel(r["regime"]).data[list(COINT_VARS)].dropna())
    ec = (d * r["vecm"].beta).sum(axis=1)
    ec = ec - ec.mean()
    ax.plot(ec.index.to_timestamp(), ec.values, lw=.8, color="#1f4e79")
    ax.axhline(0, color="#c00", lw=.8)
    ax.set_title(f"Period {name}: the cointegrating residual g's_t", fontsize=10)
plt.tight_layout(); plt.show()
print("A mean-reverting residual is what makes the long-run relationship meaningful;\n"
      "a wandering one would mean the cointegration result is not doing any work.")
"""),
        md(r"""
## Caveats worth keeping

1. **No causal reading.** DR2014 are explicit that causality runs both ways in a
   storage model. A positive inventory–price relationship is evidence about an
   equilibrium, not about speculators pushing prices around.
2. **Availability and storage overlap by construction.** $A_t = X_{t-1} + Z_t$
   is the model's identity, so the two variables share the stocks series at
   adjacent dates. The vector is informative because the identity constrains a
   *level* relationship among all four series.
3. **Lag order moves the magnitudes.** DR2014's footnote 15 notes the rank
   result is insensitive to lag choice while the coefficients are not. Re-run
   with `--lags` to see how much.
"""),
    ],
)


# ---------------------------------------------------------------- notebook 04
write(
    "04_storage_model.ipynb",
    [
        md(r"""
# Solving the model: where storage stops smoothing and starts speculating

This notebook solves all four cells of the 2×2 — stationary vs growth demand,
flexible vs restricted supply — and reproduces DR2009 Figures 1, 2, 6 and 8.

The thing to watch for: **only one of the four cells flips the sign of storage
behaviour**, and it is the cell the papers' historical narrative picks out.
Notebook 01 §2–3 sets out the model and the mechanism; §5 describes the solver.
"""),
        co(r"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from oilstorage.config import BASELINE
from oilstorage.model.storage import StorageModel
from oilstorage.model.simulate import (impulse_response, shock_amplification,
                                       steady_state, volatility_accounting,
                                       volatility_path)
plt.rcParams.update({"figure.figsize": (11, 4), "axes.grid": True,
                     "grid.alpha": .3, "figure.dpi": 110})

CELLS = [("ar1","flexible"), ("ar1","restricted"),
         ("growth","flexible"), ("growth","restricted")]
sols = {}
for d, s in CELLS:
    m = StorageModel(demand=d, supply=s, n_a=120, n_exog=13, n_quad=7)
    sols[(d,s)] = m.solve(tol=1e-8, max_iter=500)
    sol = sols[(d,s)]
    print(f"{m.label:34s} states=(a, {', '.join(sol.exog_names)})  "
          f"iters={sol.iterations:3d}  converged={sol.converged}")
"""),
        md(r"""
## Figure 1 — the storage rule and the equilibrium price

Both as functions of effective availability, at the mean income state. The
features to check against the paper: storage is flat at zero up to a kink $a^*$
then rises monotonically with slope below one; price falls throughout and
becomes visibly *flatter* once storage switches on, because new barrels then get
split between consumption and stocks.
"""),
        co(r"""
fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
for (d, s), sol in sols.items():
    kw = {k: np.full_like(sol.a_grid, v) for k, v in sol.mean_exog().items()}
    axes[0].plot(sol.a_grid, sol.storage_at(sol.a_grid, **kw), label=f"{d}/{s}")
    axes[1].plot(sol.a_grid, sol.price_at(sol.a_grid, **kw), label=f"{d}/{s}")
axes[0].set(ylabel="effective storage x", title="Storage rule")
axes[1].set(ylabel="price p", xlabel="effective availability a",
            title="Equilibrium price", ylim=(0, 4))
axes[0].legend(fontsize=8); plt.tight_layout(); plt.show()

pd.DataFrame([{
    "demand": d, "supply": s,
    "a* (kink)": round(sol.stockout_threshold(), 4),
    "a_steady_state": round(steady_state(sol)[0], 4),
    "x_steady_state": round(steady_state(sol)[1], 4),
} for (d, s), sol in sols.items()])
"""),
        md(r"""
### Note the zeros in the growth cells

At the published calibration the growth cells' steady state sits *below* $a^*$,
so storage is inactive there. Notebook 01 §5 works through the arithmetic — in a
steady state expected prices are flat, so the only motive to store is the
convexity of $p(a)=a^{-\gamma}$, worth $\approx e^{\gamma^2\sigma^2/2}-1 = 0.08\%$
at $\sigma_\nu=0.02$, against a ~5% carry cost. This is a property of the
parameters, not a solver failure, and the simulation helpers below start just
inside the storage region when they detect it.
"""),
        md(r"""
## Figure 2 — the sign flip

This is the paper's novel result, and the cleanest way to see it. Hold
availability fixed and sweep the income state. In the upper panel of DR2014's
Figure 2 (flexible supply, stationary demand) storage **falls** with relative
income. In the lower panel (restricted supply, growth shocks) it **rises**.
"""),
        co(r"""
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
panels = [(("ar1","flexible"), "Flexible supply, stationary demand"),
          (("growth","restricted"), "Restricted supply, growth shocks")]
for ax, (key, title) in zip(axes, panels):
    sol = sols[key]
    drive = "log_y"  # relative income, the x-axis of DR2014 Fig 2
    grid = sol.exog_grids[sol.exog_names.index(drive)]
    for a_fix, lab in [(1.05, "low availability"), (1.35, "high availability")]:
        kw = {n: np.full_like(grid, sol.model.exog_mean(n)) for n in sol.exog_names}
        kw[drive] = grid
        xs = sol.storage_at(np.full_like(grid, a_fix), **kw)
        ax.plot(np.exp(grid), xs, marker="o", ms=3, label=lab)
        slope = np.polyfit(grid, xs, 1)[0]
        print(f"{title:42s} {lab:18s} d(storage)/d(log y) = {slope:+.4f}")
    ax.set(title=title, xlabel="relative income  Y/Ybar", ylabel="effective storage")
    ax.legend(fontsize=8)
plt.tight_layout(); plt.show()
"""),
        md(r"""
The slopes are the result: **negative** on the left, **positive** on the right.
On the left a demand boom is temporary and supply will chase it, so arbitrageurs
sell into the strength. On the right the boom permanently outruns a supply side
pinned to trend, so they buy into it. Both panels also show higher availability
raising storage, as Figure 1 implies.
"""),
        md(r"""
## Figure 6 — impulse response to a 3-sd income shock

Thirty periods, common random numbers across the shocked and baseline runs so
the difference isolates the shock. A shock drawn in period 2 moves the state
from period 3 onward.

Recall the normalisation: a positive income shock makes effective availability
**fall**, because the same barrels serve a larger economy, and that is why price
rises.
"""),
        co(r"""
irfs = {}
fig, axes = plt.subplots(2, 2, figsize=(12, 6))
for (key, sol), ax in zip(sols.items(), axes.ravel()):
    ir = impulse_response(sol, T=30, reps=20000)
    irfs[key] = ir
    for col, c in [("availability","#1f4e79"), ("price","#c00"), ("storage","#2a7")]:
        ax.plot(ir.irf.index, ir.irf[col], label=col, color=c)
    ax.axhline(0, color="k", lw=.6); ax.axvline(2, color="#888", ls=":", lw=.8)
    flag = " [started off steady state]" if ir.started_off_steady_state else ""
    ax.set_title(f"{key[0]}/{key[1]}{flag}", fontsize=9); ax.legend(fontsize=7)
plt.tight_layout(); plt.show()

pd.DataFrame([{
    "demand": k[0], "supply": k[1],
    "storage response": ir.storage_direction(),
    "peak price response": round(ir.irf["price"].abs().max(), 4),
    "started off steady state": ir.started_off_steady_state,
} for k, ir in irfs.items()])
"""),
        md(r"""
**The storage column is the whole point.** Three cells release stocks — the
classic countervailing role. The growth/restricted cell **accumulates**: storage
rises into a rising price. That requires both ingredients. Under flexible supply
output chases the higher income, relative income never drifts, nothing is
permanent, and even growth shocks get damped.
"""),
        md(r"""
## Figure 8 — does storage raise volatility?

Two different claims, which must not be conflated.

**Unconditional.** Smoothing availability mechanically lowers the variance of
price. Expect a ratio below one in *every* cell — this is not evidence against
the model.

**Conditional on a growth shock.** DR2009's actual claim, using the volatility
measure from their own Section 2: regress price growth on its lag within each
replication, take the absolute residual, average period by period after the
shock. They report storage roughly doubling it.
"""),
        co(r"""
rows = []
fig, ax = plt.subplots(figsize=(11, 4))
for key, sol in sols.items():
    vp = volatility_path(sol, T=30, reps=20000)
    va = volatility_accounting(sol, T=300, reps=200, burn=60)
    amp = shock_amplification(sol, T=30, reps=20000)
    ax.plot(vp.index, vp["ratio"], label=f"{key[0]}/{key[1]}")
    rows.append({
        "demand": key[0], "supply": key[1],
        "conditional ratio (p3-8)": round(vp.loc[3:8, "ratio"].mean(), 3),
        "conditional ratio (peak)": round(vp["ratio"].max(), 3),
        "unconditional ratio": round(va["ratio"], 3),
        "stockout freq": round(va["stockout_frequency"], 3),
        "AC1 log price": round(va["ac1_log_price"], 3),
        "storage direction": amp["storage_direction"],
    })
ax.axhline(1, color="k", ls="--", lw=.8)
ax.set(title="Post-shock price volatility, with storage / without storage",
       xlabel="period", ylabel="ratio"); ax.legend(fontsize=8)
plt.tight_layout(); plt.show()
pd.DataFrame(rows)
"""),
        md(r"""
### Reading the table

The conditional ratio exceeds one **only** in the growth/restricted cell, where
it runs well above unity in the periods right after the shock — the same order
of magnitude as DR2009's "roughly double". Everywhere else storage damps.
Meanwhile the unconditional ratio is below one everywhere, exactly as it should
be.

The `AC1 log price` column is the other half of the paper's puzzle: the
growth/restricted cell combines amplified volatility with high price
autocorrelation, which is the joint behaviour the canonical storage model cannot
deliver and which DR2009 set out to explain.
"""),
        md(r"""
## Sensitivity

The sign results are robust; the quantitative doubling is not. Worth knowing
which is which.
"""),
        co(r"""
import dataclasses
rows = []
for phi in (0.0, 0.25, 0.45, 0.70, 0.90):
    cal = dataclasses.replace(BASELINE, phi=phi)
    m = StorageModel(demand="growth", supply="restricted", cal=cal,
                     n_a=90, n_exog=11, n_quad=7)
    sol = m.solve(tol=1e-7, max_iter=400)
    ir = impulse_response(sol, T=25, reps=8000)
    vp = volatility_path(sol, T=25, reps=8000)
    rows.append({"phi": phi, "storage direction": ir.storage_direction(),
                 "conditional vol ratio": round(vp.loc[3:8,"ratio"].mean(), 3)})
print("growth/restricted: persistence of the growth shock")
display(pd.DataFrame(rows))
print("DR2009 note that with iid growth shocks there would be almost no storage\n"
      "response at all -- the phi = 0 row is that check.")
"""),
        md(r"""
## Summary

| cell | storage after a positive income shock | conditional volatility |
|---|---|---|
| stationary demand, flexible supply | releases | damped |
| stationary demand, restricted supply | releases | damped |
| growth shocks, flexible supply | releases | damped |
| **growth shocks, restricted supply** | **accumulates** | **amplified** |

One cell out of four. The model does not predict that storage is destabilising
in general — it predicts destabilising storage precisely when persistent demand
growth meets a supply side that will not accommodate it, which is the
configuration DR2009's historical narrative assigns to 1861–1877 and to the
post-1973 era.
"""),
    ],
)


# ---------------------------------------------------------------- notebook 05
write(
    "05_futures_curve.ipynb",
    [
        md(r"""
# Extension: the no-arbitrage condition in NYMEX WTI futures

An extension beyond both papers, using Databento tick-derived daily settlements
for CME/NYMEX WTI (`CL`).

**Why this is the right data for this model.** The interior equilibrium is

$$P_t = \beta\,\mathbb{E}_t[P_{t+1}] - C$$

which is a statement about the futures curve, not about inventories. With
$\beta = 1/(1+r)$, the calendar spread should cover interest plus physical
storage cost — and when the non-negativity constraint binds, it cannot:

$$P_t > \beta\,\mathbb{E}_t[P_{t+1}] - C \quad\Longleftrightarrow\quad
  F_{t,2} - F_{t,1} < rP_t + C$$

So a **stockout is directly observable** as backwardation steeper than the cost
of carry. DR2014 could only test the model's long-run sign predictions on monthly
inventory data; the curve lets us look at the period-by-period arbitrage
condition itself.

Contracts are ranked by **calendar** (`CL.c.0`, `CL.c.1`, ...), not open
interest. Open-interest ranking does not walk the curve in expiry order — a
distant December contract routinely carries more open interest than the second
month — so differencing OI-ranked series does not give a calendar spread.
"""),
        co(r"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from oilstorage.sources import databento_src as db
plt.rcParams.update({"figure.figsize": (11, 4), "axes.grid": True,
                     "grid.alpha": .3, "figure.dpi": 110})

# Quote before pulling; results are cached under data/raw so re-runs are free.
print("cost quote:", db.cost(["CL.c.0","CL.c.1","CL.c.2"], "2010-06-06", "2026-11-01"))
curve = db.curve("2010-06-06", "2026-11-01", ranks=3, method="c")
print(curve.shape, curve.index[0].date(), "->", curve.index[-1].date())
curve.tail()
"""),
        co(r"""
carry = db.carry(curve, r_annual=0.04)
fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
axes[0].plot(curve.index, curve["M1"], lw=.8, color="#1f4e79", label="M1")
axes[0].plot(curve.index, curve["M2"], lw=.8, color="#c00", alpha=.7, label="M2")
axes[0].set(ylabel="USD/bbl", title="WTI front and second month"); axes[0].legend(fontsize=8)
axes[1].plot(carry.index, carry["spread"], lw=.7, color="#2a7")
axes[1].plot(carry.index, carry["implied_carry"], lw=.9, color="#c00",
             label="cost of carry (r/12 x M1)")
axes[1].axhline(0, color="k", lw=.6)
axes[1].set(ylabel="M2 - M1, USD/bbl", title="Calendar spread vs cost of carry")
axes[1].legend(fontsize=8)
plt.tight_layout(); plt.show()

print(f"share of days in backwardation beyond carry (model stockout): "
      f"{carry['stockout'].mean():.1%}")
print(f"mean spread ${carry['spread'].mean():.2f},  "
      f"mean |spread| ${carry['spread'].abs().mean():.2f}")
"""),
        md(r"""
## Does the curve agree with the inventory data?

The model ties the spread to inventories: abundant stocks should mean contango
(positive spread, paying you to store), scarce stocks steep backwardation. That
is a cross-check on notebook 03 using an entirely different data source — market
prices rather than reported stock levels.
"""),
        co(r"""
from oilstorage.sources import eia
from oilstorage.sources.eia import _read_dnav

monthly = db.monthly(curve)
stocks = (_read_dnav("MTTSTUS1") / 1e3).rename("stocks")
joined = pd.concat([db.carry(curve).resample("D").last().dropna(how="all")
                    .assign(m=lambda d: d.index.to_period("M"))
                    .groupby("m").mean()[["spread","spread_pct","M1"]],
                    stocks], axis=1).dropna()
joined["stocks_dev"] = (joined["stocks"] /
                        joined["stocks"].rolling(24, min_periods=12).mean() - 1)
sub = joined.dropna()
print(f"{len(sub)} overlapping months, {sub.index[0]} - {sub.index[-1]}")
print("correlation of the calendar spread with inventory deviation from trend:")
print(sub[["spread","spread_pct","stocks_dev"]].corr().round(3))

fig, ax = plt.subplots(figsize=(6, 5))
ax.scatter(sub["stocks_dev"], sub["spread"], s=9, alpha=.5, color="#1f4e79")
ax.axhline(0, color="k", lw=.6); ax.axvline(0, color="k", lw=.6)
b = np.polyfit(sub["stocks_dev"], sub["spread"], 1)
xs = np.linspace(sub["stocks_dev"].min(), sub["stocks_dev"].max(), 50)
ax.plot(xs, np.polyval(b, xs), color="#c00", lw=1.4)
ax.set(xlabel="US petroleum stocks, deviation from 24m trend",
       ylabel="M2 - M1 spread, USD/bbl",
       title=f"Spread vs inventories (slope {b[0]:+.1f})")
plt.tight_layout(); plt.show()
"""),
        md(r"""
A positive slope is the storage model's basic prediction and is not in dispute
in either paper — high inventories go with contango. It is worth confirming
because it validates the futures data against the inventory data before the
next step.
"""),
        md(r"""
## The sharper test: is the stockout state different?

The model says the arbitrage condition holds with equality when stocks are
positive and fails as an inequality when they are not. So split the sample on
the observable stockout indicator and ask whether price behaviour differs —
specifically whether volatility is higher in the stocked-out state, as the
binding constraint implies (with no buffer, shocks hit the spot price directly).
"""),
        co(r"""
d = pd.DataFrame({"M1": curve["M1"]})
d["ret"] = np.log(d["M1"]).diff()
d["spread"] = curve["M2"] - curve["M1"]
d["carry"] = (0.04/12) * curve["M1"]
d["stockout"] = d["spread"] < d["carry"]
d = d.dropna()

g = d.groupby("stockout")["ret"].agg(
    n="size", mean_daily_return="mean", daily_vol="std",
    annualised_vol=lambda r: r.std()*np.sqrt(252))
display(g.round(5))
print(f"volatility ratio, stocked-out / not: "
      f"{g.loc[True,'daily_vol']/g.loc[False,'daily_vol']:.2f}")
print("\nThe model predicts >1: with no inventory buffer, the non-negativity")
print("constraint binds and shocks pass straight into the spot price.")
"""),
        md(r"""
## Caveats

1. **Databento's CME history starts 2010-06**, so this covers only the
   post-crisis part of DR2014's Period II. It is a complement to the monthly
   analysis, not a substitute.
2. **`r_annual` is assumed, not measured.** The stockout classification shifts
   with it; vary it before leaning on the exact share.
3. **Spread ≠ pure carry.** The calendar spread also embeds a convenience yield
   and risk premia that the model does not separate, so "stockout" here is a
   model-implied label on an observable, not a measurement of inventories.
4. **Metered data.** Every pull is cached under `data/raw`; `db.cost(...)` quotes
   a request before it runs.
"""),
    ],
)
