"""Generate notebooks 02-04.

Notebook 05 (the futures curve) is maintained in place and is not regenerated
here.  Every claim in the markdown below was checked against a full run; see
``docs/replication-audit.md`` for the audit those numbers come from.
"""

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

BOOT = (
    "# Put the repo root on sys.path so `import oilstorage` works from notebooks/\n"
    "import pathlib, sys\n"
    "ROOT = next(p for p in [pathlib.Path.cwd(), *pathlib.Path.cwd().parents]\n"
    "            if (p / 'oilstorage').is_dir())\n"
    "if str(ROOT) not in sys.path:\n"
    "    sys.path.insert(0, str(ROOT))\n\n"
)


def write(name: str, cells: list) -> None:
    nb = nbf.v4.new_notebook()
    first = next(c for c in cells if c["cell_type"] == "code")
    first["source"] = BOOT + first["source"]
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
# Three Epochs of Oil: replication check, then the update to 2026

Dvir & Rogoff (2009) test for changes in the persistence and volatility of the
real oil price over 1861-2008. This notebook does two things in order:

1. **Checks the replication** on the paper's own window, beside its published
   numbers.
2. **Extends** to the present.

It also reports one result the paper does not: the persistence finding does not
survive a test that allows for the volatility breaks the same paper documents.
"""),
        co(r"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from oilstorage.config import DR2009_HLT_SAMPLES
from oilstorage.econ import baiperron, hlt
from oilstorage.sources import ei_review

plt.rcParams.update({"figure.figsize": (11, 4), "axes.grid": True,
                     "grid.alpha": .3, "figure.dpi": 110})

full07 = ei_review.real_annual(base_year=2007)["price_real"]   # 2007 dollars, as in the paper
p07 = full07.loc[1861:2008]                                    # the paper's window
full = ei_review.real_annual()
price = full["price_real"].dropna()
print(f"paper window: {p07.index.min()}-{p07.index.max()} ({len(p07)} years)")
print(f"updated:      {price.index.min()}-{price.index.max()} ({len(price)} years), "
      f"{full.attrs['base_year']} dollars; appended from FRED Brent: {full.attrs['extended_years']}")
"""),
        md(r"""
## Part A - does the replication match the paper?

### Table 1

The nominal series is the Energy Institute (formerly BP) splice the paper uses,
deflated by US CPI. Growth rates are **log differences**: the paper does not say
so, but its numbers match log differences to three decimals and percent changes
not at all.
"""),
        co(r"""
paper_t1 = pd.DataFrame(
    {"price_mean": [50.9, 17.2, 44.3], "price_sd": [25.3, 5.1, 22.3],
     "abs_growth_mean": [0.390, 0.142, 0.215], "abs_growth_sd": [0.275, 0.137, 0.227]},
    index=["1861-1877", "1878-1972", "1973-2008"])
epochs = [("1861-1877", 1861, 1877), ("1878-1972", 1878, 1972), ("1973-2008", 1973, 2008)]
ours = baiperron.epoch_table(p07, epochs)[paper_t1.columns]
pd.concat({"paper": paper_t1, "ours": ours.round(3)}, axis=1)
"""),
        md(r"""
### Table 3 - breaks in volatility

Volatility is $|\hat u_t|$ from regressing log price growth on one lag; breaks
are searched in its mean by dynamic programming.

Four settings are needed to reproduce the table and none is stated in the paper:
log growth; **10% trimming** (the paper's first regime has 16 observations, and
a 15% trim would make a break at 1878 infeasible); break dates reported as the
**last year of a regime**; and pooled-variance t-statistics.
"""),
        co(r"""
vol07 = baiperron.volatility(p07)
m07 = baiperron.fit(vol07, max_breaks=5, reps=500)

tab = pd.DataFrame({"supF(k|0)": m07.sup_f, "cv 5%": m07.crit.loc[("supF(k|0)", .05)],
                    "supF(l+1|l)": m07.sequential, "cv 5% seq": m07.crit.loc[("supF(l+1|l)", .05)],
                    "BIC": m07.bic, "LWZ": m07.lwz}).dropna(how="all")
display(tab.round(2))
rules07 = {r: m07.select(rule=r) for r in ("sequential", "last_significant", "bic", "lwz")}
print("breaks selected:", rules07, "  (paper: sequential 1, BIC 3, LWZ 1)")

seg = m07.segment_means(3)
check = pd.DataFrame({
    "paper break": [1878, 1934, 1972, None], "ours break": m07.break_labels(3) + [None],
    "paper vol": [.381, .195, .061, .221], "ours vol": seg["mean"].round(3).tolist(),
    "paper t": [9.4, 9.1, 2.3, 8.2], "ours t": seg["t"].round(1).tolist()})
display(check)
print("supF(k|0):   paper 22.70 14.61 15.97 | ours", m07.sup_f.loc[[1,2,3]].round(2).tolist())
print("supF(l+1|l): paper  6.39 32.07  3.30 | ours", m07.sequential.loc[[2,3,4]].round(2).tolist())
"""),
        md(r"""
Table 3 reproduces, including the paper's discussion of it. The standard
sequential rule stops at **one** break because $\sup F(2|1)$ is insignificant,
while $\sup F(3|2)$ is overwhelming. That is the case Bai & Perron flag (2003,
pp. 15-16): when the first and last regimes resemble each other the sequential
rule loses power, and they recommend taking the count from the **last
significant** statistic, which gives three. BIC agrees.

### Table 2 - change in persistence
"""),
        co(r"""
paper_t2 = {"early": "MSR 125.52  MER 261.75  MXR 559.82  (break 1877)",
            "late":  "MS   35.60  ME  146.36  MX  320.61  (break 1972)"}
res07 = {}
for label, (start, stop, expected) in DR2009_HLT_SAMPLES.items():
    stop = stop or 2008
    r = hlt.run(p07.loc[start:stop], reps=1000, wild_reps=600)
    res07[label] = (r, expected, start, stop)
    focus = ("MSR", "MER", "MXR") if expected == "I(1)->I(0)" else ("MS", "ME", "MX")
    print(f"\n{start}-{stop}, {expected}.  paper: {paper_t2[label]}")
    print(f"ours: change-point {r.break_label(expected)} (first year of the new regime)")
    display(r.summary().loc[list(focus)].round(3))
"""),
        md(r"""
**What replicates.** On 1861-1965 all three statistics are within 7% of the
paper, and MS on 1881-2008 is within 2%. ME and MX on the late window are not
reproduced (41 and 91 against 146 and 321); they are set by a single split date,
and the paper's own two numbers are inconsistent with its stated formula, which
bounds ME within $\log N$ of $MX/2$.

**What does not survive.** Look at the `wild_p_I(1)` column. The `rejects`
column uses critical values simulated under *constant variance*, and on that
basis the early window rejects exactly as the paper says. But the ratio
statistic compares the scale of partial sums either side of a split, with
nothing to normalise each side by its own innovation variance - so a pure
variance break moves it with no change in persistence (Cavaliere & Taylor 2008).
The wild bootstrap holds persistence fixed while preserving the data's own
volatility pattern. Under it, a unit root throughout is **not rejected** in
either window.

That matters because Table 3 has just shown this series has large volatility
breaks, and because the test is run on the price *level*, where the innovation
standard deviation falls about seventeen-fold between 1861-1878 and 1935-1972.
"""),
        co(r"""
# Where does the statistic peak?  Persistence measured directly, by regime.
seq = hlt.k_sequence(p07.loc[1861:1965].to_numpy())
years = p07.loc[1861:1965].index
top = (1 / seq["K"]).sort_values(ascending=False).head(3)
print("early window: 1/K(tau) is largest at split years",
      [int(years[i]) for i in top.index], "- the 1934 VOLATILITY break, not 1877")

logp = np.log(p07)
rows = []
for a, b in [(1861, 1878), (1879, 1934), (1935, 1972), (1879, 1972), (1973, 2008)]:
    y = logp.loc[a:b].to_numpy()
    X = np.column_stack([np.ones(y.size - 1), y[:-1]])
    rows.append({"window": f"{a}-{b}", "n": y.size,
                 "AR(1) of log real price": round(float(np.linalg.lstsq(X, y[1:], rcond=None)[0][1]), 3)})
pd.DataFrame(rows).set_index("window")
"""),
        md(r"""
Direct estimates do not support the persistence narrative either. The first
epoch has the *lowest* AR(1) coefficient - its price swings 11, 107, 36, 75, 22,
50 within sixteen years, which is violent mean reversion rather than a random
walk - and 1879-1972 and 1973-2008 are indistinguishable. (Small samples bias
these downward, so read the comparison, not the levels.)

**So of the paper's two empirical legs, the volatility epochs are solid and the
persistence epochs are not.**

## Part B - the update to 2026
"""),
        co(r"""
t1 = baiperron.epoch_table(price)
display(t1.round(3))

vol = baiperron.volatility(price)
model = baiperron.fit(vol, max_breaks=5, reps=500)
rules = {r: model.select(rule=r) for r in ("sequential", "last_significant", "bic", "lwz")}
print("breaks selected:", rules)
k = rules["last_significant"]
for d, (lo, hi) in zip(model.break_labels(k), model.ci(k)):
    print(f"  break {d} (last year of old regime)   95% CI ({lo}, {hi})")
display(model.segment_means(k).round(4))
"""),
        co(r"""
fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
axes[0].plot(price.index, price.values, lw=1.1, color="#1f4e79")
axes[0].set(title=f"Real crude oil price, {full.attrs['base_year']} USD/bbl", ylabel="USD/bbl")
axes[1].plot(vol.index, vol.values, lw=.8, color="#999", label="|AR(1) residual|")
seg = model.segment_means(k)
for i, row in seg.iterrows():
    axes[1].hlines(row["mean"], row["start"], row["end"], color="#c00", lw=2.4,
                   label="regime mean" if i == 0 else None)
for ax in axes:
    for d in model.break_labels(k):
        ax.axvline(d + 0.5, color="#1f4e79", ls="--", lw=.9)
axes[1].set(title="Volatility and Bai-Perron regime means", ylabel="|residual|")
axes[1].legend(fontsize=8); plt.tight_layout(); plt.show()
"""),
        co(r"""
end = int(price.index.max())
for label, (start, stop, expected) in DR2009_HLT_SAMPLES.items():
    stop = stop or end
    r = hlt.run(price.loc[start:stop], reps=1000, wild_reps=600)
    focus = ("MSR", "MER", "MXR") if expected == "I(1)->I(0)" else ("MS", "ME", "MX")
    print(f"\n{start}-{stop}, {expected}: change-point {r.break_label(expected)}")
    display(r.summary().loc[list(focus), ["value", "rejects", "wild_p_I(0)", "wild_p_I(1)", "rejects_robust"]].round(3))
"""),
        md(r"""
## What eighteen more years change

1. **The volatility regimes are essentially unmoved.** Breaks at 1879, 1934 and
   1972 against the paper's 1878, 1934 and 1972; regime volatilities within a
   hundredth of the originals.
2. **The modern regime has not escalated.** Despite 2014, 2020 and 2022, mean
   volatility since 1973 is 0.23 against the paper's 0.22, still well below the
   pre-1879 level. No fifth break appears.
3. **The count no longer needs the tie-breaker.** On the longer sample
   $\sup F(2|1)$ edges past its critical value, so the standard sequential rule
   also selects three. It is a marginal call (10.9 against 10.5) and should not
   be leaned on.
4. **The persistence result is no stronger.** On 1881-2026 the statistics no
   longer clear even the constant-variance I(1) critical values, and the robust
   p-values are around 0.4-0.5.

Break *dates* remain much less certain than the existence of breaks - the
confidence intervals above span one to two decades.
"""),
    ],
)


# ---------------------------------------------------------------- notebook 03
write(
    "03_cointegration_updated.ipynb",
    [
        md(r"""
# Inventories, price and the supply regime: what the regression can and cannot show

Dvir & Rogoff (2014) report that storage, availability, income and the real
price are cointegrated, and that the long-run inventory-price relationship is
**negative** when supply is flexible (to 1972) and **positive** when it is
restricted (from 1975) - which they read as speculative storage.

This notebook estimates that on open data through 2026, and then asks what the
regression is actually identifying. The answer changes how the result should be
read, so the identity section below matters more than the coefficient tables.
"""),
        co(r"""
import warnings; warnings.filterwarnings("ignore")
import dataclasses
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from oilstorage import build
from oilstorage.config import COINT_VARS, PERIOD_I, PERIOD_II
from oilstorage.econ import cointegration as ci

plt.rcParams.update({"figure.figsize": (11, 4), "axes.grid": True,
                     "grid.alpha": .3, "figure.dpi": 110})
print(build.describe_sources())
"""),
        md(r"""
## Data caveats, before any result

Anything marked `SUBSTITUTE` departs from the paper.

- **Period I** starts in 1956, not 1931: EIA's keyless feed for US crude stocks
  now begins in 2005, so we use total petroleum stocks. About 200 months instead
  of 500.
- **Period II** uses US measures throughout - US production, US petroleum
  stocks, US industrial production - where the paper uses world production, OECD
  stocks and OECD+6 GDP. The paper says its US results are "qualitatively
  similar" and available on request; we can test that.

## The paper's specification

Unrestricted constant (the paper's critical values, 47.21 and 29.68, are that
case), twelve seasonal dummies, and the paper's lag length. The paper is
ambiguous between logs and levels, so both are shown.
"""),
        co(r"""
PAPER = {"I": dict(lags=1, trace=(64.16, 24.97), g=(-0.97, 5.22, 9.07)),
         "II": dict(lags=4, trace=(64.70, 34.00), g=(-2.60, 37.75, -22.57))}
WINDOWS = [("I  (1956-1972)", PERIOD_I, None),
           ("II (paper window, to 2011)", PERIOD_II, "2011-12"),
           ("II (through 2026)", PERIOD_II, None)]

panels, rows = {}, []
for label, regime, end in WINDOWS:
    d = build.monthly_panel(regime).data[list(COINT_VARS)].dropna()
    d = d.loc[:end] if end else d
    panels[label] = (d, regime)
    ref = PAPER[regime.name]
    reg = dataclasses.replace(regime, start=str(d.index[0]), end=str(d.index[-1]))
    for form, log in (("levels", False), ("logs", True)):
        out = ci.run_regime(d, reg, k_ar_diff=ref["lags"], log=log)
        b, t, j = out["vecm"].beta, out["vecm"].tvalues, out["johansen"].table
        rows.append({"window": label, "form": form, "n": len(d),
                     "trace r=0": round(j["trace"].iloc[0], 1), "5% cv": round(j["cv_5%"].iloc[0], 1),
                     "g_avail": round(b["availability"], 3), "g_income": round(b["income"], 3),
                     "g_price": round(b["price"], 3), "t_price": round(t["price"], 1)})
print("paper, Period I : trace 64.16; g = (1, -0.97, +5.22, +9.07)")
print("paper, Period II: trace 64.70; g = (1, -2.60, +37.75, -22.57)")
pd.DataFrame(rows).set_index(["window", "form"])
"""),
        md(r"""
Sign convention: the relation is $g's_t = 0$ with storage normalised to one, so
a **negative** coefficient means a **positive** long-run relationship with
storage.

## How robust is the price sign?

Every combination of logs or levels, restricted or unrestricted constant, and HQ
or the paper's lag length.
"""),
        co(r"""
def grid(d, regime, paper_lag):
    out = []
    for form, x in (("levels", d), ("logs", np.log(d))):
        for det in ("co", "ci"):
            hq = ci.select_lag(x, maxlags=12, deterministic=det)
            for lag in sorted({hq, paper_lag}):
                j = ci.johansen(x, k_ar_diff=lag)
                e = ci.vecm(x, k_ar_diff=lag, deterministic=det)
                out.append({"form": form, "constant": "unrestricted" if det == "co" else "restricted",
                            "lags": lag, "g_price": e.beta["price"], "t_price": e.tvalues["price"],
                            "cointegrated 5%": bool(j.table["rejects_5%"].iloc[0]),
                            "inventory-price": "positive" if e.beta["price"] < 0 else "negative"})
    return pd.DataFrame(out)

summary = []
for label, (d, regime) in panels.items():
    g = grid(d, regime, PAPER[regime.name]["lags"])
    tally = g["inventory-price"].value_counts()
    summary.append({"window": label, "specs": len(g), "positive": int(tally.get("positive", 0)),
                    "negative": int(tally.get("negative", 0)),
                    "cointegrated at 5%": f"{int(g['cointegrated 5%'].sum())}/{len(g)}",
                    "model predicts": "negative" if regime.name == "I" else "positive"})
pd.DataFrame(summary).set_index("window")
"""),
        md(r"""
Three different answers:

- **Period I.** Cointegrated in every specification; the price coefficient is
  small and insignificant everywhere, so its sign carries no information.
- **Period II on the paper's window.** With US measures there is **no
  cointegration at 5% in any specification**, and the price sign splits evenly.
  The paper's Period II result is not reproduced by the US data it describes as
  qualitatively similar.
- **Period II through 2026.** Cointegrated in every specification with a
  positive inventory-price relationship in all of them, $|t| \approx 5$. This is
  new-sample evidence, and it comes entirely from 2012 onward - the shale years.

Before reading the last row as support for speculative storage, look at what
the regression contains.

## The accounting identity inside the regression

Availability is *constructed* as last month's stocks plus this month's
production, and storage is this month's stocks. So

$$\text{availability}_t - \text{storage}_t \equiv \text{apparent use}_t$$

by identity. Two of the four variables differ by consumption. "Storage,
availability, income and price are cointegrated" is therefore the same statement
as "apparent use is cointegrated with income and price" - a long-run demand
function. No storage arbitrage is needed to produce it, and none is tested.
"""),
        co(r"""
rows = []
for label, (d, regime) in panels.items():
    lag = PAPER[regime.name]["lags"]
    idn = ci.identity_check(d, k_ar_diff=lag)
    est = ci.vecm(d, k_ar_diff=lag)          # four variables, in levels
    iv = idn["implied_vector"]
    rows.append({"window": label,
                 "use~income,price cointegrated": idn["use_cointegrated_5%"],
                 "trace": round(idn["trace_r0"], 1), "5% cv": round(idn["cv_5%"], 1),
                 "implied by identity": f"(1, -1, {iv[2]:+.2f}, {iv[3]:+.2f})",
                 "estimated (4 variables)": f"(1, {est.beta['availability']:.2f}, "
                                            f"{est.beta['income']:+.2f}, {est.beta['price']:+.2f})"})
display(pd.DataFrame(rows).set_index("window"))
print("DR2014 Table 2, Period I: (1, -0.97, +5.22, +9.07)")
"""),
        md(r"""
Use, income and price are cointegrated on their own in Period I and on the
paper's Period II window, but not through 2026. Note that the table compares our
1956-72 data with the paper's 1931-72 estimate, with different stock series and
units, so the closeness of the identity-implied vector to the published one is
not evidence. The like-for-like check is an LR test of the restriction
$eta = (1, -1, \cdot, \cdot)$ (`ci.identity_restriction_test`, run by
`scripts/run_cointegration.py`). It is rejected on our Period I window
(p < 0.001) and not rejected in either Period II window (p 0.22-0.81). The
paper's own Period I availability coefficient, $-0.97$ (s.e. 0.05), is the
identity's $-1$.

That re-reads the paper's results:

- With storage normalised to one, the identity pins $g_{avail}$ near $-1$ and
  makes $g_{income}$ and $g_{price}$ the income and price terms of the **use**
  relation.
- The paper could not explain its Period II income coefficient ($+37.75$) and
  left it to further research. It is what a demand function predicts: use rises
  with income.
- The paper reads its Period II price coefficient ($-22.57$) as speculative
  storage. It is what a downward-sloping demand curve predicts.
- The "sign flip" on price then says that use and the real price moved together
  in the regulated-price era and apart afterwards - a fact about the price
  regime, not about storage.

The model agrees with this reading. $P = ((A - X)/Y)^{-\gamma}$ holds exactly in
every supply regime, so holding availability and income fixed, storage and price
are tied by the demand curve alone. The next cell runs the paper's regression on
data simulated from the paper's model.
"""),
        co(r"""
from statsmodels.tsa.vector_ar.vecm import VECM
from oilstorage.config import BASELINE
from oilstorage.model.storage import StorageModel
from oilstorage.model.simulate import _paths, steady_state

def model_regression(demand, supply, T, reps, seed, **grid_kw):
    m = StorageModel(demand=demand, supply=supply, cal=BASELINE, **grid_kw)
    s = m.solve(tol=1e-7, max_iter=600)
    out = _paths(s, np.random.default_rng(seed).standard_normal((reps, T)) * m.shock_sd,
                 steady_state(s)[0])
    logY = (BASELINE.mu * np.arange(T)[None, :] + out["log_y"]) if demand == "ar1" \
        else np.cumsum(out["mu"], axis=1)
    Y = np.exp(logY); X = out["storage"] * Y; A = out["availability"] * Y; P = out["price"]
    exact = float(np.max(np.abs(X - (A - Y * P ** (-1 / BASELINE.gamma)))))
    betas = []
    for r in range(reps):
        try:
            betas.append(VECM(np.column_stack([X[r], A[r], Y[r], P[r]]), k_ar_diff=1,
                              coint_rank=1, deterministic="co").fit().beta[1:4, 0])
        except Exception:
            pass
    b = np.array(betas); med = np.median(b, axis=0)
    return {"regime": f"{demand} demand, {supply} supply",
            "max |X - (A - Y P^(-1/gamma))|": f"{exact:.0e}",
            "median g": f"(1, {med[0]:+.2f}, {med[1]:+.2f}, {med[2]:+.2f})",
            "share g_income > 0": round(float((b[:, 1] > 0).mean()), 2),
            "share g_price < 0": round(float((b[:, 2] < 0).mean()), 2)}

sim = pd.DataFrame([
    model_regression("ar1", "flexible", 120, 150, 1, n_a=120, n_exog=11, n_quad=7),
    model_regression("growth", "restricted", 100, 100, 2, n_a=150, n_exog=13, n_quad=7,
                     a_min=0.2, a_max=4.0, logy_span=1.0),
]).set_index("regime")
display(sim)
print("DR2014 predict: flexible -> g_income>0, g_price>0;  restricted -> g_income<0, g_price<0")
"""),
        md(r"""
On the model's own data the regime-dependent sign pattern the paper presents as
the model's prediction does not appear. Under restricted supply the regression
returns the bare identity, $(1, -1, 0, 0)$, with the income and price signs at
coin-flip rates; under flexible supply the price sign is a coin flip.

## What this notebook supports

1. The four series are cointegrated in Period I and, through 2026, in Period II.
   On the paper's own Period II window with US measures they are not.
2. That cointegration is largely an accounting identity plus a long-run use
   relation. It is not evidence about storage behaviour, and the signs of the
   income and price coefficients are the signs of a demand function.
3. Testing the regime prediction needs a relation the identity cannot enter.
   The futures spread against inventories is one: both legs are prices, and
   neither is built from the other variable. `scripts/run_spread_inventory.py`
   does that, following Bouchouev.

As in the paper, nothing here is causal.
"""),
    ],
)


# ---------------------------------------------------------------- notebook 04
write(
    "04_storage_model.ipynb",
    [
        md(r"""
# Solving the model: where storage stops smoothing and starts amplifying

Two parts, because the two papers use different parameters.

- **Part A** reproduces DR2009's Section 5 - Figures 3, 6 and 8 - at the
  calibration those figures are actually drawn with, beside values read off the
  paper. This is the check that the solver is right.
- **Part B** runs the 2x2 at DR2014's footnote-8 calibration: stationary or
  growth-shock demand, crossed with flexible or restricted supply.

Every experiment starts at the deterministic steady state, as the paper's do.
"""),
        co(r"""
import warnings; warnings.filterwarnings("ignore")
import dataclasses
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from oilstorage.config import BASELINE, DR2009_FIGURES, DR2009_SHOCK
from oilstorage.model.storage import StorageModel
from oilstorage.model.simulate import (_no_storage_path, _paths, impulse_response,
                                       steady_state, volatility_path)
plt.rcParams.update({"figure.figsize": (11, 4), "axes.grid": True,
                     "grid.alpha": .3, "figure.dpi": 110})
print("DR2014 footnote 8 :", BASELINE)
print("DR2009 figures    :", DR2009_FIGURES)
"""),
        md(r"""
## Part A - the solver against the paper's figures

### A note on DR2009's stated parameters

DR2009's footnote 28 gives demand elasticity $-0.2$, persistence $0.5$ and shock
standard deviation $0.01$. Its figures say otherwise on three counts:

- every price is consistent with elasticity $-0.5$: the baseline price in
  Figure 6b, $0.615$, is $1.275^{-2}$, and the stockout price at $a=0.5$ is
  $4 = 0.5^{-2}$;
- production converges to $1.103$ after the shock, which needs persistence
  $0.45$; $0.5$ would give $1.086$;
- the "three standard deviation" shock moves availability from $1.275$ to
  $1.165$, a growth-rate shock of $0.09$ - nine standard deviations at $0.01$.

`config.DR2009_FIGURES` holds the values the figures imply.

### Figure 3 - the storage rule
"""),
        co(r"""
rule = StorageModel(demand="ar1", supply="restricted", cal=BASELINE,
                    n_a=160, n_exog=13, n_quad=7).solve(tol=1e-8, max_iter=600)
kw = {k: np.full_like(rule.a_grid, v) for k, v in rule.mean_exog().items()}
one = {k: np.array([v]) for k, v in rule.mean_exog().items()}
fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
axes[0].plot(rule.a_grid, rule.storage_at(rule.a_grid, **kw), color="#2a7")
axes[1].plot(rule.a_grid, rule.price_at(rule.a_grid, **kw), color="#2a7")
axes[0].set(title="Storage rule", ylabel="effective storage", xlim=(0.5, 1.5), ylim=(0, 0.5))
axes[1].set(title="Equilibrium price", xlabel="effective availability", ylabel="price", ylim=(0.5, 4.5))
plt.tight_layout(); plt.show()
pd.DataFrame({"paper (read off Fig. 3)": ["~1.00", "~0.38", "~0.80", "4.0"],
              "ours": [f"{rule.stockout_threshold():.3f}",
                       f"{rule.storage_at(np.array([1.5]), **one)[0]:.3f}",
                       f"{rule.price_at(np.array([1.5]), **one)[0]:.3f}",
                       f"{rule.price_at(np.array([0.5]), **one)[0]:.2f}"]},
             index=["kink a*", "storage at a=1.5", "price at a=1.5", "price at a=0.5"])
"""),
        md(r"""
### Figure 6 - a growth shock under restricted supply

The paper starts at $a = 1$ with zero storage, lets the system move to its
steady state ($a = 1.275$, also with essentially zero storage), and applies the
shock. Storage then turns **positive from zero**: the price is expected to keep
rising as effective supply falls toward its new, permanently lower level, so
buying into the rise pays.
"""),
        co(r"""
PAPER6 = {"availability": [1.0, 1.165, 1.135, 1.11, 1.095], "storage": [0.0, .021, .013, .0065, .0034],
          "price": [1.0, .755, .79, .82, .84], "production": [1.30, 1.19, 1.142, 1.12, 1.11]}
sols = {}
rows = []
for phi in (0.45, 0.50):
    m = StorageModel(demand="growth", supply="restricted", cal=dataclasses.replace(DR2009_FIGURES, phi=phi),
                     n_a=120, n_exog=15, n_quad=7, a_min=0.5, a_max=2.2, exog_span=9.5, logy_span=0.5)
    sols[phi] = m.solve(tol=1e-8, max_iter=600)
    det = np.zeros((1, 8)); det[0, 0] = DR2009_SHOCK
    path = _paths(sols[phi], det, 1.0)
    for key in PAPER6:
        rows.append({"series": key, "source": f"ours, persistence {phi}",
                     **{f"t={i+1}": round(float(v), 4) for i, v in enumerate(path[key][0, :5])}})
for key, vals in PAPER6.items():
    rows.append({"series": key, "source": "paper (read off Fig. 6)",
                 **{f"t={i+1}": v for i, v in enumerate(vals)}})
a_ss, x_ss = steady_state(sols[0.45])
print(f"steady state: a = {a_ss:.4f}, storage = {x_ss:.4f}  (paper: 1.275, ~0);  "
      f"baseline price {a_ss**-2:.3f}  (paper: 0.615)")
pd.DataFrame(rows).set_index(["series", "source"]).sort_index()
"""),
        md(r"""
Availability, price and production match to two or three decimals. The storage
spike has the right sign, timing and order of magnitude; the paper's
$0.021, 0.013, 0.0065$ sits between what persistence $0.45$ and $0.5$ produce,
so no single value reproduces every panel.

### Figure 8 - does storage raise volatility?

The paper's measure: within each simulated path regress price growth on its lag
and take the absolute residual, then average across paths period by period. It
reports that storage roughly doubles this after a growth shock.

That measure mixes two things. Without storage the post-shock path is exactly
geometric, so an AR(1) fits it and the residual is pure noise. Storage bends the
path away from that form, and the misfit registers as "volatility" although it
is perfectly predictable. So the table also shows the cross-sectional standard
deviation of price growth - the dispersion an agent actually faces.
"""),
        co(r"""
vp = volatility_path(sols[0.45], T=30, reps=20000, shock=DR2009_SHOCK)
show = vp.loc[3:9, ["with_storage", "no_storage", "ratio", "sd_with", "sd_no", "sd_ratio"]]
display(show.round(4))
print("paper, 'periods out' 1-4:  with .0271 .0211 .0178 .0160 | none .0123 .0154 .0158 .0158 | ratio 2.20 1.37 1.13 1.01")
print(f"ours: peak residual-measure ratio {vp['ratio'].max():.2f}, peak dispersion ratio {vp['sd_ratio'].max():.2f}; "
      f"off-grid share {vp.attrs['off_grid_share']:.4f}")

fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
axes[0].plot(vp.index[2:12], vp["with_storage"].iloc[2:12], label="storage allowed", color="#1f4e79")
axes[0].plot(vp.index[2:12], vp["no_storage"].iloc[2:12], "--", label="no storage", color="#2a7")
axes[0].set(title="DR2009's measure: mean |AR(1) residual|", xlabel="period"); axes[0].legend(fontsize=8)
axes[1].plot(vp.index[2:12], vp["ratio"].iloc[2:12], label="residual measure", color="#c00")
axes[1].plot(vp.index[2:12], vp["sd_ratio"].iloc[2:12], label="true dispersion", color="#555")
axes[1].axhline(1, color="k", lw=.6, ls=":")
axes[1].set(title="Ratio, storage / no storage", xlabel="period"); axes[1].legend(fontsize=8)
plt.tight_layout(); plt.show()
"""),
        md(r"""
The shape and level of Figure 8 reproduce: the no-storage curve starts below its
long-run level and rises to it, the storage curve starts high and decays within
about four periods. The peak ratio is about 1.8 against the paper's 2.2.

But genuine dispersion rises far less: by about 1.4 in the period the shock
lands - where the paper's measure is not yet defined, since it needs two lags -
and by 1.05-1.25 over the periods that follow, where the paper's measure shows
1.4-1.8. A large part of the "doubling" is the AR(1) regression failing to fit a
transition path that storage has bent, not additional risk. Storage does amplify
here - the direction is right - but by tens of percent, not by a factor of two.

## Part B - the 2x2 at DR2014's calibration
"""),
        co(r"""
CELLS = [("ar1", "flexible"), ("ar1", "restricted"), ("growth", "flexible"), ("growth", "restricted")]
cells, rows = {}, []
for d, s in CELLS:
    kw = dict(n_a=120, n_exog=15, n_quad=7)
    if d == "growth":
        kw["exog_span"] = 5.0
        if s == "restricted":
            kw["logy_span"] = 0.6
    sol = StorageModel(demand=d, supply=s, cal=BASELINE, **kw).solve(tol=1e-8, max_iter=600)
    cells[(d, s)] = sol
    a_ss, x_ss = steady_state(sol)
    ir = impulse_response(sol, T=30, reps=20000, shock_period=1)
    v = volatility_path(sol, T=30, reps=20000)
    rng = np.random.default_rng(11)
    lp = np.log(_paths(sol, rng.standard_normal((4000, 40)) * sol.model.shock_sd, a_ss)["price"])
    lp = lp - lp.mean(axis=1, keepdims=True); den = (lp ** 2).sum(axis=1)
    rows.append({"demand": d, "supply": s, "states": "a, " + ", ".join(sol.exog_names),
                 "steady-state storage": round(x_ss, 4), "kink a*": round(sol.stockout_threshold(), 3),
                 "storage after +3sd shock": ir.storage_direction(),
                 "residual ratio p3-6": round(float(v.loc[3:6, "ratio"].mean()), 2),
                 "dispersion ratio p3-6": round(float(v.loc[3:6, "sd_ratio"].mean()), 2),
                 "AR(1) log price": round(float(np.mean((lp[:, 1:] * lp[:, :-1]).sum(axis=1)[den > 0] / den[den > 0])), 2)})
    cells[(d, s, "irf")] = ir
pd.DataFrame(rows).set_index(["demand", "supply"])
"""),
        md(r"""
**One cell out of four.** Only growth shocks under restricted supply have
storage rising after the shock and both volatility ratios above one, and that
cell also has by far the most persistent price. That joint signature - high
persistence with amplified volatility - is what the canonical storage model
cannot deliver and what DR2009 set out to explain.

The size at these parameters is modest: about 1.2 on the paper's measure and 1.1
in true dispersion.

Why only that cell: a growth shock raises the *level* of income permanently;
restricted supply tracks the deterministic trend and does not follow; so relative
income $y = Y/\bar Y$ jumps and never returns, effective supply $\tilde Z/y$ is
permanently lower, and the price permanently higher. Under flexible supply
output chases income, $y$ never drifts, nothing is permanent, and even growth
shocks are damped. That is why relative income is a state variable in exactly
this cell and no other.

Several steady states have zero storage. That is not a defect: the paper's own
simulations start there (its Figures 5c and 6c begin at zero), and as Part A
shows the mechanism works from a stockout.
"""),
        co(r"""
fig, axes = plt.subplots(2, 2, figsize=(12, 6))
for (d, s), ax in zip(CELLS, axes.ravel()):
    ir = cells[(d, s, "irf")]
    for col, c in [("availability", "#1f4e79"), ("price", "#c00"), ("storage", "#2a7")]:
        ax.plot(ir.irf.index[:15], ir.irf[col].iloc[:15], label=col, color=c)
    ax.axhline(0, color="k", lw=.6)
    ax.set_title(f"{d} demand / {s} supply: response to a +3sd income shock", fontsize=9)
    ax.legend(fontsize=7)
plt.tight_layout(); plt.show()
"""),
        md(r"""
Everything is in *effective* (income-normalised) units, so a positive income
shock makes effective availability **fall** - the same barrels serve a larger
economy - and that is why the price rises.

### The sign of the storage rule (DR2014 Figure 2)

Hold availability fixed and sweep relative income. Under flexible supply with
stationary demand storage falls with relative income; under restricted supply
with growth shocks it rises.
"""),
        co(r"""
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
for ax, (key, title) in zip(axes, [(("ar1", "flexible"), "Flexible supply, stationary demand"),
                                   (("growth", "restricted"), "Restricted supply, growth shocks")]):
    sol = cells[key]
    g = sol.exog_grids[sol.exog_names.index("log_y")]
    for a_fix, lab in [(1.15, "lower availability"), (1.45, "higher availability")]:
        kw = {n: np.full_like(g, sol.model.exog_mean(n)) for n in sol.exog_names}
        kw["log_y"] = g
        xs = sol.storage_at(np.full_like(g, a_fix), **kw)
        ax.plot(np.exp(g), xs, marker="o", ms=3, label=lab)
        print(f"{title:38s} {lab:20s} d(storage)/d(log y) = {np.polyfit(g, xs, 1)[0]:+.3f}")
    ax.set(title=title, xlabel="relative income  Y / Ybar", ylabel="effective storage"); ax.legend(fontsize=8)
plt.tight_layout(); plt.show()
"""),
        md(r"""
## Summary

| | flexible supply | restricted supply |
|---|---|---|
| **stationary demand** | storage released, shock damped | storage released or absent, damped |
| **growth shocks** | no amplification | **storage accumulates, shock amplified** |

The solver reproduces the paper's storage rule, its growth-shock paths and the
shape of its volatility figure once run at the parameters those figures use.
Two qualifications follow from doing so: the paper's stated calibration is not
the one its figures are drawn with, and a large part of its headline "doubling"
is measurement artifact.

What the model cannot do is in `docs/comparison-bouchouev.md`: it has one
storage boundary rather than two, so contango, tank-tops and negative prices are
outside its state space, and at an empirically realistic demand elasticity its
storage behaviour degenerates.
"""),
    ],
)
