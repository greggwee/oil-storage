"""Generate notebooks/06_integrated_model.ipynb."""

from __future__ import annotations

import pathlib

import nbformat as nbf

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "notebooks" / "06_integrated_model.ipynb"

BOOT = (
    "# Put the repo root on sys.path so `import oilstorage` works from notebooks/\n"
    "import pathlib, sys\n"
    "ROOT = next(p for p in [pathlib.Path.cwd(), *pathlib.Path.cwd().parents]\n"
    "            if (p / 'oilstorage').is_dir())\n"
    "if str(ROOT) not in sys.path:\n"
    "    sys.path.insert(0, str(ROOT))\n\n"
)

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))  # noqa: E731
co = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))  # noqa: E731

md(r"""
# An integrated model: Dvir-Rogoff structure in Bouchouev's coordinates

Bouchouev's squeeze model prices the right object - the futures spread against
capacity utilisation, with two boundaries - but assumes its inventory process.
Dvir and Rogoff explain why behaviour changes - the supply regime, the
persistence of demand - but test it on a regression containing an accounting
identity. This notebook joins them: **the structural model generates the
inventory process and the squeeze sizes that the squeeze model assumes.**

Three steps: the squeeze model as published; the two-boundary structural model
and what it predicts, before any data; then the data.
`docs/integrated-model.md` has the full account, including what failed.
""")

co(BOOT + r"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from oilstorage.build import spread_panel
from oilstorage.config import INTEGRATED, INTEGRATED_XMAX
from oilstorage.model import squeeze as sq
from oilstorage.model.simulate import implied_curve
from oilstorage.model.storage import StorageModel
plt.rcParams.update({"figure.figsize": (11, 4), "axes.grid": True, "grid.alpha": .3, "figure.dpi": 110})
""")

md(r"""
## 1. The squeeze model

Inventories follow a mean-reverting process, and the spread is the probability
of running out, less the probability of filling up, less carry:

$$s(x,t) = p(x,t;X_{min},T) - p(x,t;X_{max},T) - C$$

Faster mean reversion contains the spread - the book's Figure 3.6:
""")

co(r"""
x = np.linspace(0.02, 0.98, 300)
fig, ax = plt.subplots(figsize=(8, 4))
for k, c in ((1.0, "#c00"), (4.0, "#1f4e79")):
    ax.plot(x, sq.squeeze_spread(x, tau=1/12, k=k, sigma=1.0, xbar=0.6), color=c, label=f"k = {k:.0f}")
ax.axhline(0, color="k", lw=.6)
ax.set(xlabel="inventory, share of capacity", ylabel="spread (backwardation > 0)",
       title="Squeeze model: slow (k=1) and fast (k=4) mean reversion"); ax.legend()
plt.tight_layout(); plt.show()
""")

md(r"""
## 2. The structural model with a second boundary

`StorageModel(x_max=...)` adds a storage capacity to the Dvir-Rogoff model.
Demand elasticity is $-0.1$ here rather than their $-0.5$: without a capacity only
the elasticity bounds the model's storage, with one the capacity does.

### Bridge 1 - the squeeze formula falls out of the model

Next period's spot spread is minus carry in the interior, large and positive in
a stockout, large and negative at capacity. Averaging over which will happen
gives the spread between the first two contracts.
""")

co(r"""
GRID = dict(n_a=150, n_exog=13, n_quad=7, a_min=0.75, a_max=1.9)
sols = {s: StorageModel(demand="ar1", supply=s, cal=INTEGRATED, x_max=INTEGRATED_XMAX, **GRID)
            .solve(tol=1e-7, max_iter=800) for s in ("flexible", "restricted")}
sol = sols["restricted"]
d = sol.spread_decomposition()
mid = d["deferred"].shape[1] // 2
u = sol.storage[:, mid] / INTEGRATED_XMAX
keep = (sol.a_grid > 0.9) & (sol.a_grid < 1.35)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(sol.a_grid[keep], d["pi_low"][keep, mid], color="#c00", label="P(stockout next period)")
axes[0].plot(sol.a_grid[keep], d["pi_high"][keep, mid], color="#1f4e79", label="P(full next period)")
axes[0].set(title="Boundary probabilities", xlabel="effective availability"); axes[0].legend(fontsize=8)
axes[1].plot(sol.a_grid[keep], d["deferred"][keep, mid], color="k", lw=2, label="spread")
axes[1].plot(sol.a_grid[keep], d["low"][keep, mid], color="#c00", ls="--", label="from stockout")
axes[1].plot(sol.a_grid[keep], d["high"][keep, mid], color="#1f4e79", ls="--", label="from full")
axes[1].plot(sol.a_grid[keep], d["interior"][keep, mid], color="#888", ls=":", label="from interior (carry)")
axes[1].set(title="The spread, decomposed", xlabel="effective availability"); axes[1].legend(fontsize=8)
plt.tight_layout(); plt.show()
print("max |parts - spread| =", float(np.abs(d["low"] + d["high"] + d["interior"] - d["deferred"]).max()))
""")

md(r"""
Flat at carry through the middle, bending up where a stockout becomes likely and
down where capacity does. That is the shape the squeeze model assumes, with
finite squeeze sizes set by the demand curve rather than Dirac masses.

### Bridge 2 - the supply regime is the inventory process
""")

co(r"""
rows, curves = [], {}
for s, sol in sols.items():
    c = implied_curve(sol, T=300, reps=300, burn=40)
    curves[s] = c
    mom = sq.curve_moments(c["util"], c["spread_pct"])
    ou = sq.fit_ou(c["util"], dt=1.0)
    rows.append({"supply": s, "mean utilisation": c["util"].mean(),
                 "inventory AR(1)": mom["ar1"], "half-life (periods)": ou.half_life,
                 "persistence of inventory changes": mom["flow_phi"],
                 "corr(spread, utilisation)": mom["corr"],
                 "spread explained by level": mom["r2_level"],
                 "utilisation at extreme backwardation": mom["u_backwardation"],
                 "utilisation at extreme contango": mom["u_contango"]})
pd.DataFrame(rows).set_index("supply").round(3).T
""")

co(r"""
fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
for ax, (s, c) in zip(axes, curves.items()):
    uu, ss = c["util"].ravel(), c["spread_pct"].ravel()
    pick = np.random.default_rng(0).choice(uu.size, 4000, replace=False)
    ax.scatter(uu[pick], ss[pick], s=4, alpha=.25, color="#1f4e79")
    ax.axhline(0, color="k", lw=.6)
    ax.set(title=f"Model, {s} supply", xlabel="capacity utilisation")
axes[0].set_ylabel("spread / price")
plt.tight_layout(); plt.show()
""")

md(r"""
Restricted supply slows inventory mean reversion several-fold - Dvir and
Rogoff's regime is the squeeze model's $k$. And it makes inventory **changes**
persistent, which flexible supply does not: when supply will not respond, an
imbalance lasts as long as the demand shock behind it. The cloud is also visibly
wider under restricted supply, because the spread there depends on the state of
demand as well as on the level of inventories.

So the model's prediction, before any data: under restricted supply inventory
flows are persistent and the level explains less of the spread.

## 3. The data
""")

co(r"""
wk = spread_panel()
d = wk.assign(flow=wk["util"].diff()).dropna()
rows = []
for label, sub in (("2011-2022", d.loc["2011":"2022"]), ("2011-2014", d.loc["2011":"2014"]),
                   ("2015-2019", d.loc["2015":"2019"]), ("2020-2022", d.loc["2020":"2022"]),
                   ("2023-2026", d.loc["2023":])):
    mom = sq.curve_moments(sub["util"].to_numpy(), sub["spread"].to_numpy())
    rows.append({"window": label, "n": len(sub), "inventory AR(1)": mom["ar1"],
                 "persistence of inventory changes": mom["flow_phi"],
                 "corr(spread, utilisation)": mom["corr"],
                 "spread explained by level": mom["r2_level"],
                 "... by level and flow": mom["r2_both"], "t-stat on flow": mom["t_flow"]})
display(pd.DataFrame(rows).set_index("window").round(3))

u = d.loc["2011":"2022", "util"]
print("variance of h-week inventory changes relative to a one-factor process:",
      {h: round(float((u.shift(-h) - u).var() / (h * u.diff().var())), 2) for h in (4, 13, 26)})
""")

md(r"""
Inventory changes at Cushing are strongly persistent in every window - the
restricted-supply signature - and the level-only process the book uses
understates the variance of inventory changes by a factor of about two and a
half at four weeks and three and a half at a quarter.

### Does the second factor improve the squeeze model?

Fitted on 2011-2018, scored on 2019-2022.
""")

co(r"""
train, test = d.loc["2011":"2018"], d.loc["2019":"2022"]
ou, fl = sq.fit_ou(train["util"].to_numpy()), sq.fit_flow(train["util"].to_numpy())
lo, hi = float(train["util"].min()), float(train["util"].max())
r2 = lambda y, f: 1 - ((y - f) ** 2).sum() / ((y - y.mean()) ** 2).sum()

def one(df, h):
    return (ou.xbar + ou.b ** h * (df["util"].to_numpy() - ou.xbar),
            np.sqrt(ou.resid_sd ** 2 * (1 - ou.b ** (2 * h)) / (1 - ou.b ** 2)))
def two(df, h):
    m, v = fl.moments(df["util"].to_numpy(), df["flow"].to_numpy(), h)
    return m, np.sqrt(v)

rows, fits = [], {}
for h in (4, 13, 26):
    for name, f in (("one factor", one), ("two factor", two)):
        fit = sq.fit_boundary_curve(train["spread"].to_numpy(), *f(train, h), lo, hi)
        fits[(name, h)] = (fit, f)
        rows.append({"model": f"squeeze, {name}", "horizon (weeks)": h, "R2 in sample": fit.r2,
                     "R2 out of sample": r2(test["spread"].to_numpy(), sq.apply_boundary_curve(fit, *f(test, h)))})
for name, cols in (("linear, level", ["util"]), ("linear, level + flow", ["util", "flow4"])):
    X = lambda df: (lambda x: (np.column_stack([np.ones(len(x))] + [x[c].to_numpy() for c in cols]),
                               x["spread"].to_numpy()))(df.assign(flow4=df["util"] - df["util"].shift(4)).dropna())
    Xt, yt = X(train); b = np.linalg.lstsq(Xt, yt, rcond=None)[0]; Xo, yo = X(test)
    rows.append({"model": name, "horizon (weeks)": np.nan, "R2 in sample": r2(yt, Xt @ b), "R2 out of sample": r2(yo, Xo @ b)})
print(f"flow persistence {fl.phi:.2f}; one-factor AR(1) {ou.b:.4f}")
pd.DataFrame(rows).round(3)
""")

co(r"""
fit1, f1 = fits[("one factor", 13)]; fit2, f2 = fits[("two factor", 13)]
fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
for ax, (fit, f, title) in zip(axes, ((fit1, f1, "one factor (level)"), (fit2, f2, "two factor (level + flow)"))):
    pred = sq.apply_boundary_curve(fit, *f(test, 13))
    ax.scatter(test["util"], test["spread"], s=8, alpha=.4, color="#999", label="data, 2019-2022")
    ax.scatter(test["util"], pred, s=8, alpha=.6, color="#c00", label="model, fitted on 2011-2018")
    ax.axhline(0, color="k", lw=.6); ax.set(title=f"Squeeze model, {title}", xlabel="capacity utilisation")
    ax.legend(fontsize=8)
axes[0].set_ylabel("M1 - M2, $/bbl"); axes[0].set_ylim(-6, 4)
plt.tight_layout(); plt.show()
""")

md(r"""
## What this supports, and what it does not

**Supported.**

- The squeeze formula is not an assumption that has to be taken on trust: it is
  what a storage model with two boundaries implies, with finite squeeze sizes.
- The supply regime has a signature in the squeeze model's own state variable:
  persistent inventory changes. The data show that signature strongly.
- Adding the flow as a second factor improves the squeeze model at every horizon,
  in and out of sample.

**Not supported.**

- The squeeze *shape* does not beat a straight line in level and flow out of
  sample over 2019-2022. Its value, if any, is in the tails.
- There is no sign that the flow signature varies with measured US supply
  elasticity across 2011-2026 (`scripts/run_integrated.py`, part D). Cushing looks
  like restricted supply throughout - or flow persistence there has a cause the
  model does not contain.
- Inside the model the flow adds far less explanatory power than it does in the
  data, and in the growth/restricted cell the level relation itself breaks down.
- Nothing here explains 2023-2026.

The calibration is illustrative, the capacity series is a stand-in, and a model
period is not a week: compare signs and orderings, not magnitudes.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb.metadata.update({
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.11"},
})
nbf.write(nb, OUT)
print(f"wrote {OUT.name} ({len(cells)} cells)")
