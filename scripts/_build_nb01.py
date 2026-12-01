"""Generate notebooks/01_theory_and_algorithm.ipynb."""

from __future__ import annotations

import pathlib

import nbformat as nbf

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "notebooks" / "01_theory_and_algorithm.ipynb"

nb = nbf.v4.new_notebook()
C: list = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))  # noqa: E731
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))  # noqa: E731

md(r"""
# Dvir & Rogoff on oil: the theory and the algorithms

This notebook is the map. It explains **what the two papers claim**, **why the
model produces those claims**, and **exactly what each estimator computes** —
before any replication output. The companion notebooks do the actual runs:

| notebook | what it does |
|---|---|
| `02_three_epochs_updated` | DR2009: persistence and volatility breaks, 1861 → today |
| `03_cointegration_updated` | DR2014: Johansen rank and VECM signs, by supply regime |
| `04_storage_model` | solves the 2×2 model, reproduces Figures 1, 2, 6, 8 |
| `05_futures_curve` | extension: the no-arbitrage condition in NYMEX WTI futures |

`docs/replication-audit.md` records how each result was checked against the
papers, and where the papers themselves do not hold up. Read it alongside
sections 6-8 below.

**The two papers.**

- Dvir, E. and K. Rogoff (2009), *Three Epochs of Oil*, NBER WP 14927.
- Dvir, E. and K. Rogoff (2014), *Demand effects and speculation in oil
  markets: Theory and evidence*, **J. Int. Money and Finance** 42, 113–128.

They share one model and split the empirical work: 2009 dates structural
changes in the annual real price back to 1861, 2014 tests the model's long-run
sign predictions on monthly quantity data.
""")

md(r"""
## 1. The claim, in three sentences

1. The real price of oil has been **highly persistent and highly volatile** in
   two eras — roughly 1861–1877 and 1973 onward — and comparatively calm in
   between.
2. Those two eras share two features: demand was driven by **persistent growth
   shocks** from a rapidly industrialising economy (the US then, East Asia
   now), *and* key players could **restrict access to supply** (the railroads
   then, OPEC now).
3. When those two conditions hold together, **storage stops stabilising prices
   and starts amplifying them** — rational arbitrageurs buy *into* a price
   rise because they expect further rises. That reconciles high persistence
   with high volatility, which the canonical storage model cannot do.

Point 3 is the theoretical contribution, and it is the thing worth being
careful about, because it reverses the textbook result.
""")

md(r"""
## 2. The model

### 2.1 Accounting

Time is discrete. **Availability** $A_t$ is oil already extracted and not yet
burned — carry-in stocks plus current production — and it is split between
consumption and new storage:

$$A_t = X_{t-1} + Z_t = Q_t + X_t$$

$X_t \ge 0$ is the binding constraint of the whole model: you cannot store a
negative quantity, so intertemporal arbitrage is **one-sided**. When the
constraint binds the market is *stocked out*.

### 2.2 Demand, and the normalisation that does the work

Inverse demand depends on consumption **and income** $Y_t$, and is assumed
homogeneous of degree zero — only the consumption-to-income *ratio* matters:

$$P_t = P(Q_t, Y_t) = P(Q_t/Y_t, 1) = p(q_t)$$

Lowercase letters are quantities divided by $Y_t$ ("effective" units). With CES
demand,

$$P_t = q_t^{-\gamma} = (a_t - x_t)^{-\gamma}, \qquad \gamma > 1$$

and $-1/\gamma$ is the demand elasticity.

> **This normalisation is the single most common source of confusion.** A
> positive income shock *lowers* effective availability $a_t = A_t/Y_t$, because
> the same barrels must serve a larger economy, and that is why the price rises.
> Every path in notebook 04 is in effective units.

### 2.3 Income: two processes

**Stationary (`"ar1"`).** Income orbits a deterministic trend $\bar Y_t$ growing
at $\mu$. With $y_t \equiv Y_t/\bar Y_t$,

$$\log y_{t+1} = \rho \log y_t + \varepsilon_{t+1}, \qquad \varepsilon \sim N(0,\sigma_\varepsilon^2)$$

Business cycles in a mature economy. Shocks die out.

**Stochastic trend (`"growth"`).** The trend itself is random:

$$Y_{t+1} = e^{\mu_{t+1}} Y_t, \qquad \mu_{t+1} = (1-\phi)\bar\mu + \phi\mu_t + \nu_{t+1}$$

A fast-industrialising economy, where high growth rates persist for decades. A
shock here moves the **level** of income permanently.

### 2.4 Supply: two regimes

Production is chosen **one period ahead**, so $Z_{t+1}$ uses time-$t$
information. That timing matters and is easy to get wrong in code.

**Restricted.** Output tracks *technology* — the deterministic trend $\bar Y_t$
— and ignores demand entirely:

$$Z_{t+1} = \tilde Z \bar Y_t$$

Suppliers sit at installed capacity; nobody is obliged to meet a demand
increase. This is OPEC post-1973, or the railroads pre-1878.

**Flexible.** Output moves with *expected income*:

$$Z_{t+1} = \tilde Z \bar Y_t (Y_t/\bar Y_t)^{\rho} \ \ \text{(ar1)}, \qquad
  Z_{t+1} = \tilde Z e^{(1-\phi)\bar\mu + \phi\mu_t} Y_t \ \ \text{(growth)}$$

A competitive fringe, or an activist regulator — the Texas Railroad Commission
raising quotas in 1956 and 1967.

### 2.5 Storage: a complementarity condition

Arbitrageurs are risk-neutral with free entry, so they bid away any expected
profit — unless that would require negative stocks:

$$(a_t - x_t)^{-\gamma} = \beta\,\mathbb{E}_t[P_{t+1}] - C \quad\text{if } x_t>0$$
$$P_t = a_t^{-\gamma} > \beta\,\mathbb{E}_t[P_{t+1}] - C \quad\text{if } x_t=0$$

with $\beta = 1/(1+r)$ and $C$ the per-barrel storage cost. **This pair of
conditions is the whole model.** It has no closed form, which is why everything
below is numerical.
""")

md(r"""
## 3. Why storage flips sign — the mechanism

The arbitrageur faces two opposing forces after a positive income shock:

| force | direction on storage |
|---|---|
| the price is high **now** | sell → storage **down** |
| the price is expected high **later** | buy → storage **up** |

Which wins depends entirely on whether the expected *future* price is above or
below the current *post-shock* price.

**Stationary income.** The shock decays. Income next period is expected to be
lower than today, so effective availability recovers and the future price is
expected to be *below* today's. The first force wins: storage is released,
and storage **damps** the shock. This is the canonical result, and the reason
Deaton and Laroque (1996) found storage models unable to generate the observed
persistence in commodity prices.

**Growth shocks with restricted supply.** Now trace it carefully, because the
permanence is the crux:

1. A positive $\nu$ shock raises the **level** of income permanently.
2. Supply is tied to the deterministic trend $\bar Y_t$, so it does **not**
   follow. Relative income $y_t = Y_t/\bar Y_t$ jumps and never returns.
3. Effective supply $\tilde Z/y_t$ is therefore **permanently lower**, so
   effective availability is permanently lower and the price permanently higher.
4. Because $\mu_t$ is autocorrelated, the transition to that new level is
   *spread over several periods*. So the price is expected to go on rising
   **relative to its current, post-shock level**.
5. The second force wins. Storage rises into a price increase. It **amplifies**.

Step 2 is why the model needs relative income as a state variable, and step 4
is why persistence ($\phi$) matters — DR2009 note that with iid growth shocks
there would be almost no storage response at all.

**Crucially, the flip needs both conditions.** Under flexible supply, output
chases the higher income, $y_t$ never drifts, and nothing is permanent — so
even growth shocks get damped. Notebook 04 shows all four cells, and only one
flips.
""")

md(r"""
## 4. From the mechanism to the testable predictions

### 4.1 What DR2009 test: price behaviour

If growth shocks and restricted supply coincide, the real price should be more
**persistent** (shocks move the level permanently) and more **volatile**
(storage amplifies). So look for *changes* in persistence and volatility, and
check whether their timing lines up with changes in market structure.

### 4.2 What DR2014 test: the inventory–price sign

Here is the sharper test. The model has a stable rational-expectations
equilibrium, so for any state there are matching equilibrium levels of storage
and price. That implies a **long-run relationship** among
$s_t = (\text{storage}, \text{availability}, \text{income}, \text{price})$:

$$g' s_t = 0$$

which is a cointegration restriction, and the model pins down the **signs** of
$g$. Normalising $g_1 = +1$ on storage (so a *negative* coefficient means a
*positive* long-run relationship with storage):

| coefficient | Period I (flexible) | Period II (restricted) |
|---|---|---|
| availability $g_2$ | $<0$ | $<0$ |
| income $g_3$ | $>0$ | $<0$ |
| **price $g_4$** | $\mathbf{>0}$ | $\mathbf{<0}$ |

The price row is the headline: **inventories and price move in opposite
directions when supply is flexible, and together when it is restricted.** That
is a falsifiable sign prediction, and it is what notebook 03 estimates.

Note the paper's own caution: these are equilibrium relationships, not causal
ones. Causality runs both ways in a storage model.
""")

md(r"""
## 5. Algorithm 1 — solving the model

The complementarity condition rules out a closed form, so following Gustafson
(1958) we iterate on the **equilibrium price function**. DR2009 Appendix B uses
spline collocation; we use the same iteration with multilinear interpolation
(the price function has a genuine kink where storage switches on, and a cubic
spline rings around it).

**State space.** Effective availability $a$, plus whichever exogenous states
the cell needs:

| cell | exogenous states | why |
|---|---|---|
| ar1 + restricted | $\log y$ | supply $=\tilde Z/y$ |
| ar1 + flexible | $\log y$ | supply $=\tilde Z y^{\rho-1}$ |
| growth + flexible | $\mu$ | supply tracks income; $y$ irrelevant |
| **growth + restricted** | $\mu$, $\log y$ | **the only cell needing all three** |

Only the headline cell needs the third state, and for the reason in §3: it is
the one cell where supply fails to track income, so $y$ drifts and the effect
is permanent. Note that $\log y$ is a *random walk* here, hence not stationary;
DR2014 §2.5 carry it regardless, and gridding it over a bounded range makes the
solution a local approximation around $y=1$.

**The iteration.**

```
grid over (a, exog);  p⁰(a, exog) = a^(-γ)        # start from no storage
repeat:
    for every grid node:
        if  β·E[pᵏ(a′,exog′)]|ₓ₌₀ − C  ≤  a^(-γ):
            x = 0                                  # stockout: constraint binds
        else:
            solve  (a−x)^(-γ) = β·E[pᵏ(a′,exog′)] − C   for x ∈ (0, a)
    pᵏ⁺¹(a, exog) = (a − x)^(-γ)
until  sup|pᵏ⁺¹ − pᵏ| < tol
```

**Why bisection is safe here.** As $x$ rises, the left side $(a-x)^{-\gamma}$
*increases* (storing leaves less to consume today) while the right side
*decreases* (storing leaves more available tomorrow, lowering the expected
future price). One is monotonically up, the other monotonically down, so they
cross exactly once. No multiple equilibria, no need for a globalised solver.

**Transitions**, with $z' \equiv Z_{t+1}/Y_t$ evaluated at the **current** state:

$$a' = \frac{x + z'}{Y_{t+1}/Y_t}, \qquad
\frac{Y_{t+1}}{Y_t} = \begin{cases}
e^{\mu + (\rho-1)\log y + \varepsilon'} & \text{ar1} \\
e^{\mu'} & \text{growth}
\end{cases}$$

Expectations use Gauss–Hermite quadrature over the single shock.

**One implementation trick worth knowing.** The *exogenous* coordinates of the
quadrature query points are fixed by the transition rules — they do not change
across bisection steps, nor across outer iterations. Only the $a'$ coordinate
moves. So the exogenous interpolation weights are precomputed once, and each
iteration collapses to one matrix product plus 1-D interpolation on a uniform
grid. That is what makes the three-state cell solvable in seconds in pure NumPy
rather than minutes.
""")

code(r"""
# The model, end to end. Note which states each cell carries.
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from oilstorage.config import BASELINE
from oilstorage.model.storage import StorageModel
from oilstorage.model.simulate import steady_state

print("calibration (DR2014 footnote 8):")
for k, v in vars(BASELINE).items():
    print(f"   {k:12s} {v}")
print(f"   implied demand elasticity = {BASELINE.demand_elasticity}")

rows = []
for demand in ("ar1", "growth"):
    for supply in ("flexible", "restricted"):
        m = StorageModel(demand=demand, supply=supply, n_a=80, n_exog=9, n_quad=7)
        sol = m.solve(tol=1e-7, max_iter=300)
        a_ss, x_ss = steady_state(sol)
        rows.append({
            "demand": demand, "supply": supply,
            "states": "a, " + ", ".join(sol.exog_names),
            "iters": sol.iterations, "converged": sol.converged,
            "a*_kink": round(sol.stockout_threshold(), 3),
            "x_steady_state": round(x_ss, 4),
        })
pd.DataFrame(rows)
""")

md(r"""
### Two things to know before reading the model results

**The two papers use different parameters.** DR2014's footnote 8 gives the
values printed above. DR2009's footnote 28 gives others - capacity $1.3$, shock
standard deviation $0.01$ - and DR2009's figures are drawn with values that
differ again from that footnote: they imply demand elasticity $-0.5$ where the
footnote says $-0.2$, persistence $0.45$ where it says $0.5$, and a shock of
$0.09$, nine standard deviations at the stated $0.01$. `config.DR2009_FIGURES`
holds the values the figures imply; use it to reproduce DR2009's Section 5 and
`config.BASELINE` for DR2014.

**Zero storage in the steady state is normal, not a defect.** Look at
`x_steady_state` above: it is zero in three cells. In any steady state effective
availability is constant, so expected prices are flat and the only motive to
store is the convexity of $p(a)=a^{-\gamma}$, worth about
$e^{\gamma^2\sigma^2/2}-1$. With $\sigma_\nu=0.02$ and $\gamma=2$ that is 0.08%,
against a carry cost of roughly $(1-\beta) + C \approx 5\%$. The paper's own
simulations start from exactly this position - its Figures 5c and 6c begin at
zero storage - and the mechanism works from there: after a growth shock under
restricted supply the price is expected to keep rising, and storage turns
positive from zero. Notebook 04 reproduces that path against the paper's figure.
""")

md(r"""
## 6. Algorithm 2 — testing for a change in persistence (HLT)

DR2009's Table 2. The lineage is KPSS (1992) → Kim (2000) → Busetti & Taylor
(2004) → Harvey, Leybourne & Taylor (2006).

**The question.** Not "does this series have a unit root?" but "does it *switch*
between I(0) and I(1), and when?" That reframing is the point. Treating the
whole 1861–2026 series as one process has produced flatly contradictory answers
in the literature — Pindyck (1999) calls it mean-reverting around a quadratic
trend, Hamilton (2008) looks at the post-1973 piece and calls it a driftless
random walk. Both can be right about their own sub-sample.

**The model.** Deterministic trend + random walk + stationary noise:

$$y_t = \beta_t + r_t + \epsilon_t, \qquad r_t = r_{t-1} + u_t, \quad u_t \sim iid(0,\sigma_u^2)$$

I(0) means $\sigma_u^2 = 0$. The two one-sided alternatives are a switch at an
unknown date $\tau^* T$:

$$H_{01}: \sigma_u^2 = 0 \text{ then } > 0 \quad (\text{I(0)} \to \text{I(1)})$$
$$H_{10}: \sigma_u^2 > 0 \text{ then } = 0 \quad (\text{I(1)} \to \text{I(0)})$$

**The statistic.** For each candidate break fraction $\tau \in [0.2, 0.8]$,
detrend each sub-sample *separately* (which allows a break in both intercept and
trend), accumulate residuals into partial sums $S_t$, and take the ratio of
normalised partial-sum variances:

$$K(\tau) = \frac{[T(1-\tau)]^{-2}\sum_{t>\tau T} \tilde S_t^2}
                 {[\tau T]^{-2}\sum_{t\le\tau T} S_t^2}$$

Partial sums are the trick: under I(1) they scale up much faster than under
I(0), so the ratio separates the two regimes. Large $K$ ⟹ I(0)→I(1); large
$1/K$ ⟹ I(1)→I(0).

**Unknown break date.** Collapse the sequence $\{K(\tau)\}$ three ways:

$$MS = \overline{K(\tau)}, \qquad
  ME = \log\overline{e^{K(\tau)/2}}, \qquad
  MX = \max_\tau K(\tau)$$

with reciprocal versions $MSR, MER, MXR$ for the other direction, and
$MSM=\max(MS,MSR)$ etc. for a two-sided test. Then estimate the break date by
Kim's residual-variance ratio: $\arg\max$ for I(0)→I(1), $\arg\min$ for the
reverse.

**Critical values — a deliberate deviation.** HLT's contribution is a statistic
correctly sized under *both* nulls, achieved by multiplying by $e^{-bJ}$, where
$J$ is the Wald statistic for excluding quadratic-and-higher trends from a
ninth-order polynomial regression, and $b$ is tabulated. We compute $J$ and
expose the modification, but **get critical values by Monte Carlo under both
nulls** for the actual sample size and trimming. That delivers directly what the
modification is for — a decision that does not presuppose I(0) or I(1) — without
relying on a lookup table, and we report a rejection only when the statistic
clears its critical value under *both* nulls. This is a touch more conservative
than the paper.

**The weakness that matters: this statistic is not robust to a change in
volatility.** $K(\tau)$ compares the *scale* of partial sums either side of the
split, and nothing normalises each side by its own innovation variance. A pure
variance break therefore moves $K$ with no change in persistence at all
(Cavaliere & Taylor 2008), and every critical value above assumes constant
variance. That is a serious problem here, because the same paper documents large
volatility breaks in this series, and runs the test on the price *level*, where
the innovation standard deviation falls about seventeen-fold between 1861-1878
and 1935-1972.

`hlt.wild_bootstrap` gives p-values that hold persistence fixed while preserving
whatever volatility pattern the data have: each innovation is multiplied by an
independent $\pm 1$, which keeps its size and date and destroys only its sign.
On the paper's windows a unit root throughout is then **not rejected** (p between
0.2 and 0.5). Notebook 02 shows the numbers. The volatility epochs are solid;
the persistence epochs are not.
""")

code(r"""
# The K(tau) sequence on the updated real price, and what it implies.
from oilstorage import build
from oilstorage.econ import hlt

panel = build.annual_prices()
price = panel.data["price_real"].dropna()
print(f"real price, {price.index.min()}-{price.index.max()} "
      f"({len(price)} years), {panel.data.attrs.get('base_year','')} dollars")

early = price.loc[1861:1965]
seq = hlt.k_sequence(early.to_numpy())
seq["year"] = [early.index[p] if p < len(early) else None for p in seq.index]
print("\nK(tau) over candidate break fractions, 1861-1965 sample:")
print(seq.set_index("year")[["tau", "K", "resid_ratio"]].iloc[::6].round(4).to_string())
print("\nsmall K throughout => the SECOND half looks more stationary"
      "\n=> the series runs I(1) -> I(0), which is the direction DR2009 find here.")
""")

md(r"""
## 7. Algorithm 3 — Bai–Perron multiple breaks in volatility

DR2009's Table 3. Two steps.

**Define volatility.** Regress log price growth on one lag and take the
**absolute residual**:

$$\Delta\log p_t = c + \varphi\,\Delta\log p_{t-1} + u_t, \qquad
  \text{vol}_t = |\hat u_t|$$

**Find breaks in its mean.** A pure structural-change model with a single
regressor (the constant), so $q=1$, $p=0$.

*Global minimisation by dynamic programming.* Searching $m$ breaks naively is
$O(T^m)$; the recursion is $O(T^2 m)$. Precompute the SSR of a mean-only fit for
every segment $[i,j]$ from prefix sums, then let `cost[m][j]` be the minimum SSR
for $y_{0:j}$ with $m$ breaks and recurse over the last break position, subject
to a minimum segment length $h = \lceil \epsilon T \rceil$.

*Tests.* With homoskedastic, serially uncorrelated errors,

$$\sup F_T(k|0) = \frac{T-(k+1)q-p}{kq}\cdot\frac{SSR_0 - SSR_k}{SSR_k},
\qquad
\sup F_T(l{+}1|l) = \frac{SSR_l - SSR_{l+1}}{SSR_{l+1}/(T-(l{+}2)q-p)}$$

*Criteria.* Yao's BIC and the LWZ criterion, with $p^\* = (m+1)q + m + p$:

$$BIC(m) = \log(SSR_m/T) + p^\*\tfrac{\log T}{T}, \qquad
  LWZ(m) = \log\tfrac{SSR_m}{T-p^\*} + 0.299\,p^\*\tfrac{(\log T)^{2.1}}{T}$$

### Why the stopping rule matters here

DR2009 hit the exact case Bai & Perron warn about (2003, pp. 15–16). This series'
**first and last** regimes look alike — both high-volatility — which robs the
standard sequential rule (stop at the first insignificant $\sup F(l{+}1|l)$) of
power. The recommended fix, which DR2009 adopt, is to take the number of breaks
from the **last significant** statistic. On the paper's window the standard rule
stops at 1 break and the last-significant rule finds 3, exactly as the paper
reports; notebook 02 shows both.

### Four settings the paper does not state

Reproducing Table 3 needs four choices, each recoverable from the paper's own
numbers:

- growth is a **log** difference (Table 1 matches logs to three decimals);
- trimming is **10%**, not the common 15% - the first regime has 16 observations
  out of 146, and a 15% trim imposes a 22-observation minimum that makes a break
  at 1878 *infeasible*, so the search parks the break at the constraint instead;
- a break date is the **last** observation of a regime;
- $\sup F(l{+}1|l)$ is computed **inside each segment with that segment's own
  variance**, not with the pooled variance - pooling halves $\sup F(3|2)$ here,
  because a quiet segment sits between volatile ones.

**Critical values** are again simulated under the no-break null for the actual
$T$ and trimming, and break-date confidence intervals come from simulating Bai's
(1997) limiting functional $\arg\max_v \{W(v) - |v|/2\}$ directly, rather than
from a remembered constant.
""")

code(r"""
# DR2009's volatility measure, and the dynamic-programming break search.
from oilstorage.econ import baiperron

vol = baiperron.volatility(price)
print(f"volatility series: {len(vol)} obs, {vol.index.min()}-{vol.index.max()}")
print(f"AR(1) coefficients (const, lag): {np.round(vol.attrs['ar_coefficients'], 4)}")

parts = baiperron.global_breaks(vol, 4)        # 10% trimming by default
print("\nglobally optimal partitions (break date = last year of the old regime):")
for m, (pos, ssr) in sorted(parts.items()):
    dates = [int(vol.index[p]) for p in pos]
    print(f"  m={m}  SSR={ssr:8.4f}  breaks at {dates}")
print("\nDR2009 (through 2008) report 1878, 1934, 1972.")
""")

md(r"""
## 8. Algorithm 4 — the cointegration stage (DR2014)

Three steps, in order.

**Step 1: establish I(1).** DF-GLS (Elliott–Rothenberg–Stock) on each series
within each sub-period. DR2014 fail to reject a unit root everywhere, so they
treat all four as integrated.

**Step 2: establish cointegration.** The model's stable equilibrium implies
$g's_t$ is stationary even though each element is not. Johansen trace test, lag
order by **HQ** (DR2014 choose HQ because it is consistent for the true lag
order; their footnote 15 notes the rank result is insensitive to this choice
while the VECM coefficient *magnitudes* are not). If no cointegrating vector
exists, the storage model is not the simplest account of the market — so this
step is a genuine hurdle, not a formality.

**Step 3: estimate and check signs.**

$$\Delta s_t = a_0 + \alpha\, g' s_{t-1} + \Gamma_1 \Delta s_{t-1} + \dots
              + \Gamma_k \Delta s_{t-k} + u_t$$

with a constant and twelve seasonal dummies, storage normalised to one. Then
read off the table in §4.2 and see whether the price coefficient flips sign
between regimes.

**One implementation note.** `coint_johansen` has no seasonal-dummy option, so
for the rank test monthly means are removed first (adding the grand mean back so
levels are unchanged); the VECM estimates carry `seasons=12` directly, which is
what the reported coefficients depend on.

**The identity inside this regression — read before interpreting anything.**
Availability is *constructed* as $A_t = X_{t-1} + Z_t$, carry-in stocks plus
current production, and storage is $X_t$. So

$$A_t - X_t \equiv \text{apparent use}_t$$

by identity. Two of the four variables differ by consumption, which means
"storage, availability, income and price are cointegrated" is the same statement
as "apparent use is cointegrated with income and price" — a long-run demand
function. No storage arbitrage is needed to produce it.

When the estimate is that identity vector, $g_2 = -1$ and $g_3$, $g_4$ are the
income and price terms of the use relation. The paper's Period I $g_2$ is
$-0.97$ (s.e. 0.05). Its Period II $g_2$ is $-2.60$, where its own trace test
points to two vectors. On our data an LR test does not reject the identity
restriction in Period II but does reject it on the 1956-72 Period I window, so
not every estimate is the bare identity (notebook 03). The paper's unexplained
Period II income sign is what a demand relation predicts, and its price sign is
what a downward-sloping demand curve predicts.

The model agrees. $P = ((A-X)/Y)^{-\gamma}$ holds exactly in every regime, so
given availability and income, storage and price are tied by the demand curve
alone; run on model-simulated data, this regression does not return the
regime-dependent signs in §4.2. Notebook 03 shows both checks. This is the same
identity Bouchouev flags (*Virtual Barrels*, eq. 3.2) as "an accounting identity;
it does not represent any model or assumption".
""")

code(r"""
# What each regime's panel is built from, and where the data runs out.
print(build.describe_sources())
""")

md(r"""
## 9. Data, and what is substituted

The annual series (DR2009) is fully available from open sources. The monthly
series (DR2014) is not, and the substitutions are recorded on every panel —
`Panel.provenance()` prints them, and anything marked `SUBSTITUTE` above is a
deviation from the paper.

The two that bite:

- **US monthly crude stocks before 2005.** DR2014 Period I starts in 1931. EIA's
  keyless spreadsheet feed now starts in 2005, so the default panel falls back
  to *total* petroleum stocks (1956+) and Period I runs 1956–1972 instead of
  1931–1972. A free EIA API key restores the full history.
- **OECD+6 monthly GDP.** DR2014's Period II income variable. The OECD
  discontinued the indicator, so there is no live free feed; the default is US
  industrial production, which makes Period II a US-measure variant. DR2014's
  own footnote 10 notes the US results are qualitatively similar.

See the README for the full table and the exact one-line fixes.
""")

md(r"""
## 10. How to read the results critically

Four things to hold onto when looking at notebooks 02–05.

1. **Break *dates* are far less certain than the *existence* of breaks.** DR2009
   say this themselves, and the confidence intervals are wide — ±15 years on the
   first volatility break. Do not hang a historical narrative on a single year.

2. **The data match the paper's.** Deflated by CPI and expressed in 2007
   dollars, the series reproduces DR2009's Table 1 to the first decimal (epoch
   means 50.7, 17.1, 44.1 against 50.9, 17.2, 44.3), so differences in results
   come from method, not data.

3. **Cointegration is not causation — and here it is partly an identity.** The
   paper is explicit that causality runs both ways. Beyond that, the
   four-variable relation contains `storage = availability - use` by
   construction (§8), so its coefficients describe a use relation rather than
   storage behaviour.

4. **Unconditional and conditional volatility are different claims.** Storage
   lowers the *unconditional* variance of price in every cell of the 2×2 —
   smoothing availability mechanically does that. DR2009's claim is
   *conditional on a growth shock*. Conflating the two will make the model look
   wrong when it is not; notebook 04 reports both separately for that reason.
""")

nb["cells"] = C
nb.metadata.update(
    {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    }
)
OUT.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, OUT)
print(f"wrote {OUT} ({len(C)} cells)")
