# An integrated storage model: Dvir–Rogoff structure in Bouchouev's coordinates

The audit (`replication-audit.md`) left the two frameworks with complementary
holes. Bouchouev prices the right object — the futures spread against capacity
utilisation, with two boundaries, free of the accounting identity — but his
inventory process is assumed, with free constants. Dvir–Rogoff explain *why*
behaviour changes — the supply regime and the persistence of demand — but test it
on a levels regression that contains an identity, with one boundary and a demand
elasticity far from the data.

The integration is one sentence: **let the structural model generate the
inventory process and the squeeze sizes that the squeeze model assumes.**

Reproduce everything below with:

```bash
python scripts/run_integrated.py
```

Code: `oilstorage/model/squeeze.py` (the squeeze model and its estimation),
`oilstorage/model/storage.py` (`x_max`, `spread_at`, `spread_decomposition`),
`oilstorage/model/simulate.py` (`implied_curve`). Tests:
`tests/test_squeeze.py`, `tests/test_two_boundary.py`.

---

## What was built

**A two-boundary structural model.** `StorageModel(x_max=...)` adds an effective
storage capacity to the Dvir–Rogoff model. Storage is capped; barrels that cannot
be stored must be consumed, so the price is forced below what arbitrage would
set — the mirror image of a stockout. Optionally the storage cost rises without
limit toward capacity (`cost_convexity`), as in the book's eq. 3.4. With
`x_max=None` the model is exactly the audited one.

**The model in Bouchouev's coordinates.** `Solution.spread_at` gives the model's
time spread, `implied_curve` simulates utilisation and spread together, and
everything written for data in `squeeze.py` then runs on a structural cell.

**The squeeze model, estimated.** `fit_ou`, `fit_squeeze`, and a two-factor
version in which inventories have a level *and* a persistent flow (`fit_flow`,
`fit_boundary_curve`).

---

## The three bridges

### 1. Bouchouev's formula is nested in the structural model — verified

In a storage model next period's spot spread is minus carry in the interior,
large and positive in a stockout, large and negative at capacity. So the spread
between the first and second contracts, seen before either expires, is

```
spread = P(stockout) × upside squeeze + P(full) × downside squeeze + P(interior) × (−carry)
```

which is his eq. 3.12, with the probabilities and the *finite* squeeze sizes
produced by the model instead of unit Dirac masses. Computed from the solved
model (stationary demand, restricted supply, mean income state):

| utilisation | P(stockout) | P(full) | from stockout | from full | from interior | spread |
|---|---|---|---|---|---|---|
| 0.03 | 0.27 | 0.00 | +0.021 | 0.000 | −0.026 | −0.005 |
| 0.27 | 0.00 | 0.00 | 0.000 | 0.000 | −0.036 | −0.036 |
| 0.48 | 0.00 | 0.00 | 0.000 | 0.000 | −0.035 | −0.035 |
| 0.75 | 0.00 | 0.00 | 0.000 | 0.000 | −0.033 | −0.033 |
| 0.96 | 0.00 | 0.03 | 0.000 | −0.006 | −0.031 | −0.036 |

Flat at carry through the middle, bending up at the bottom and down at the top:
the shape of his Figures 3.3 and 3.9, derived rather than assumed. The
complementarity conditions hold at both boundaries to solver tolerance.

### 2. The supply regime *is* the inventory process — verified in the model

The squeeze model's `k` is how fast supply and demand rebalance inventories,
which is what Dvir–Rogoff's supply regime governs. Simulating the four cells:

| demand / supply | inventory AR(1) | half-life (periods) | persistence of inventory *changes* | spread explained by level |
|---|---|---|---|---|
| stationary / flexible | 0.66 | 1.7 | 0.00 | 0.77 |
| stationary / restricted | 0.90 | 6.8 | **0.37** | 0.50 |
| growth / flexible | 0.46 | 0.9 | −0.01 | 0.99 |
| growth / restricted | 0.95 | 12.3 | **0.34** | 0.42 |

Restricted supply slows mean reversion four- to thirteen-fold. More sharply, it
makes inventory **changes** persistent, and flexible supply does not. The
mechanism is direct: when supply does not respond, an imbalance between
production and use lasts as long as the demand shock does, so today's draw
predicts tomorrow's; when supply accommodates, what is left is unforecastable.

That gives the supply regime an observable signature in Bouchouev's own state
variable, and it says his one-factor process is the *flexible-supply* special
case.

### 3. A capacity cures the degeneracy at realistic elasticity — verified

At demand elasticity −0.1 the one-boundary model holds a fifth to a half of a
period's supply in steady state, and more as elasticity falls, because only the
elasticity bounds it (the γ-sweep in `comparison-bouchouev.md`). With `x_max`
storage is bounded by construction, so the integrated model is run at −0.1
where Dvir–Rogoff used −0.5.

---

## Against the data

Weekly Cushing utilisation and the WTI M1 − M2 spread, 2011–2026. Nothing here
uses the levels regression, so the identity cannot enter.

### What the data show

| window | inventory AR(1) | flow persistence | same, seasonally adjusted | corr(spread, util) | t-stat on flow |
|---|---|---|---|---|---|
| 2011–2022 | 0.997 | 0.54 | 0.53 | −0.65 | −2.6 |
| 2011–2014 | 0.995 | 0.45 | 0.38 | −0.76 | −3.2 |
| 2015–2019 | 0.997 | 0.57 | 0.58 | −0.75 | −4.3 |
| 2020–2022 | 0.995 | 0.58 | 0.58 | −0.62 | −2.2 |
| 2023–2026 | 0.979 | 0.48 | 0.48 | −0.17 | −1.3 |

Inventory changes are strongly persistent in every window, and not because of
the seasonal cycle. The variance of inventory changes grows more than three
times faster with horizon than a one-factor process allows. Over 2011–2022,
extreme backwardations sit at utilisation 0.34 and extreme contangos at 0.93,
against a median of 0.74. (The audit's 0.35 / 0.95 / 0.61 are for the 60 most
extreme weeks over the full 2011–2026 sample.)

### Where the integration helps: the squeeze model needs a second factor

The book's process drives inventories with independent shocks, so it understates
forward inventory risk — by a third at four weeks, by more than half at thirteen
— and the futures curve prices about four times the one-month uncertainty that
process implies. The book says as much in words when explaining April 2020:
"the inventory change tomorrow should be broadly similar to the inventory change
today." Adding the flow as a state is that sentence made into a model, and
bridge 2 is its micro-foundation.

Fitted on 2011–2018, scored on 2019–2022:

| model | horizon | R² in sample | R² out of sample |
|---|---|---|---|
| squeeze, one factor (the book's) | 4 weeks | 0.41 | 0.25 |
| squeeze, two factor | 4 weeks | 0.50 | 0.33 |
| squeeze, one factor | 13 weeks | 0.52 | 0.31 |
| squeeze, two factor | 13 weeks | 0.58 | 0.36 |
| squeeze, one factor | 26 weeks | 0.55 | 0.31 |
| squeeze, two factor | 26 weeks | 0.57 | 0.34 |
| linear in the level | — | 0.53 | 0.29 |
| linear in level and flow | — | 0.62 | **0.40** |

Out-of-sample R² is measured against the 2019–2022 mean. The second factor
improves the squeeze model at every horizon, in and out of sample, and the flow
is significant with the sign the model gives it: builds go with more contango
than the level alone implies.

**Only the four-week gain is robust.** A moving-block bootstrap of the
out-of-sample gain (13-week blocks), and the same gain with March–June 2020
left out of the scoring:

| horizon | gain | 90% interval | gain without spring 2020 |
|---|---|---|---|
| 4 weeks | +0.075 | (+0.040, +0.150) | +0.084 |
| 13 weeks | +0.053 | (−0.020, +0.113) | +0.014 |
| 26 weeks | +0.022 | (−0.061, +0.075) | −0.036 |

At four weeks the gain is clear and does not depend on the 2020 collapse. At 13
and 26 weeks the interval includes zero, and most of the gain comes from spring
2020.

### Where it does not

**The squeeze functional form does not beat a straight line out of sample.** The
best out-of-sample fit is the plain regression on level and flow. The boundary
shape matters in the tails — which is where its value would be for risk — but
over 2019–2022 it does not earn its extra parameters on average fit.

**No evidence that the signature moves with the supply regime.** The model says
more elastic supply should mean less persistent flows, a tighter level relation,
and less information in the flow. Across twelve overlapping four-year windows,
with US supply elasticity estimated inside each, the rank correlations are
+0.33, −0.26 and +0.41 — one of three with the predicted sign, none meaningful.
Flow persistence sits between 0.52 and 0.65 in every window.

Read plainly: over 2011–2026 Cushing shows the *restricted-supply* signature
throughout, including the shale years. Either the supply regime relevant to
weekly Cushing balances did not change, or flow persistence there comes from
something the model does not contain — pipeline scheduling, refinery runs,
contractual flows. This test cannot tell those apart, and a four-year window is
a blunt instrument.

**The model's own headline cell breaks the level relation.** Under growth shocks
and restricted supply the simulated correlation between spread and utilisation is
+0.21, not negative, because a drifting income state moves both. So "the spread
falls with inventories" is a prediction of three cells, not four.

**The flow adds little inside the model.** The model gets the direction — the
level explains less of the spread under restricted supply — but adding the flow
recovers only 0.5–1.4 points of R², against 4–12 in the data through 2022. What moves the
model's spread is the income state itself, for which the flow is a weak proxy.

**Neither version explains 2023–2026.** Out-of-sample R² is at or below zero for
every model. That window is dominated by the 2026 backwardation, which arrived
with Cushing stocks near 30 million barrels, and whether that is "low" depends on
the capacity series still missing here.

---

## So, how should the two be combined?

1. **Use Bouchouev's coordinates for testing and trading, Dvir–Rogoff's structure
   for explanation.** Spread against capacity utilisation is the object;
   supply regime and demand persistence are why its shape changes.
2. **Replace the one-factor inventory process with level-plus-flow.** This is
   the one change with clear empirical support, at a four-week horizon. The
   structural model explains it.
3. **Treat squeeze sizes as finite and estimated,** which the structural model
   shows they are, rather than as Dirac masses.
4. **Keep the upper boundary.** It makes realistic elasticity usable and puts
   contango and tank-tops inside the state space.
5. **Do not expect a regime switch to show up at Cushing in this sample.** The
   prediction is sharp and the test is cheap, but the answer so far is no.

## Limits

- **Capacity.** Utilisation uses the expanding maximum of stocks as a stand-in
  for working storage capacity. Results after 2022 are sensitive to that.
- **Calibration.** `config.INTEGRATED` is illustrative — chosen so that both
  boundaries are visited — not estimated. Bridge 2's ordering held across every
  calibration tried; the magnitudes are not to be leaned on.
- **Frequency.** A model period is not a week. Moments are compared in sign and
  ordering, not matched.
- **Negative prices** are still outside the model: demand is constant-elasticity,
  so the price is positive even at capacity.
- **Sample.** Futures data start in 2010; the regime test has at most three or
  four independent windows.
- **The growth/restricted cell** has a random-walk state and is simulated over a
  short horizon to stay on its grid.
