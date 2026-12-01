# What the replication showed, and how the model sits against Bouchouev

Two reference points:

- **DR** = Dvir & Rogoff (2009, 2014), replicated in this repo on data through 2026.
- **Bouchouev** = *Virtual Barrels* (Springer, 2023), Ch. 2–3 and §6.2.

Bouchouev cites DR directly. His footnote 3 to §3.2 names Deaton–Laroque as the
formulation he presents and says "This method has been applied to the oil market
by Dvir and Rogoff (2009)" — so he treats DR as *the* canonical-storage
application to oil, and then spends the rest of Chapter 3 explaining why
practitioners don't use it. That makes the comparison unusually direct: he is
critiquing the exact model this repo implements.

---

## 1. Takeaways from the recreation

The numbers in this section come from `docs/replication-audit.md`, which checks
each result against the papers on their own sample windows.

### What held up

**The volatility epochs.** On the paper's window the breaks reproduce exactly
(1878, 1934, 1972) with regime volatilities within a few thousandths. Extended
to 2026 they are 1879, 1934, 1972. Eighteen more years — shale, 2020, 2022 —
produce no fifth break.

**The model's mechanism, and it is narrow.** Exactly one of four demand/supply
configurations flips storage from stabilising to destabilising, and that cell
delivers the joint signature DR2009 set out to explain:

| cell | AR(1) of log price | post-shock volatility ratio |
|---|---|---|
| stationary / flexible | 0.28 | 0.71 |
| stationary / restricted | 0.60 | 0.92 |
| growth / flexible | 0.03 | 0.96 |
| **growth / restricted** | **0.89** | **1.21** |

High persistence and amplified volatility together, in one cell only. The
canonical model cannot produce that pairing.

**The solver.** Run at the calibration the paper's figures use, it reproduces
the storage rule and the growth-shock paths to two or three decimals.

### What did not

**The persistence epochs.** DR2009's ratio statistic is not robust to a change
in volatility, and this series has large ones. Under a wild bootstrap that
preserves the data's volatility pattern, a unit root throughout is not rejected
in any window (p between 0.17 and 0.53). The first epoch is in fact the least
persistent on a direct estimate.

**The reading of DR2014's cointegration.** Availability is built as lagged
storage plus production, so `availability − storage` is apparent use by
identity. The four-variable system is therefore cointegrated whenever use is
cointegrated with income and price, whatever storage does, so the test cannot
detect storage behaviour. This is the point at which Bouchouev's framing bites
hardest — see A5 below.

**The size of the amplification.** DR2009 report a doubling. Their volatility
measure is the residual from an AR(1), and storage bends the transition path
away from AR(1) form, so much of the measured rise is misfit. True dispersion
rises 5–40%.

### The single most important mechanical finding

Two errors in the first pass of the solver each independently destroyed the
headline result, and both are instructive about *what actually carries it*:

1. **Supply timing.** Production is chosen one period ahead (`Z_{t+1}` uses
   time-*t* information), so effective supply must be evaluated at the **current**
   exogenous state. Evaluating it at the quadrature-shifted next state is a
   plausible-looking error that quietly removes the wedge between income and
   supply.
2. **The third state variable.** DR2014 §2.5 carry relative income `y = Y/Ȳ` as
   a state in the growth case. We initially dropped it as redundant. It is not.

The second point is the real lesson. **The amplification result is carried
entirely by supply being pinned to a deterministic trend while income has a
stochastic one.** A growth shock raises the *level* of income permanently;
restricted supply tracks `Ȳ_t`, so it never follows; `y` jumps and never returns;
effective supply `Z̃/y` is permanently lower; the price is permanently higher.

Drop `y` as a state and the shock becomes transitory, expected future prices fall
back below the post-shock level, and storage reverts to classic smoothing. So the
mechanism is **not** "growth shocks make storage speculative." It is "*supply
failing to track* growth shocks makes storage speculative." Which is exactly why
the flexible-supply growth cell does not flip, and why DR's historical narrative
needs both the industrialisation *and* the railroad/OPEC bottleneck.

Note what the mechanism does *not* need: positive steady-state storage. At both
papers' calibrations the steady state in this cell is a stockout — the paper's
own simulations start there — and storage turns positive from zero once a growth
shock makes the price expected to keep rising.

---

## 2. DR's assumptions against Bouchouev, one at a time

### A1. One boundary, not two — the deepest structural gap

DR impose only `x ≥ 0`. Bouchouev insists on two: a minimum operating level
`Xmin` (tank bottoms are not zero) and a maximum operating capacity `Xmax` below
nominal shell capacity. He is explicit that this is what makes oil special:

> "The presence of a hard boundary on storage capacity differentiates oil from
> many other commodities, such as metals and agricultural products... this
> boundary induces distinctive price behavior which makes it difficult to apply
> generic commodity models to trading oil."

His squeeze model *is* the two boundaries: the terminal payoff is a pair of Dirac
deltas with opposite signs, and the spread is the difference of two transition
probabilities,

```
s(x,t) = p(x,t; Xmin,T) − p(x,t; Xmax,T) − C
```

so the spread is the *relative probability of an upside versus a downside
squeeze*, net of carry.

**Consequence for DR, and for our code.** With `p = (a−x)^(−γ)` the price is
positive by construction. Our implementation cannot represent 20 April 2020 —
front WTI at −$40, the May/June spread at −$60 — because that state is outside
the model's range, not merely improbable within it. DR's model has one tail; the
oil market has two, and the second one is where the famous event lives.
(`docs/integrated-model.md` adds the upper boundary, which brings contango and
tank-tops into the model. Negative prices are still impossible under
constant-elasticity demand.)

### A2. Demand elasticity — and a testable degeneracy

DR set `γ = 2`, elasticity −0.5. Bouchouev: oil demand elasticity "is very low,
which means that the inverse demand function is extremely steep and nearly
vertical," and he argues the canonical solution therefore *degenerates* (his
Fig. 3.3): price becomes insensitive to availability in the middle of the range
and explosive at the tails.

This is checkable in our solver, and it holds. Stationary demand, the baseline
calibration otherwise, each price curve normalised by its own value at `a = 1`
so shapes compare (`scripts/run_model.py`, part C). The slope ratio is the
price curve's log slope at `a = 1` over the demand curve's own `−γ`: how much
of the demand curve's steepness survives storage in the middle of the range.

| γ | elasticity | supply | p(0.6)/p(1) | p(1.4)/p(1) | slope ratio | a* (kink) | x_ss, periods of supply |
|---|---|---|---|---|---|---|---|
| 2 | −0.50 | flexible / restricted | 2.75 / 2.78 | 0.80 / 0.81 | 0.68 / 0.72 | 1.005 / 1.022 | 0.01 / 0.00 |
| 5 | −0.20 | flexible / restricted | 11.1 / 11.0 | 0.66 / 0.73 | 0.53 / 0.47 | 0.970 / 0.970 | 0.09 / 0.14 |
| 10 | −0.10 | flexible / restricted | 104 / 84 | 0.50 / 0.62 | 0.41 / 0.26 | 0.936 / 0.918 | **0.20 / 0.51** |
| 20 | −0.05 | flexible / restricted | 6,626 / 2,667 | 0.28 / 0.42 | 0.31 / 0.15 | 0.901 / 0.867 | **0.41 / 1.22** |

At the empirically defensible elasticity (−0.1, i.e. γ = 10) the left tail is
84–104× the mid price, while the middle of the curve keeps only 26–41% of the
demand curve's slope. That is Bouchouev's Fig. 3.3 (flat in the middle,
explosive at the tails), reproduced from DR's own equations.

Now look at `x_ss`. It goes from zero to a fifth or a half of a period's
supply at −0.1, and to as much as 1.2 periods at −0.05. Nothing in the model
stops it except the elasticity itself. (An earlier version of this table showed
three and six periods. It came from the solver before the supply-timing fix
described in §1 and is superseded.) That is Bouchouev's other point:

> "the optimal solution is to always store oil in sufficient quantities so that
> a stock-out is never reached. However, this solution is impractical because of
> the high cost of oil and the limitation on the storage capacity."

DR have *no* capacity limitation, so only the elasticity bounds storage. At
`γ = 2` the convexity premium is 0.08% and steady-state storage is essentially
zero, so storage is active only after shocks. At `γ = 10` the premium is 2% and
steady-state storage is a fifth to a half of a period's supply. **`γ = 2` is not
an innocuous calibration choice.** It sits well above the empirical elasticity
and it is what keeps steady-state storage near zero. Every storage result in
the papers is conditional on it.
(DR2009's footnote 28 does state an elasticity of −0.2, but its figures are
drawn at −0.5.)

### A3. Supply is inelastic too, in both directions

DR's regimes are binary: supply either fully accommodates demand ("flexible") or
completely ignores it ("restricted"). Bouchouev points out that short-run oil
*supply* is also inelastic — "many producers cannot shut down production
instantaneously without permanently damaging oil reservoirs."

Neither DR pole captures that. "Flexible" assumes supply chases demand up *and
down*; the 2020 episode is precisely supply that wanted to cut and physically
could not, which is what drove inventories toward `Xmax`. DR's framework has no
state for "supply is stuck."

### A4. Outright price versus the spread — the methodological fork

DR model and test the **outright real price level**. Bouchouev models the **time
spread**, for three reasons: it isolates fundamentals (the two legs cancel common
exogenous factors), it matches Working's original "price of storage" formulation,
and — critically — it is *stationary*.

> "It would be incorrect to apply correlations, for example, to oil prices and
> raw inventories as neither time series is stationary. However, the futures
> spread is stationary as two legs of the spread negate a large portion of the
> common trend. To remove such a common trend in raw inventories, one must
> normalize them as well."

His normalisation is **capacity utilisation**, `x/Xmax`, which he shows is
stationary for Cushing, PADD2 and US overall, while raw inventories trend upward
with shale infrastructure.

**This is a sharp critique of the DR2014 design.** The regression uses
*levels* of raw stocks, production, income and price, and leans on cointegration
to absorb the unit roots. Bouchouev's objection is that the "common stochastic
trend" the Johansen test finds may be partly infrastructure growth rather than a
storage equilibrium. DR2014's Period II availability coefficient of −2.60 —
storage rising two and a half times as fast as availability — is economically
odd, and they remark on its size without resolving it. Normalising by capacity
would absorb exactly that trend.

We checked his alternative on our own data. Weekly WTI M1 − M2 against Cushing
stocks scaled by a capacity proxy gives a correlation of **−0.65** on his
2011–2022 window, against his "approximately negative 60%", and it is stable
across three sub-periods (`scripts/run_spread_inventory.py`).

### A5. Observability

DR treat supply and demand as primitives and construct availability as
`X_{t−1} + Z_t`. Bouchouev:

> "neither supply nor demand is easily observable. Supply data is published with
> a significant lag and frequently revised... Measuring oil demand is even
> harder. The demand is typically synthetically reconstructed from estimates of
> supply and measured inventory data... The primary variable that traders can
> track is inventory."

So DR's panel is built from the least measurable quantities in the market, which
is why he recommends modelling inventories directly.

**The identity is where this becomes decisive.** Bouchouev writes the inventory
equation `x(t) − x(t−dt) = Z(t) − D(t)` and immediately says of it: "an
accounting identity; it does not represent any model or assumption." DR2014's
availability variable *is* that identity rearranged — lagged stocks plus
production — so `availability − storage` is apparent use by construction. A
cointegrating vector of the form (1, −1, ·, ·) then exists whenever use moves
with income and price, so finding cointegration says nothing about storage.

The audit (§3.4) shows how far that goes, and where it stops:
- DR2014's Period I availability coefficient is −0.97 (s.e. 0.05), the
  identity's −1.
- On data simulated from their own model, the regression returns (1, −1, 0, 0)
  under restricted supply.
- A simulated world in which stocks are a pure random walk passes the
  cointegration test.
- Their Period II signs fit a demand reading. DR2014 put their income anomaly
  down to OECD measurement error; a demand relation explains it without any.

But their Period II availability coefficient (−2.60) is not −1, and their own
trace test points to two vectors there. On our 1956–72 data an LR test rejects
the identity restriction. So the identity removes the test's power to detect
storage. It does not account for every estimate.

### A6. Contemporaneous equilibrium, and which way the arrow points

DR2014 estimate a long-run cointegrating relation and explicitly disclaim
causality. Bouchouev sharpens this into something more uncomfortable:

> "The conventional theory of storage only explains contemporaneous correlation
> between time spreads and the level of inventories. However, contrary to a
> common perception, neither inventory level nor recent changes in inventories
> show any strong predictive power for the direction of time spreads. In fact, a
> deeper econometric analysis shows that the reverse is true, and time spreads
> have some predictive power for the future change in inventories."

The mechanism is concrete: a trader sees contango wide enough to cover carry,
buys the spread, takes delivery, stores. That *decision* sets inventories months
later. So the curve drives inventories.

This does not refute DR2014, but it reframes what their vector is. Read naively,
a positive inventory–price relationship sounds like "speculative storage pushes
prices up." Bouchouev's ordering suggests the financial curve is the forcing
variable and physical inventory the response. Same equilibrium, opposite
intuition — and DR2014's title is about speculation, so the distinction matters.

It also explains our notebook 05 failure. The contemporaneous spread–inventory
relationship came out with the right sign (consistent with his ≈ −60%
correlation at Cushing), but splitting volatility by stockout state gave 0.73 —
the wrong direction. Bouchouev's answer to why: markets price *expected forward*
inventories, not today's.

### A7. Rational expectations versus extrapolated boundaries

DR agents hold rational expectations over the income process and know the model.
Bouchouev:

> "what matters for prices are not today's inventories, but rather, inventories
> at the time of the expected delivery"

and in practice the forecast is naive trend extrapolation. On 20 April 2020
Cushing was **not full** — but extrapolating the observed build would breach
`Xmax` within the delivery month, and that expectation produced the squeeze.

DR's kink is a deterministic function of the current state: the boundary matters
when you are *at* it. Bouchouev's nonlinearity is generated by *transition
probabilities to states that are never reached*. These are different objects. His
spread is priced off `p(x,t;Xmin,T)` and `p(x,t;Xmax,T)` — the probability of
arriving at an unattainable limit — which is why his model produces violent
nonlinearity while inventories are still comfortably mid-range, and DR's does
not.

### A8. Storage cost

DR use a constant `C = 0.02`/bbl/period, and DR2009 notes it ignores the secular
decline in storage costs. Bouchouev uses `C(x)` rising without limit as
`x → Xmax`, and in the squeeze model does not need to impose nonlinearity at all
because "such nonlinearity will be generated endogenously within the model,
driven by the proximity to the storage boundary."

The steady-state stockout is downstream of this. Constant `C` plus `β = 0.97` is
a ~5%/period carry hurdle, which the growth cells' 0.08% convexity premium cannot
clear, so storage is active only in transition. DR's storage-cost assumption is
doing far more work than its one-line footnote suggests.

### A9. The stationarity-inducing denominator

A clean way to state the divergence: both authors divide inventories by something
to make them stationary, and they choose differently.

- **DR:** divide by **income** `Y_t`. Demand is homogeneous of degree zero, so
  only the consumption-to-income ratio matters. Stationarity of `a = A/Y` is an
  assumption of the model.
- **Bouchouev:** divide by **storage capacity** `Xmax`. Stationarity of
  `x/Xmax` is an empirical finding he demonstrates for three regions.

These encode different theories of what disciplines inventories: economic growth
versus physical steel in the ground. They are not nested, and they will disagree
whenever capacity growth and income growth diverge — which is exactly the US
shale decade that dominates our Period II sample.

### A10. "Speculation" means two different things

DR's arbitrageurs are risk-neutral with free entry; price equals discounted
expected price less cost. Speculative storage is a *rational-expectations
equilibrium* property.

Bouchouev's squeeze is market microstructure — clearing brokers, ETF roll
mechanics, who holds what into expiry:

> "Prices are driven not by a magic wand of storage but rather by the behavior of
> specific market participants reacting to the information conveyed by storage."

His Chapter 4 adds hedging pressure, financialization and "inconvenience yield";
Chapter 9 adds negative gamma. None of it exists in DR, where a single
representative arbitrageur clears the market. Both literatures use "speculation"
for the headline, and they do not mean the same thing.

---

## 3. Where DR is the stronger model

The comparison is not one-way. Bouchouev's model is built for a different job
and gives up things DR keeps.

- **DR explains persistence endogenously.** Bouchouev *assumes* inventories
  mean-revert to `x̄` via an Ornstein–Uhlenbeck process. That is reduced-form in
  the state variable: the mean reversion that DR derive from supply, demand and
  the storage constraint is Bouchouev's input. He is candid that he is "blending
  the two classical paradigms" for tractability.
- **`x̄` is a free parameter for Bouchouev.** DR would say the equilibrium
  inventory level should itself depend on income growth and the supply regime —
  which is their entire thesis. Bouchouev has no income channel at all.
- **Bouchouev has no supply or demand by construction.** "The presence of
  boundaries causes supply and demand to adjust in a complicated way that we will
  not even attempt to model." So his framework cannot answer DR's question.
- **DR covers 1861–2026 and regime change.** Bouchouev's empirical work starts in
  2011, when Cushing capacity data became public.

**They answer different questions.** DR: why has the oil price *process* changed
across historical epochs? Bouchouev: given observable inventories, what is the
spread worth today, and can I trade it? Judging either by the other's benchmark
misses the point. The honest synthesis is that DR's structural mechanism and
Bouchouev's boundary geometry are complements — and a model with DR's income
dynamics *and* two boundaries with capacity normalisation does not exist in
either text. `docs/integrated-model.md` builds one.

---

## 4. Where this leaves our implementation

Inherited from DR, and real:

1. **One boundary.** Cannot produce negative prices or super-contango. 2020 is
   outside the state space.
2. **γ = 2.** Above the empirical elasticity; at realistic values the solution
   degenerates as Bouchouev predicts, and unbounded storage appears because there
   is no `Xmax` to stop it.
3. **Levels, not spreads; income-normalised, not capacity-normalised** — and
   in DR2014's regression, a levels design that contains an accounting identity.
4. **Constant storage cost** doing unacknowledged work.
5. **No microstructure.** No hedging pressure, no roll mechanics, no expiry.

What our code does add is that items 1–2 are now *measurable* rather than
rhetorical: `γ` is a parameter, the kink `a*` and the stockout frequency are
reported, and the γ-sweep above runs in seconds. The next step this section
originally proposed, an upper boundary `Xmax` with a cost penalty as `x → Xmax`,
has since been built: `StorageModel(x_max=..., cost_convexity=...)`, documented
in `docs/integrated-model.md`. Item 1 above therefore applies to the audited
one-boundary model only. Negative prices remain outside both.

---

### Sources

- Bouchouev, I. (2023), *Virtual Barrels: Quantitative Trading in the Oil
  Market*, Springer. §2.3, §3.1–3.5, §6.2.
- Working, H. (1948, 1949), via Bouchouev §3.1.
- Deaton, A. & G. Laroque (1992, 1996); Gustafson (1958).
- Ederington et al. (2021), via Bouchouev §6.2 on spreads leading inventories.
- Dvir, E. & K. Rogoff (2009, 2014).
