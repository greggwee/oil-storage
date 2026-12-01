# Replication audit

An audit of this repo against Dvir & Rogoff (2009, 2014), run on the papers'
own sample windows so the numbers are directly comparable, followed by what a
reading of Bouchouev's *Virtual Barrels* adds.

Three questions, in order:

1. [Does the replication match the papers?](#1-does-the-replication-match-the-papers)
2. [What was wrong in the first version of this repo?](#2-what-was-wrong-in-the-first-version-of-this-repo)
3. [What is wrong in the papers themselves?](#3-what-is-wrong-in-the-papers-themselves)

then [Bouchouev's claims on our data](#4-bouchouevs-claims-tested-on-our-data) and
[extensions](#5-extensions).

Reproduce everything here with:

```bash
python scripts/run_epochs.py
```
```bash
python scripts/run_cointegration.py
```
```bash
python scripts/run_model.py
```
```bash
python scripts/run_spread_inventory.py
```
```bash
python -m pytest tests/ -q
```

The replication checks are also pinned as tests in `tests/test_audit.py`.

---

## 1. Does the replication match the papers?

Yes, for nearly everything that can be compared. "Ours" is this repo run on the
paper's window.

### DR2009, Table 1 — the data

| | Paper | Ours |
|---|---|---|
| mean price, 1861–77 / 1878–1972 / 1973–2008 (2007 $) | 50.9 / 17.2 / 44.3 | 50.7 / 17.1 / 44.1 |
| sd of price | 25.3 / 5.1 / 22.3 | 25.1 / 5.1 / 22.3 |
| mean abs. growth | .390 / .142 / .215 | .390 / .142 / .216 |
| sd of abs. growth | .275 / .137 / .227 | .275 / .137 / .227 |

The data are the paper's. Growth is a log difference.

### DR2009, Table 3 — breaks in volatility

| | Paper | Ours |
|---|---|---|
| break dates | 1878, 1934, 1972 | 1878, 1934, 1972 |
| regime volatility | .381 .195 .061 .221 | .381 .196 .065 .221 |
| t-statistics | 9.4 9.1 2.3 8.2 | 9.5 9.1 2.5 8.3 |
| supF(k\|0), k = 1..3 | 22.70 14.61 15.97 | 23.01 14.73 15.84 |
| supF(l+1\|l), l = 1..3 | 6.39 32.07 3.30 | 6.32 30.86 3.11 |
| breaks chosen: sequential / BIC / LWZ | 1 / 3 / 1 | 1 / 3 / 1 |

Complete, including the paper's discussion of why the sequential rule
understates the count.

### DR2009, Table 2 — change in persistence

| | Paper | Ours |
|---|---|---|
| 1861–1965: MSR / MER / MXR | 125.5 / 261.8 / 559.8 | 124.4 / 257.1 / 522.5 |
| 1881–2008: MS | 35.60 | 36.18 |
| 1881–2008: ME / MX | 146.4 / 320.6 | **41.1 / 90.6** |
| change-points | 1877, 1972 | 1882, 1973 |

Partial. The early window and the late-window MS match. ME and MX on the late
window do not, under any detrending or trimming variant tried. Both are set by a
single split date and are fragile to small data differences; note too that the
paper's own ME and MX are inconsistent with its stated formula, which bounds ME
within log N of MX/2 (that is, between 156 and 160 for MX = 320.6). The paper's
early-window pair breaks the same bound (MER 261.8 against MXR/2 = 279.9),
while ours satisfy it in both windows. So the paper may compute ME and MX over
different sets of split dates, which would also explain why its late-window
values cannot be matched.

### DR2009, Section 5 — the model

At the calibration the paper's figures are drawn with (see §3.1):

| | Paper (read off figure) | Ours |
|---|---|---|
| Fig. 3: kink, x(1.5), p(1.5), p(0.5) | ≈1.00, ≈0.38, ≈0.80, 4.0 | 1.008, 0.374, 0.788, 4.00 |
| Fig. 6: steady state a; baseline price | 1.275; 0.615 | 1.2743; 0.616 |
| Fig. 6: availability, t = 2..5 | 1.165 1.135 1.11 1.095 | 1.165 1.133 1.108 1.092 |
| Fig. 6: price, t = 2..5 | .755 .79 .82 .84 | .757 .794 .818 .845 |
| Fig. 6: production, t = 2..5 | 1.19 1.142 1.12 1.11 | 1.188 1.141 1.120 1.111 |
| Fig. 6: storage, t = 2..4 | .021 .013 .0065 | .016 .011 .003 (φ = .45); .020 .014 .007 (φ = .5) |
| Fig. 8: peak volatility ratio | 2.2 | 1.75 (φ = .45); 1.89 (φ = .5) |

The paths match to two or three decimals. The storage spike has the right sign,
timing and magnitude but sits between what the two persistence values give.

### DR2014, Table 1 and 2

Only Period I can be compared, and only loosely: our window is 1956–1972 (203
months) against the paper's 1931–1972 (502), because the keyless EIA feed for
crude stocks now starts in 2005.

| Period I | Paper | Ours, levels |
|---|---|---|
| trace, r = 0 / r ≤ 1 | 64.16 / 24.97 | 65.6 / 22.1 |
| cointegrating vector | (1, −0.97, +5.22, +9.07) | (1, −0.83, +1.90, +1.49) |

Same rank, same signs. Period II cannot be compared: the paper uses world
production, OECD stocks and OECD+6 GDP, none available keyless. See §3.4.

Two small inconsistencies inside DR2014 itself: the text says lags are chosen by
HQ, while the Table 1 note says Akaike. The sample is given as 1931/1–1973/12 in
the introduction and as 1931/3–1972/12 in the tables.

---

## 2. What was wrong in the first version of this repo

All fixed; listed because the first commit (`2b0c32b`) and its README carried
the wrong numbers.

1. **Bai–Perron trimming of 15%.** The paper's first regime has 16 observations
   of 146, so a break at 1878 was infeasible and the search parked at the
   constraint. The reported "1889/1935/1973" was that artifact. Correct on
   1861–2026: **1879/1934/1972**, regime volatility .373/.194/.063/.232.
2. **Sequential supF with pooled variance.** Bai–Perron test inside each
   segment with that segment's variance. Pooling halved supF(3|2) and produced
   the false statement that both selection rules agree.
3. **Break dates off by one.** The paper reports the last year of a regime.
4. **Percent changes in Table 1.** The paper uses log differences.
5. **"BP deflates with the GDP deflator."** The level match in §1 shows CPI.
6. **Model experiments at the wrong calibration and start.** DR2009's Section 5
   was run under DR2014's footnote-8 parameters from an artificial
   off-steady-state start. The reported "1.63×" was not a reproduction of
   Figure 8. The 2×2 conclusion is unchanged; the sizes are in §3.3.
7. **"DR's figures contradict their footnote-8 parameters."** Wrong. Their
   simulations start at a stockout steady state as ours do (Figures 5c, 6c).
   The real discrepancy is a different one — §3.1.
8. **Restricted constant in the VECM.** The paper's critical values (47.21,
   29.68) are the unrestricted-constant case. Default changed.
9. **Period II "strong confirmation".** Overstated — §3.4.

---

## 3. What is wrong in the papers themselves

### 3.1 DR2009's calibration is misreported

Footnote 28 states demand elasticity −0.2, persistence 0.5, shock sd 0.01. The
figures say:

- **elasticity −0.5.** Every price fits γ = 2: the Figure 6b baseline, 0.615, is
  1.275⁻²; the stockout price at a = 0.5 is 4 = 0.5⁻². At γ = 5 they would be
  0.297 and 32.
- **persistence ≈ 0.45.** Production converges to 1.103 = 1.3·exp(−0.09/0.55);
  0.5 gives 1.086.
- **a shock of 0.09**, moving availability from 1.3/e^0.02 to 1.3/e^0.11 = 1.165.
  That is nine standard deviations at the stated 0.01, not three.

`config.DR2009_FIGURES` holds the implied values. DR2014's footnote 8 is a
different calibration again, and is consistent with DR2014's Figure 1.

### 3.2 The persistence epochs are not robust to the volatility epochs

DR2009's central empirical claim is that persistence *and* volatility both
changed around 1877 and 1972. The volatility half is solid (§1). The persistence
half rests on Kim's ratio statistic, which compares the scale of partial sums
either side of a split and normalises neither side by its own innovation
variance. A pure variance break moves it with no change in persistence
(Cavaliere & Taylor 2008). The paper defends the test against the Caner–Kilian
size critique (its footnote 9) but not against this, and it runs the test on
the price *level*, where the innovation standard deviation falls about
seventeen-fold between 1861–1878 and 1935–1972.

Wild-bootstrap p-values preserve the data's volatility pattern, assume no break
dates, and hold persistence fixed:

| window | statistics | constant-variance verdict | p, I(0) null | p, I(1) null |
|---|---|---|---|---|
| 1861–1965 | MSR / MER / MXR | rejects both nulls | .000 | .41 / .53 / .53 |
| 1881–2008 | MS / ME / MX | MS rejects both | .009 / .011 / .011 | .17 / .33 / .33 |
| 1881–2026 | MS / ME / MX | none clears I(1) | .006 / .002 / .002 | .41 / .47 / .47 |

A unit root throughout, with time-varying volatility, is not rejected in any
window. Two further signs that the statistic is tracking variance:

- its reciprocal peaks at a **1934** split — the volatility break — not 1877;
- direct AR(1) estimates on the log real price do not show the pattern:

| regime | n | AR(1) |
|---|---|---|
| 1861–1879 | 19 | 0.54 |
| 1880–1934 | 55 | 0.63 |
| 1935–1972 | 38 | 0.82 |
| 1973–2026 | 54 | 0.75 |

The first epoch is the *least* persistent. Its price runs 11, 107, 36, 75, 22,
50 in sixteen years — violent mean reversion, not a random walk. (Small-sample
AR(1) estimates are biased down; read the ordering, not the levels.)

**Consequence for the theory.** The model's headline cell predicts high
persistence *and* high volatility together. The data support the volatility
epochs; they do not, on a robust test, support the persistence epochs.

### 3.3 Figure 8's "doubling" is partly a measurement artifact

The paper measures volatility as the residual from an AR(1) fitted to price
growth. Without storage the post-shock path is exactly geometric, so the AR(1)
fits and the residual is noise. Storage bends the path away from AR(1) form, and
the misfit is counted as volatility although it is perfectly predictable.

| | residual measure | true dispersion (cross-sectional sd) |
|---|---|---|
| DR2009 figure calibration | peak 1.75–1.89× (paper: 2.2×) | 1.40× when the shock lands, 1.05–1.25× after |
| DR2014 footnote 8, periods 3–6 | 1.21× | 1.11× |

Storage does amplify in this cell. The amount is tens of percent. The paper's
measure is undefined in the period the shock lands (it needs two lags), which
is where true dispersion peaks; over the periods where both exist, the paper's
measure shows 1.4–1.9× against 1.05–1.25×.

The 2×2 itself holds from the true steady state at DR2014's parameters:

| demand / supply | storage after +3σ shock | residual ratio | dispersion ratio | AR(1) log price |
|---|---|---|---|---|
| stationary / flexible | releases | 0.71 | 0.64 | 0.28 |
| stationary / restricted | releases | 0.92 | 0.93 | 0.60 |
| growth / flexible | releases | 0.96 | 0.93 | 0.03 |
| **growth / restricted** | **accumulates** | **1.21** | **1.11** | **0.89** |

### 3.4 DR2014's regression contains an accounting identity

This is the most consequential finding.

Availability is constructed as `stocks(t−1) + production(t)`; storage is
`stocks(t)`. So

```
availability(t) − storage(t) ≡ apparent use(t)
```

Two of the four variables differ by consumption. Whenever apparent use is
cointegrated with income and price, the four-variable system is cointegrated
with a vector of the form (1, −1, ·, ·), whatever storage does. Any model in
which oil use is tied to income and price delivers it. The storage arbitrage
condition is not needed, so finding cointegration does not test it. That is an
argument about construction and holds for the paper's data as well as ours.

Whether a particular estimate *is* that identity vector is an empirical
question, and the answer is mixed:

- **The paper's Period I vector looks like the identity.** Its availability
  coefficient is −0.97 (s.e. 0.05), the identity's −1.
- **The paper's Period II vector does not.** Its availability coefficient is
  −2.60 (s.e. 0.38). The paper's own Table 1 also rejects rank ≤ 1 at 5% in
  Period II (trace 34.00 against 29.68), so at that level there are two
  cointegrating vectors. A single normalised vector is then a combination of
  the two, and its coefficients cannot be read one by one. The paper uses rank 1,
  which holds only at 1% (34.00 against 35.65).
- **A formal test on our data** (`cointegration.identity_restriction_test`, an
  LR test of β = (1, −1, ·, ·), χ²(1), levels):

  | window | lags 1 | lags 4 |
  |---|---|---|
  | Period I, 1956–1972 | p = 0.0004 | p = 0.0007 |
  | Period II, paper's window to 2011 | p = 0.81 | p = 0.22 |
  | Period II, through 2026 | p = 0.53 | p = 0.78 |

  The restriction is not rejected in either Period II window. It **is rejected
  on our Period I window**: there the estimated vector, (1, −0.83, +1.90,
  +1.49), carries information beyond the identity.
- **Use, income and price alone** are cointegrated in Period I and on the
  paper's Period II window (trace 110.9 and 56.7 against a 29.8 critical value).
  They are not through 2026 (19.5).
- An earlier draft compared the identity-implied vector from our 1956–72 data,
  (1, −1, +4.77, +5.03), with the paper's 1931–72 estimate. That comparison
  mixes samples, stock series and units, so it is not evidence either way.
- **The paper's Period II signs fit a demand reading.** DR2014 could not
  account for their Period II income coefficient (+37.75) and left it to
  further research. Use rising with income is what a demand relation predicts.
  Their price coefficient (−22.57), read as speculative storage, is what a
  downward-sloping demand curve predicts. Given the rank issue above, this is
  suggestive, not a test.
- **The model agrees.** `P = ((A − X)/Y)^−γ` holds exactly in every regime, so
  given availability and income, storage and price are tied by the demand curve
  alone. Running DR2014's regression on data simulated from DR2014's model:

  | simulated regime | median vector | share g_income > 0 | share g_price < 0 |
  |---|---|---|---|
  | stationary / flexible | (1, −1.04, +0.55, +0.04) | 0.93 | 0.47 |
  | growth / restricted | (1, −1.00, 0.00, 0.00) | 0.59 | 0.52 |

  DR2014 predict (+, +) and (−, −) for income and price. Under restricted supply
  the regression returns the bare identity with both signs at coin-flip rates.
  The regime-dependent sign pattern is not what the model implies for this
  regression.
- **A world with no storage behaviour passes the test.**
  `tests/test_audit.py::test_four_variable_vecm_finds_cointegration_with_no_storage_behaviour`
  builds data in which stocks are a pure random walk and use is a plain demand
  function. The four-variable system is cointegrated with an availability
  coefficient of −1.

On the updated data the same reading applies. Across eight specifications
(logs/levels × constant × lag rule):

| window | positive | negative | cointegrated at 5% |
|---|---|---|---|
| Period I, 1956–1972 | 1 | 3 | 4 / 4 (price insignificant throughout) |
| Period II, paper's window to 2011 | 4 | 4 | **0 / 8** |
| Period II, through 2026 | 8 | 0 | 8 / 8 |

So with US measures the paper's Period II result is not reproduced on its own
window; the paper describes its US results as "qualitatively similar" and
available on request. The through-2026 result is robust in sign, but it comes
from 2012 onward. Its vector is consistent with the identity (the LR test above
does not reject it), so it is best read as apparent US use (in this panel close
to US production, correlation 0.87) moving with industrial production and price.
The evidence for that reading is weaker than it looks, though, because use,
income and price alone do not pass the trace test over that window. In neither
reading is it a finding about storage.

---

## 4. Bouchouev's claims, tested on our data

*Virtual Barrels* §3.4 and §6.2 make three empirical claims about the WTI front
spread and Cushing inventories. They matter here because the spread is the one
object the identity in §3.4 cannot enter: both legs are prices. Weekly,
2011-06 to 2026-10, 805 observations; spread = M1 − M2, positive in
backwardation.

**A caveat that turned out to matter.** Bouchouev scales inventories by Cushing's
working storage capacity. That series is not wired in, so a stand-in is needed,
and the choice changes one row below. The preferred proxy divides stocks by
their *expanding* maximum — the most Cushing has ever held, a lower bound on
capacity. A *trailing* five-year maximum looks similar until stocks stay low for
years, at which point it shrinks and makes low inventories read as mid-range.

**Claim 1 — inverse relation of about −60%.** Reproduced on his window.

| window | correlation | 95% CI (block bootstrap) | with trailing proxy |
|---|---|---|---|
| 2011–2022 (his window) | **−0.65** | (−0.80, −0.45) | −0.65 |
| 2011–2014 | −0.76 | (−0.90, −0.48) | −0.76 |
| 2015–2019 | −0.75 | (−0.82, −0.59) | −0.75 |
| 2020–2022 | −0.62 | (−0.84, −0.44) | −0.62 |
| 2023–2026 | −0.17 | (−0.58, +0.29) | +0.27 |

Stable for twelve years across three sub-periods, including across the 2014
shale transition. Since 2023 it is weak and not distinguishable from zero, and
its sign depends on the capacity proxy. That window is dominated by one episode:
between March and October 2026 the front spread stayed above $4 on 48 trading
days and peaked at $14.88, with Cushing stocks near 30 million barrels. Whether
30 million barrels is "low" is exactly what the capacity series decides, so this
row should not be read either way until real capacity data are in.

**Claim 2 — strong nonlinearity near the boundaries.** Supported in the tails,
not in the centre. Decile *medians* of the spread fall roughly linearly with
utilisation (slope about −1.5 $/bbl through the middle and top). But the extreme
observations sit at the boundaries: of the 60 largest weekly spreads, the 43
backwardations occur at a median utilisation of 0.35 and the 17 contangos at
0.95, against a sample median of 0.61. That is the shape his squeeze model
implies — a spread set by the probability of reaching a boundary — rather than a
smooth curve.

**Claim 3 — the spread leads inventories, not the reverse.** Supported at short
horizons.

| weeks ahead | spread → later stock change | stocks → later spread change |
|---|---|---|
| 1 | −0.20 | +0.03 |
| 4 | −0.15 | +0.08 |
| 13 | −0.05 | +0.11 |
| 26 | +0.04 | +0.13 |

Backwardation is followed by stock draws within a few weeks, as his carry-trade
mechanism implies. Inventories carry only weak mean-reversion information for
the spread, and only at long horizons. These are raw correlations without
standard errors.

**What this says about Dvir–Rogoff.** In spread space the storage relation was
negative and stable from 2011 to 2022, straddling the shale transition — the
kind of supply-regime change that DR's model says should flip the
inventory–price sign. The sign DR2014 find flipping is in a levels regression
that §3.4 shows to be dominated by an identity. This is a first pass, not a
test: it has no dated supply-regime variable and no capacity data.

---

## 5. Extensions

Ordered by how directly they follow from the above.

1. **Test the regime prediction on the spread, not on levels.** The claim that
   supply regimes change the inventory–price relationship is testable where the
   identity cannot operate. §4 is a first pass; a proper version needs capacity
   data and a dated supply-regime variable.
2. **Make volatility-robust inference the default for persistence.**
   `hlt.wild_bootstrap` is in place. The open question is whether *any* robust
   test finds a persistence change in this series.
3. **Break the identity in any levels test.** Use independently measured
   consumption, or drop availability and estimate the storage rule
   `x = f(a, y)` directly, which is what the theory actually specifies.
4. **Add the second boundary.** The model has only `x ≥ 0`. Bouchouev's squeeze
   model is the difference of two boundary probabilities; DR cannot represent
   contango, tank-tops or negative prices. See `docs/comparison-bouchouev.md`.
5. **Report dispersion, not AR(1) residuals,** for the amplification claim, and
   recalibrate: at an empirically realistic demand elasticity (−0.1) the model's
   steady-state storage is a fifth to a half of a period's supply, and only the
   elasticity bounds it (`scripts/run_model.py`, part C).
6. **Obtain DR2014's actual data.** A free EIA API key restores Period I to
   1931; world production, OECD stocks and OECD+6 GDP would let Period II be
   tested as published. Until then §3.4's Period II statements are about a
   US-measure variant.

---

## Limits of this audit

- Figure values were read off the paper's charts and carry reading error of a
  few thousandths.
- Wild-bootstrap p-values use 1,000 replications; simulated critical values for
  deep sequential tests are rough in the 1% tail.
- §3.4's model simulation uses levels with a 2% per-period trend, lag one, and
  100–200 replications. The analytical point — the demand curve is an exact
  relation among the four variables — does not depend on those choices.
- Period I is 203 months, not 502, and Period II is a US-measure variant. The
  identity argument is about how the variables are constructed and holds for the
  paper's data too, but the paper's Period II vector has not been re-estimated.
- Our storage series is US crude *and products* stocks, while production is
  crude only. The identity holds by construction either way, but "apparent use"
  here means crude production less the change in total stocks. It is not
  consumption, especially after 1973, when imports are large.
- All five scripts were re-run on 2026-11-30 from the cached downloads, and
  every existing output reproduced byte for byte. Every Bouchouev quotation in
  `docs/comparison-bouchouev.md` was checked word for word against the book, and
  every DR2014 number quoted here against the paper.
