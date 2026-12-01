# Storage models of oil prices: replication, audit and extension

Two ways to model how inventories shape oil prices, tested against each other
on data through 2026:

1. **Dvir & Rogoff's competitive-storage model.** Replicated from scratch (the
   structural solver and both papers' empirical tests), checked against the
   papers' published numbers, extended from 2008/2011 to **2026**, and audited
   for whether its conclusions hold.
2. **Bouchouev's practitioner model.** It models the same question differently:
   the futures spread against storage-capacity utilisation, with a squeeze at each
   storage boundary. Its empirical claims are tested on WTI and Cushing data.
3. **The two combined.** A two-boundary version of the structural model contains
   Bouchouev's squeeze model as a special case. Feeding its implied inventory
   dynamics back into his model is then tested for out-of-sample accuracy.
4. **Bouchouev first.** The same question turned around: start from his model
   and add the Dvir–Rogoff insights that survived the audit one at a time,
   keeping each only if it improves out-of-sample accuracy. The tests and pass/fail
   rules were written down before any results were seen.

- Dvir, E. and K. Rogoff (2009), *Three Epochs of Oil*, NBER WP 14927.
- Dvir, E. and K. Rogoff (2014), *Demand effects and speculation in oil markets:
  Theory and evidence*, **J. Int. Money and Finance** 42, 113–128.
- Bouchouev, I. (2023), *Virtual Barrels: Quantitative Trading in the Oil
  Market*, Springer.

The replication of both papers runs end to end with no API keys. The
Bouchouev and integrated-model parts also need a WTI futures curve, which comes
from Databento and is not redistributed here.

```bash
pip install -r requirements.txt
```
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
python scripts/run_integrated.py
```
```bash
python scripts/run_extensions.py
```
```bash
python -m pytest tests/ -q
```

Run them from the repo root; the scripts find the package themselves. The spread
scripts need a futures curve: the cached `outputs/cl_curve_daily.csv` (written
by notebook 05) or a Databento pull, which needs `DATABENTO_API_KEY` in `.env`.
Every other input is a keyless public download.

**Five documents, in reading order:**

1. [notebooks/01_theory_and_algorithm.ipynb](notebooks/01_theory_and_algorithm.ipynb)
   — the model, the mechanism, and what each estimator computes.
2. [docs/replication-audit.md](docs/replication-audit.md) — what was checked
   against the papers, what replicates, and where the papers do not hold up.
3. [docs/comparison-bouchouev.md](docs/comparison-bouchouev.md) — the model's
   assumptions against Bouchouev's *Virtual Barrels*.
4. [docs/integrated-model.md](docs/integrated-model.md) — the two frameworks
   combined, what that predicts, and how it fares against the data.
5. [docs/dr-extends-bouchouev.md](docs/dr-extends-bouchouev.md) — Bouchouev's
   model as the baseline, and which Dvir–Rogoff insights improve it.

---

## The short version

**The replication is accurate.** On the papers' own windows the data, the
volatility-break tests, the mean persistence statistics and the model's
simulated paths reproduce the published numbers, mostly to two or three
significant figures.

**Three of the papers' conclusions do not survive scrutiny**, and one is
qualified:

| Claim | Verdict |
|---|---|
| Oil price *volatility* moved through four regimes, with breaks near 1878, 1934, 1972 | **Holds**, and is unchanged by eighteen more years of data |
| Price *persistence* changed at 1877 and 1972 | **Not supported.** The test is not robust to the volatility breaks; a unit root throughout is not rejected |
| Inventories, availability, income and price are cointegrated, with a price sign that flips across supply regimes | **Not evidence about storage.** Two of the four variables are linked by an accounting identity, so the system is cointegrated whenever oil use moves with income and price, whatever storage does |
| Storage roughly doubles post-shock volatility when growth shocks meet restricted supply | **Direction holds, size does not.** True dispersion rises 5–40%; a large part of the "doubling" is a measurement artifact |

The model's qualitative result — storage amplifies in exactly one of four
demand/supply configurations — is confirmed.

---

## DR2009 — epochs in the real price

### Replication check, paper's window (1861–2008)

| | Paper | This repo |
|---|---|---|
| mean price by epoch, 2007 $ | 50.9 / 17.2 / 44.3 | 50.7 / 17.1 / 44.1 |
| mean abs. log growth | .390 / .142 / .215 | .390 / .142 / .216 |
| volatility breaks | 1878, 1934, 1972 | 1878, 1934, 1972 |
| regime volatility | .381 .195 .061 .221 | .381 .196 .065 .221 |
| supF(k\|0) | 22.70 14.61 15.97 | 23.01 14.73 15.84 |
| supF(l+1\|l) | 6.39 32.07 3.30 | 6.32 30.86 3.11 |
| breaks chosen: sequential / BIC / LWZ | 1 / 3 / 1 | 1 / 3 / 1 |
| persistence, early window: MSR / MER / MXR | 125.5 / 261.8 / 559.8 | 124.4 / 257.1 / 522.5 |
| persistence, late window: MS | 35.60 | 36.18 |

Not reproduced: the late-window ME and MX (41.1 and 90.6 against 146.4 and
320.6). Both are set by a single split date, and the paper's two values are
inconsistent with its own formula.

### Updated to 2026

| regime | years | mean volatility | t |
|---|---|---|---|
| I | 1863–1879 | 0.373 | 9.4 |
| II | 1880–1934 | 0.194 | 8.8 |
| III | 1935–1972 | 0.063 | 2.4 |
| IV | 1973–2026 | 0.232 | 10.5 |

Breaks at **1879, 1934, 1972** — the paper's dates, one year apart on the first.
No fifth break: neither shale, nor 2020, nor 2022 registers as a change in
volatility regime on annual data, and the modern regime still sits near
early-twentieth-century volatility rather than the pre-1879 level.

### The persistence result does not hold up

DR2009's ratio statistic compares the scale of partial sums either side of a
split, with nothing to normalise each side by its own innovation variance. A
pure variance break moves it with no change in persistence — and this series has
the large variance breaks shown above. Wild-bootstrap p-values, which preserve
the data's volatility pattern and hold persistence fixed:

| window | constant-variance verdict | p under I(1) null |
|---|---|---|
| 1861–1965 | rejects, as the paper reports | 0.41 – 0.53 |
| 1881–2008 | MS rejects | 0.17 – 0.33 |
| 1881–2026 | none clears the I(1) critical value | 0.41 – 0.47 |

The statistic's reciprocal peaks at a 1934 split — the volatility break. Direct
AR(1) estimates on the log real price run 0.54, 0.63, 0.82, 0.75 across the four
regimes: the first epoch is the *least* persistent.

---

## DR2014 — inventories, price and the supply regime

Open data limit what can be compared: Period I starts in 1956 rather than 1931,
and Period II uses US measures where the paper uses world production, OECD
stocks and OECD+6 GDP.

### What the estimates are

Across eight specifications (logs or levels × restricted or unrestricted
constant × HQ or the paper's lag length):

| window | inventory–price positive | negative | cointegrated at 5% |
|---|---|---|---|
| Period I, 1956–1972 | 1 | 3 | 4 / 4 — price insignificant throughout |
| Period II, paper's window to 2011 | 4 | 4 | **0 / 8** |
| Period II, through 2026 | 8 | 0 | 8 / 8 |

With US measures the paper's Period II result is not reproduced on its own
window. Through 2026 the sign is robust, but it comes from 2012 onward.

### What the regression identifies

Availability is constructed as `stocks(t−1) + production(t)` and storage is
`stocks(t)`, so `availability − storage ≡ apparent use`. Whenever use is
cointegrated with income and price, the four variables are cointegrated with a
vector of the form (1, −1, ·, ·), whatever storage does. So finding
cointegration does not test storage behaviour.

- The paper's Period I availability coefficient is **−0.97** (s.e. 0.05): the
  identity's −1.
- Run on data simulated from the paper's own model, the regression returns
  **(1, −1, 0, 0)** under restricted supply, with income and price signs at
  coin-flip rates.
- A simulated world with no storage behaviour at all passes the test
  (`tests/test_audit.py`).
- An LR test of the identity restriction does not reject it on either Period II
  window, but does reject it on our 1956–72 Period I data (p < 0.001), so not
  every estimate is the bare identity.
- The paper's Period II vector (availability −2.60) is not the identity's. Its
  own trace test rejects rank ≤ 1 at 5%, so a single vector there is a
  combination of two. See [the audit](docs/replication-audit.md#34-dr2014s-regression-contains-an-accounting-identity).

---

## The model

Every experiment starts at the deterministic steady state.

### Against the paper's figures

At the calibration DR2009's figures are drawn with — which differs from its
footnote 28 (elasticity −0.5 not −0.2; persistence 0.45 not 0.5; a shock of
0.09, nine stated standard deviations not three):

| | Paper | This repo |
|---|---|---|
| storage rule: kink, x(1.5), p(1.5) | ≈1.00, ≈0.38, ≈0.80 | 1.008, 0.374, 0.788 |
| steady state; baseline price | 1.275; 0.615 | 1.2743; 0.616 |
| availability after shock | 1.165 1.135 1.11 1.095 | 1.165 1.133 1.108 1.092 |
| price after shock | .755 .79 .82 .84 | .757 .794 .818 .845 |
| storage after shock | .021 .013 .0065 | .016 .011 .003 to .020 .014 .007 |
| peak volatility ratio (paper's measure) | 2.2 | 1.75 – 1.89 |
| ratio in true dispersion | — | 1.40 when the shock lands, 1.05 – 1.25 after |

### The 2×2, at DR2014's footnote-8 calibration

| demand / supply | storage after +3σ shock | volatility ratio, paper's measure | true dispersion | AR(1) log price |
|---|---|---|---|---|
| stationary / flexible | releases | 0.71 | 0.64 | 0.28 |
| stationary / restricted | releases | 0.92 | 0.93 | 0.60 |
| growth / flexible | releases | 0.96 | 0.93 | 0.03 |
| **growth / restricted** | **accumulates** | **1.21** | **1.11** | **0.89** |

One cell out of four combines amplified volatility with a highly persistent
price. That requires both ingredients: a growth shock raises income's level
permanently, restricted supply tracks the deterministic trend and does not
follow, so relative income jumps and never returns. Relative income is a state
variable in that cell and no other for exactly this reason.

---

## Bouchouev's spread–inventory claims on our data

The spread is the one object the identity above cannot enter. Weekly WTI M1 − M2
against Cushing stocks, 2011–2026:

- **Inverse relation of about −60%:** reproduced — **−0.65** on his 2011–2022
  window (95% CI −0.80 to −0.45), and stable across three sub-periods that
  straddle the shale transition.
- **Nonlinearity at the boundaries:** present in the tails — the 43 largest
  backwardations sit at a median utilisation of 0.35 and the 17 largest
  contangos at 0.95 — but not in decile medians.
- **The spread leads inventories:** supported at horizons up to about a month.
  From eight weeks on, utilisation carries slightly more information about later
  spread changes than the reverse. These are raw correlations, without standard
  errors.

Since 2023 the correlation is weak and its sign depends on how capacity is
proxied; real working-capacity data are needed before reading that window.

---

## The integrated model

Bouchouev's squeeze model assumes its inventory process; Dvir–Rogoff's model can
generate one. `StorageModel(x_max=...)` adds a storage capacity — the second
boundary — and the result is expressed in Bouchouev's coordinates: capacity
utilisation and the futures spread. Run at demand elasticity −0.1, where only
the elasticity bounds the one-boundary model's storage.

**Three bridges, all verified in the model:**

1. *The squeeze formula is nested.* The model's spread decomposes exactly into
   P(stockout) × an upside squeeze + P(full) × a downside squeeze + carry — his
   eq. 3.12 with finite squeeze sizes set by the demand curve.
2. *The supply regime is the inventory process.* Restricted supply gives
   inventory persistence of 0.90–0.95 and makes inventory **changes** persistent
   (0.34–0.37); flexible supply gives 0.46–0.66 and none (0.00).
3. *A capacity cures the degeneracy* at realistic elasticity.

**Against weekly Cushing data:**

| | result |
|---|---|
| inventory changes are persistent (0.45–0.58 weekly, robust to seasonal adjustment) | the restricted-supply signature, in every window |
| squeeze model with a second factor (level + flow) vs the book's one-factor version | better at every horizon on 2019–2022 (out-of-sample R² 0.33–0.36 against 0.25–0.31), but only the four-week gain (0.25 → 0.33) is statistically clear and survives dropping spring 2020 |
| squeeze shape vs a straight line in level and flow | **loses** out of sample (0.36 against 0.40) |
| does the signature vary with measured US supply elasticity? | **no evidence**: one of three rank correlations has the predicted sign |
| 2023–2026 | **unexplained** by every model |

So the one change with clear empirical support, at a four-week horizon, is
replacing the squeeze model's one-factor inventory process with level-plus-flow. The regime-switch prediction
is sharp and cheap to test, and so far the answer is no. The calibration is
illustrative and the capacity series is a stand-in.

---

## Bouchouev first: what Dvir–Rogoff adds

The integrated model nests Bouchouev inside Dvir–Rogoff. This step turns the
question around. Bouchouev's eq. (3.12) prices the spread off a forecast of
inventories, and it holds for any forecast, so each Dvir–Rogoff insight enters as a
better inventory forecast. The tests and pass/fail rules were written down before
anything was run. Fitted on 2011–2018, scored on 2019–2022, four-week horizon:

| Dvir–Rogoff insight added to Bouchouev | out-of-sample R² | verdict |
|---|---|---|
| none (Bouchouev's one-factor model) | 0.252 | baseline |
| supply rigidity: persistent flows | 0.326 | robust gain (integrated-model race) |
| + demand state (Midwest refinery runs) | 0.345 | **not supported**: weak mechanism, gain not distinguishable from zero |
| + volatility regimes | 0.316 | **not supported**: no mechanism, slightly worse |
| *exploratory:* + income cycle (industrial production) | 0.364 | gain clears zero after a multiple-comparison correction, but rests on 2021–22 and was found after the fact |

So of the Dvir–Rogoff insights that survived the audit, supply rigidity is still
the only one that robustly improves Bouchouev's model. The macro income cycle is
the lead worth confirming on fresh data. A linear model in level and flow (0.396)
remains the benchmark to beat.

---

## Data and APIs

**No API is needed.** FRED, EIA and Our World in Data serve everything keyless.
Three things would improve it:

1. **A free EIA API key** (<https://www.eia.gov/opendata/register.php>), added as
   `EIA_API_KEY=...` in `.env`. Restores US monthly crude stocks to 1920, hence
   DR2014 Period I to its 1931–1972 sample, and adds world production and OECD
   stocks.
2. **Bloomberg**, for two series with no free equivalent: OECD+6 monthly GDP
   (the OECD discontinued it) and IEA OECD total stocks. Export to
   `data/external/bloomberg/<name>.csv`; `oilstorage.sources.bloomberg`
   lists suggested tickers, which should be verified on the Terminal.
3. **EIA working storage capacity** for Cushing, to replace the capacity
   stand-in in the spread analysis.

Databento supplies the WTI futures curve (notebooks 05–06 and the spread and
integrated scripts). Use **calendar** ranking (`CL.c.*`); open-interest ranking
is not in expiry order. The front two or three contracts for 2010–2026 cost well
under $1 and are cached in `data/raw`. Long single requests can stall on the
vendor's side; quarterly requests do not.

| series | source | coverage |
|---|---|---|
| annual nominal crude price | Energy Institute via Our World in Data | 1861–2025 |
| Brent monthly | FRED `MCOILBRENTEU` | 1987-05 → |
| long US CPI | Minneapolis Fed (committed CSV) | 1800–2026 |
| US CPI-U monthly | FRED `CPIAUCNS` | 1913-01 → |
| US industrial production | FRED `INDPRO` | 1919-01 → |
| US crude production | EIA `MCRFPUS1` | 1920-01 → |
| US refiner acquisition cost, imported | EIA `R1300____3` | 1974-01 → |
| US total petroleum stocks | EIA `MTTSTUS1` | 1956-01 → |
| Cushing crude stocks, weekly | EIA `W_EPC0_SAX_YCUOK_MBBL` | 2004-04 → |
| PADD 2 and US refinery crude input; US products supplied, weekly | EIA `WCRRIP22`, `WCRRIUS2`, `WRPUPUS2` | 1982–1992 → |
| spot WTI monthly | FRED `WTISPLC` | 1946-01 → |
| WTI futures curve, front contracts | Databento `GLBX.MDP3` | 2010-06 → |
| PADD 2 and US commercial crude stocks, weekly (Bouchouev's other regions; wired in, not used by the scripts) | EIA `WCESTP21`, `WCESTUS1` | 1982–1990 → |

`build.describe_sources()` prints which source each variable uses and marks
every substitution.

---

## Layout

```
oilstorage/
  config.py              periods, epoch dating, both papers' calibrations
  build.py               assembles the panels; records every substitution
  sources/               FRED, EIA (monthly + weekly), CPI, price series,
                         Databento (REST), Bloomberg ticker map
  econ/
    hlt.py               change-in-persistence test + wild bootstrap
    baiperron.py         multiple structural breaks
    cointegration.py     DF-GLS, Johansen, VECM, identity check and LR test
  model/
    storage.py           the 2x2 model, optional second boundary, model-implied spreads
    simulate.py          impulse responses, volatility paths, dispersion, implied curve
    squeeze.py           Bouchouev's squeeze model: one- and two-factor, estimation
    extensions.py        Dvir-Rogoff insights as inventory forecasts for the squeeze model
notebooks/               01 theory · 02 epochs · 03 cointegration · 04 model · 05 futures
                         · 06 integrated model
scripts/                 run_epochs · run_cointegration · run_model · run_spread_inventory
                         · run_integrated · run_extensions
docs/                    replication-audit · comparison-bouchouev · integrated-model
                         · dr-extends-bouchouev
tests/                   89 tests, including replication checks on the papers' windows
```

---

## Method notes

1. **Settings the papers do not state**, recovered from their numbers: growth is
   a log difference; Bai–Perron trimming is 10%; break dates are the last year
   of a regime; the sequential test is computed within each segment; the VECM
   has an unrestricted constant.
2. **Critical values are simulated**, not tabulated, at the actual sample size
   and trimming. For persistence, the wild bootstrap is the one to trust.
3. **Interpolation is multilinear**, not spline: the price function has a kink
   where storage switches on.
4. **Relative income is a state only in the growth/restricted cell**, where
   supply fails to track income.
5. **Two calibrations.** `config.BASELINE` is DR2014's footnote 8;
   `config.DR2009_FIGURES` is what DR2009's figures imply.

## Caveats

- Break dates are far less certain than the existence of breaks; confidence
  intervals span one to two decades.
- DR2014's Period II has not been re-estimated on the paper's data. The identity
  argument concerns how the variables are constructed and applies to it, but the
  spec-grid results are for a US-measure variant.
- Figure values were read off charts.
- The 2026 annual observation is a partial year, appended from monthly Brent.
- Nothing here is causal.
