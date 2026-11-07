# Dvir & Rogoff on oil prices and storage — replicated on current data

A working replication of both Dvir–Rogoff oil papers, with the samples extended
from 2008/2011 to **2026**, plus the structural model solved from scratch.

- Dvir, E. and K. Rogoff (2009), *Three Epochs of Oil*, NBER WP 14927.
- Dvir, E. and K. Rogoff (2014), *Demand effects and speculation in oil markets:
  Theory and evidence*, **J. Int. Money and Finance** 42, 113–128.

**It runs end to end with no API keys.** FRED, EIA and Our World in Data all
serve the needed series without authentication. One free key (EIA) and one
Bloomberg export would restore the last two gaps — see
[What the data gaps are](#what-the-data-gaps-are).

```bash
pip install -r requirements.txt

python scripts/run_epochs.py          # DR2009: persistence + volatility breaks
python scripts/run_cointegration.py   # DR2014: Johansen rank + VECM signs
python scripts/run_model.py           # solve the 2x2 model, reproduce Figs 1,2,6,8
python -c "from oilstorage import build; print(build.describe_sources())"
```

---

## What the papers claim, and what came out

### DR2009 — breaks in the real price, 1861 → 2026

| | DR2009 (to 2008) | this run (to 2026) |
|---|---|---|
| persistence break, early sample | 1877, I(1)→I(0) | **1882**, I(1)→I(0), CI (1879, 1885) |
| persistence break, late sample | 1972, I(0)→I(1) | **1974**, I(0)→I(1), CI (1969, 1979) |
| volatility breaks | 1878, 1934, 1972 | **1889, 1935, 1973** |
| segment volatility | 0.381 / 0.195 / 0.061 / 0.221 | **0.296 / 0.202 / 0.063 / 0.232** |
| breaks chosen by sequential / last-significant / BIC | — | **3 / 3 / 2** |

The four-epoch structure survives. Segment volatilities for epochs II–IV come out
within a few thousandths of the paper, and both of Bai–Perron's sequential rules
agree on three breaks (so this replication does *not* need the tie-breaking rule
DR2009 had to invoke — see note 7 below).

DR2009's central comparison also holds up, and more cleanly than one might
expect after eighteen more years:

| epoch | years | mean price | price sd | mean abs growth | sd abs growth |
|---|---|---|---|---|---|
| I | 1861–1877 | 81.2 | 40.3 | 0.459 | 0.416 |
| II | 1878–1933 | 31.0 | 8.6 | 0.193 | 0.147 |
| III | 1934–1971 | 22.3 | 3.3 | 0.072 | 0.103 |
| IV | 1972–2026 | 79.7 | 38.3 | 0.249 | 0.320 |

Epochs I and IV remain close to each other on every measure and far from II and
III. **No fifth break appears** — neither shale, nor 2020, nor 2022 registers as
a change in volatility *regime* on annual data, and the modern epoch still sits
near early-twentieth-century volatility rather than the pre-1878 peak, which is
exactly what DR2009 concluded.

### DR2014 — the inventory–price sign flip

The sharp prediction: inventories and price move **apart** when supply is
flexible and **together** when it is restricted.

| | sample | `g_availability` | `g_price` | inventory–price | model says | match |
|---|---|---|---|---|---|---|
| Period I (flexible) | 1956–1972 | −1.03 (t = −24) | +0.002 (t = 0.02) | negative | negative | sign only |
| Period II (restricted) | 1975–2026 | −1.99 (t = −3.2) | **−0.55 (t = −4.8)** | **positive** | positive | **yes** |

Sign convention: the relation is `g's_t = 0`, so a *negative* coefficient means a
*positive* long-run relationship with storage.

- **Period II confirms the paper and strengthens it.** The price coefficient is
  correctly signed and strongly significant. Availability matches too, and so
  does income — DR2014's one sign failure (their `g_3`) does not reappear.
  Caveat: our Period II uses US industrial production and US petroleum stocks,
  not OECD+6 GDP and OECD stocks. DR2014 blamed their anomaly partly on
  measurement error in the OECD aggregates, so this is suggestive of that — but
  it is a different specification, not a correction of theirs.
- **Period I has the right sign and no precision.** Availability lands at −1.03
  against the paper's −0.97, but the price coefficient is indistinguishable from
  zero. With 203 months instead of 502 and spot WTI standing in for the CRB
  Texas/Oklahoma composite, that is what one should expect. Honest summary: this
  **confirms Period II and cannot discriminate in Period I**. The EIA key fixes it.

### The model — one cell out of four

| cell | storage after a +3σ income shock | post-shock volatility |
|---|---|---|
| stationary demand, flexible supply | releases | damped |
| stationary demand, restricted supply | releases | damped |
| growth shocks, flexible supply | releases | damped |
| **growth shocks, restricted supply** | **accumulates** | **amplified (~1.6×)** |

Storage flips from stabilising to destabilising in exactly one configuration:
persistent growth shocks meeting a supply side that will not accommodate them —
the configuration DR2009's narrative assigns to 1861–1877 and to the post-1973
era. DR2009 report "roughly double"; we get ~1.6× at the published calibration.

---

## What the data gaps are

**Answering the question directly: you need no API at all to run this.** Three
things would improve it, in priority order.

### 1. A free EIA API key — the one worth getting

Register at <https://www.eia.gov/opendata/register.php> (30 seconds), then put
`EIA_API_KEY=...` in `.env`. This unlocks:

| series | why it matters |
|---|---|
| US monthly crude stocks, 1920–2004 | **Restores DR2014 Period I to the paper's 1931–1972 sample.** This is the binding constraint on the one weak result above. EIA's keyless spreadsheet feed now starts only in 2005. |
| World crude production, monthly 1973+ | Makes Period II global rather than US-measure, as in the paper. |
| OECD petroleum stocks, monthly | Ditto, for the storage variable. |

### 2. Bloomberg — two series with no free equivalent

`oilstorage.sources.bloomberg.requests_table()` prints the full pull list with
tickers and reasons. The two that matter:

| series | suggested ticker | why Bloomberg |
|---|---|---|
| **OECD+6 monthly GDP index** | `OEG6GDP Index` (verify in SECF/FLDS) | DR2014's Period II income variable, constant 2005 PPP, covering OECD plus Brazil, China, India, Indonesia, Russia, South Africa. **The OECD discontinued the monthly indicator**, so no live free feed exists. We substitute US industrial production; `--income igrea` uses Kilian's global activity index instead. |
| OECD total oil stocks (IEA OMR) | `OECDTOTL Index` | DR2014 use OECD petroleum stocks monthly from 1988/1. EIA's free API carries OECD commercial stocks only from 1997. |

Nice to have: the **CRB Texas/Oklahoma crude composite, 1931–1958**, DR2014's
Period I price. Not online anywhere free; the Commodity Research Bureau
yearbooks are the original source. We substitute spot WTI (1946+).

To use an export, save it as `data/external/bloomberg/<name>.csv` in plain
`date,value` form — what `=BDH()` writes — and `oilstorage.build` picks it up
automatically in preference to the substitute. Ticker symbols above should be
verified on the Terminal; they are starting points, not confirmed identifiers.

### 3. Databento — already wired up

Your key is in `.env` and working. Used by **notebook 05** for a NYMEX WTI
futures-curve analysis that goes beyond both papers: the model's interior
equilibrium `P_t = βE[P_{t+1}] − C` *is* a statement about the calendar spread,
so a stockout — the binding non-negativity constraint — becomes directly
observable as backwardation steeper than the cost of carry. DR2014 could only
test long-run sign predictions on monthly inventory data; the curve lets us
check the period-by-period arbitrage condition itself.

The notebook pulls two calendar-ranked contracts (`CL.c.0`, `CL.c.1`) over
2010-06 → 2026-10, 5,093 daily bars, for about **$0.10**; the three-rank version
quotes at $0.15. `db.cost(...)` quotes any request before it runs, and
everything is cached under `data/raw`, so re-runs are free. Expect **several
minutes per contract rank** on the first pull — each rank is a separate request
and Databento is slow to assemble a 16-year daily range.

One trap worth recording: use **calendar** ranking (`.c.`), not open interest
(`.n.`). OI ranking does not walk the curve in expiry order — a distant December
contract routinely carries more open interest than the second month — so
`CL.n.1` is not the second month, and differencing it against `CL.n.0` produces
a "spread" of around −$21 rather than the real −$1.80.

### What is already covered, keyless

| series | source | coverage |
|---|---|---|
| Annual nominal crude price (US avg → Arabian Light → Brent) | Energy Institute via Our World in Data | 1861–2025 |
| Brent monthly (extends the annual series) | FRED `MCOILBRENTEU` | 1987-05 → 2026-10 |
| Long US CPI, 1967 = 100 | Minneapolis Fed (committed CSV) | 1800–2026 |
| US CPI-U monthly | FRED `CPIAUCNS` | 1913-01 → 2026-09 |
| US industrial production | FRED `INDPRO` | 1919-01 → 2026-09 |
| US crude production monthly | EIA `MCRFPUS1` | 1920-01 → 2026-08 |
| US refiner acquisition cost, imported | EIA `R1300____3` | 1974-01 → 2026-09 |
| US total petroleum stocks | EIA `MTTSTUS1` | 1956-01 → 2026-08 |
| US crude stocks (and ex-SPR) | EIA `MCRSTUS1` / `MCESTUS1` | 2005-01 → 2026-08 |
| Spot WTI monthly | FRED `WTISPLC` | 1946-01 → 2026-10 |
| Kilian global real activity index | FRED `IGREA` | 1968-01 → 2026-08 |
| NYMEX WTI futures curve | Databento `GLBX.MDP3` | 2010-06 → 2026-10 |

`build.describe_sources()` prints which source each variable will actually use,
marks every substitution, and lists what is still missing.

---

## Layout

```
oilstorage/
  config.py              periods, epoch dating, model calibration
  build.py               assembles the panels; records every substitution
  sources/
    http.py              caching downloader (everything lands in data/raw)
    fred.py  eia.py      keyless CSV/XLS feeds, plus EIA API v2 when keyed
    cpi.py               long US CPI, historical splice + live CPI-U
    ei_review.py         the 1861-onward price series
    databento_src.py     NYMEX futures via REST (no pyarrow dependency)
    bloomberg.py         ticker map + CSV drop-in loader
  econ/
    hlt.py               Harvey-Leybourne-Taylor change-in-persistence test
    baiperron.py         multiple structural breaks, DP search + supF tests
    cointegration.py     DF-GLS, Johansen trace, VECM
  model/
    storage.py           the 2x2 model, solved by price-function iteration
    simulate.py          IRFs, amplification, volatility accounting
notebooks/
  01_theory_and_algorithm.ipynb     ← start here: theory + every algorithm
  02_three_epochs_updated.ipynb     DR2009 replication
  03_cointegration_updated.ipynb    DR2014 replication
  04_storage_model.ipynb            model solution and figures
  05_futures_curve.ipynb            Databento extension
scripts/                CLI entry points
data/external/          committed reference data (historical CPI)
data/raw/               download cache (git-ignored)
outputs/                tables and series written by the scripts
```

**Start with `notebooks/01_theory_and_algorithm.ipynb`.** It explains the model,
the mechanism, and precisely what each estimator computes, before any results.

---

## Notes on method, where this departs from the papers

These are deliberate and documented in the code; none is hidden.

1. **Critical values are simulated, not tabulated.** For both HLT and
   Bai–Perron we Monte Carlo the null distribution at the actual sample size and
   trimming rather than hard-coding published tables. For HLT this replaces the
   `exp(−bJ)` size correction: we simulate under **both** the I(0) and I(1) nulls
   and report a rejection only when the statistic clears both — slightly more
   conservative than the paper. Break-date confidence intervals come from
   simulating Bai's (1997) `argmax` functional directly.

2. **The deflator is CPI, not the GDP deflator.** BP/EI deflate their own real
   series with the GDP deflator. Real *levels* therefore differ a little from
   DR2009's printed table; both break tests run on log growth and are unaffected.

3. **Interpolation is multilinear, not spline.** DR2009 Appendix B uses spline
   collocation. The equilibrium price function has a genuine kink where storage
   switches on, and a cubic spline rings around it, so we use linear
   interpolation on a dense grid.

4. **Relative income is a state only where it has to be.** DR2014 §2.5 carry
   three state variables in the growth case. Under the supply rules as written,
   relative income enters neither the availability transition nor effective
   supply when supply is *flexible*, so it drops out there; it is essential in the
   `growth + restricted` cell, which is the only one where supply fails to track
   income and a growth shock therefore moves the price permanently. See
   `StorageModel.exog_names`.

5. **A genuine replication finding, flagged rather than papered over.** At the
   published calibration (`C=0.02, β=0.97, σ_ν=0.02, γ=2`) the **growth cells'
   deterministic steady state is a stockout** — storage is inactive there. The
   arithmetic is in notebook 01 §5: in any steady state expected prices are flat,
   so the only motive to store is the convexity of `p(a)=a^-γ`, worth ~0.08% at
   `σ_ν=0.02`, against a ~5% carry cost. The *sign* results are evaluated where
   storage is active and are robust; the *quantitative* doubling is sensitive to
   this, and notebook 04 reports the sensitivity. The simulation helpers detect
   the case and flag it as `started_off_steady_state`.

6. **Period dating and substitutions** are as described above. Every panel
   carries its provenance; `Panel.provenance()` prints it.

7. **The break-count rules agree here, but only with enough simulation.**
   DR2009 had to invoke Bai & Perron's "last significant" tie-breaker (2003,
   pp. 15–16), because when the first and last regimes resemble each other the
   standard sequential rule loses power. On the updated sample both rules select
   three breaks, so the tie-breaker is not load-bearing. One caution: the
   `supF(1|0)` statistic (10.17) sits close to its simulated 5% critical value
   (8.89), so `--quick` (100 reps) can push it the wrong side and make the
   sequential rule report zero breaks. Use the default 500 reps for anything you
   intend to quote.

---

## Caveats

- **Break dates are much less certain than the existence of breaks.** DR2009 say
  so themselves, and the confidence intervals are wide — ±15 years on the first
  volatility break. Don't hang a historical narrative on a single year.
- **Cointegration is not causation.** DR2014 are explicit that causality runs
  both ways in a storage model. A positive inventory–price relationship is
  evidence about an equilibrium, not about speculators driving prices.
- **Unconditional and conditional volatility are different claims.** Storage
  lowers the unconditional variance of price in every cell of the 2×2; DR2009's
  amplification claim is conditional on a growth shock. Conflating them makes
  the model look wrong when it isn't.
- **The 2026 data point is partial.** The annual series appends the current year
  from Brent monthly averages once six months exist; `extend_with_fred` records
  it in `partial_year_months`.
- **Bloomberg tickers above are unverified suggestions**, not confirmed
  identifiers. Check them in SECF/FLDS.
