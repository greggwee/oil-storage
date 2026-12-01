# Bouchouev first: what Dvir–Rogoff adds to the squeeze model

**Start from Bouchouev's squeeze model as the baseline, and add only the
Dvir–Rogoff insights that survived the audit (`replication-audit.md`), one at a
time, keeping each only if it improves out-of-sample accuracy.**

*Editorial note, 2026-11-30, after the results: an earlier study that nested
Bouchouev inside a two-boundary Dvir–Rogoff model was removed from the repo.
References to it below were replaced, and the flow factor's own gain (E1 against
B0) is now measured by this script. No hypothesis, test or rule in sections 1–4
changed.*

Reproduce with:

```bash
python scripts/run_extensions.py
```

Code: `oilstorage/model/extensions.py`. Tests: `tests/test_extensions.py`.

---

## 1. The framework

Bouchouev's eq. (3.12) prices the front spread as the relative probability of
an upside versus a downside squeeze, net of carry:

```
spread = a_low · p(x_T = x_min) − a_high · p(x_T = x_max) − C
```

where `p` is the forecast density of inventories at the pricing horizon. The
formula holds for **any** forecast density. In the book the forecast comes from
a one-factor mean-reverting (OU) process with constant uncertainty.

So every Dvir–Rogoff insight enters in the same place, **as a better forecast of
where inventories will be**: a better forecast mean, or a better forecast
uncertainty. The squeeze sizes and carry (`a_low`, `a_high`, `C`) are then
fitted on the training window exactly as in the baseline
(`squeeze.fit_boundary_curve`).

## 2. Which Dvir–Rogoff insights are carried over

From `replication-audit.md`:

| Dvir–Rogoff finding | Status after the audit | Used as |
|---|---|---|
| Restricted supply makes inventory changes persistent: when production cannot respond, a supply–demand imbalance lasts as long as the demand shock, so a draw this week predicts a draw next week | the mechanism holds in their model; in the data, weekly flow persistence at Cushing is 0.55 (HAC t 11.5, 2011–2018) | **E1** flow factor |
| Prices depend on the demand (income) state, given inventories; a transitory demand shock is expected to reverse | holds in their model; never tested in spread space | **E2** demand state |
| Volatility comes in regimes | the audit's most robust finding | **E3** time-varying uncertainty |
| Equilibrium inventory depends on the state | structural result | folded into E2: the demand state moves expected inventories |
| Supply regimes switch the spread–inventory relation | not testable at Cushing: futures data start in 2010, too few independent regime windows | not pursued |
| Persistence epochs; the cointegration evidence | do not hold up | not used |

## 3. The extensions (fixed before any result was seen)

All processes are fitted on 2011–2018 only. Utilisation `x` is Cushing stocks over
their expanding maximum (`build.spread_panel`), weekly.

- **B0, Bouchouev's baseline.** `x` follows an AR(1) (discretised OU); forecast
  uncertainty is constant.
- **E1, supply rigidity (flow).** `x(t+1) = x(t) + f(t+1)`, with
  `f(t+1) = c + φ f(t) − κ x(t) + e`. Its gain over B0 is reported; it is the
  base the next two build on.
- **E2, the demand state.** Add `d`, Midwest (PADD 2) refinery crude input. Those
  refineries draw on Cushing. `d` is the four-week average as a percentage deviation
  from the mean of the same calendar week over the previous five years (trailing
  only). The process becomes three-dimensional:

  ```
  f(t+1) = c + φ f(t) − κ x(t) + δ d(t) + e1
  d(t+1) = ρ d(t) + e2
  ```

  Dvir–Rogoff's reading: high demand relative to normal draws inventories
  (`δ < 0`), and because the demand shock is transitory (`ρ < 1`) the draw is
  expected to fade.
- **E3, volatility regimes.** Forecast uncertainty is scaled by
  `s(t)`: the trailing 26-week root-mean-square of E1's one-step residuals,
  divided by its training-window value. Regimes of high inventory volatility
  widen the forecast density, which raises both squeeze probabilities.
- **E4, all three together** (E1 + E2 + E3). Reported; no separate verdict.

Linear counterparts are reported beside every squeeze model: OLS of the spread
on the level, the four-week flow, and then `d` and `s`. In an earlier exploratory
run (before this pre-registration), the linear model with level and flow beat both
the one- and two-factor squeeze models, so any extension should be judged against
it as well.

## 4. Evaluation (fixed before any result was seen)

- **Windows.** Fit on 2011–2018. Score on 2019–2022. Report 2023–2026 without a
  verdict: that window is dominated by the 2026 backwardation with Cushing near
  30 million barrels, and whether that is "low" depends on the capacity proxy.
- **Horizon.** Primary: four weeks. Secondary: 13 weeks. Four weeks is chosen
  knowing that, in the earlier exploratory one- vs two-factor comparison, it was
  the only horizon where the flow's gain was robust. That choice is disclosed here
  as a researcher's degree of freedom.
- **Metric.** Out-of-sample R², benchmarked against the 2019–2022 mean.
- **Gain test.** The gain of each extension over E1 at four weeks, with a 90%
  moving-block bootstrap interval (13-week blocks, 4,000 draws). The gain is
  also reported with March–June 2020 left out.
- **Tails.** Mean absolute error on test weeks whose absolute spread exceeds the
  training window's 90th percentile. Reported; no verdict.

**Verdict rule, for E2 and E3.** Both parts must pass.

- (a) **Mechanism.** The Dvir–Rogoff channel is present in the inventory data
  on the training window.
  - E2: `δ < 0` with a HAC |t| > 2 in the flow equation.
  - E3: regressing the squared four-week forecast error of E1 on `s(t)²` gives a
    slope > 0 with a HAC t > 2.
- (b) **Accuracy.** The four-week out-of-sample gain over E1 is positive, and its
  90% interval excludes zero.

**Verdicts:**

| (a) mechanism | (b) accuracy | verdict |
|---|---|---|
| passes | passes | SUPPORTED |
| passes | fails | MECHANISM ONLY: present in inventories, not priced usefully |
| fails | either | NOT SUPPORTED |

**Secondary demand measures.** US refinery crude input, US total products supplied,
and the cyclical part of US industrial production (Dvir–Rogoff's own income
variable; monthly, lagged six weeks for publication). These are reported, with no
verdict, to show whether E2's result depends on the choice of measure.

---

## 5. Results

Everything above was written before the script was run. The only later changes
are the reference edits described in the note at the top.

### The base: supply rigidity (E1 against Bouchouev's B0)

The flow factor raises four-week out-of-sample R² from 0.252 to 0.326: a gain of
+0.074, 90% interval (+0.040, +0.151). Without spring 2020 the gain is +0.085.
This is the one Dvir–Rogoff insight that clearly improves the model, and the base
for what follows.

### Verdicts

| extension | (a) mechanism, 2011–2018 | (b) four-week gain over E1, 2019–2022 | verdict |
|---|---|---|---|
| E2, demand state (PADD 2 refinery runs) | δ = −0.00022, HAC t = −1.16: right sign, not significant | +0.019, 90% interval (−0.017, +0.039); −0.005 without spring 2020 | **NOT SUPPORTED** |
| E3, volatility regimes | slope +0.00066, HAC t = +0.60 | −0.010, interval (−0.063, +0.003) | **NOT SUPPORTED** |

### Accuracy

Squeeze models (Bouchouev's eq. 3.12 with each inventory forecast), out-of-sample R²:

| model | 4 weeks | 4 weeks, without spring 2020 | 13 weeks | 2023–26 (4 weeks) |
|---|---|---|---|---|
| B0, Bouchouev's one factor | 0.252 | 0.353 | 0.309 | −0.174 |
| E1, + flow | 0.326 | 0.438 | 0.361 | −0.128 |
| E2, + PADD 2 demand | 0.345 | 0.433 | 0.387 | −0.137 |
| E3, + volatility regimes | 0.316 | 0.406 | 0.342 | −0.207 |
| E4, all three | 0.320 | 0.395 | 0.346 | −0.211 |
| *secondary:* E2 with US refinery input | 0.318 | 0.356 | 0.299 | −0.136 |
| *secondary:* E2 with US products supplied | 0.330 | 0.436 | 0.369 | −0.129 |
| *secondary:* E2 with US industrial production | **0.364** | **0.512** | **0.423** | −0.126 |

Linear counterparts: level + flow gives 0.396. Adding PADD 2 demand, the
volatility scale or both changes it by at most 0.004, and never upward by more
than rounding.

Tails: on the 40 test weeks with |spread| ≥ $1.10 (the training 90th percentile),
mean absolute errors are B0 1.85, E1 1.67, E2 1.67, E3 1.74, E4 1.74, and linear
1.64. No extension improves the extreme weeks.

### Exploratory: industrial production

*Added after the results above were seen; not part of any verdict.*

Industrial production is Dvir–Rogoff's own income variable. It is the only
demand measure whose gain cleared zero: +0.038 at four weeks, interval (+0.018,
+0.087), and +0.074 without spring 2020. How far to trust it:

- **For:** it survives a correction for having tried four demand measures (lower
  bound of a 97.5% interval: +0.013). It also helps at 13 weeks (+0.062, interval
  +0.021 to +0.117), where the squeeze model with it (0.423) is the first squeeze
  variant to beat the linear benchmark (0.396).
- **Against:** the mechanism is weak in the training window (δ HAC t = −1.73). The gain sits
  in 2021 (+0.233) and 2022 (+0.151), against −0.029 in 2019 and +0.011 in 2020, so it is mostly
  one episode: the post-pandemic demand recovery and 2022. In linear form it adds
  +0.027 with an interval that includes zero. It does nothing for 2023–26.

So it is a hypothesis for the next test, not a result. The way to confirm it is
to fix the specification now and score it on data that has not been used.

### What Dvir–Rogoff adds to Bouchouev

1. **Supply rigidity, through persistent flows.** It is still the one Dvir–Rogoff
   insight that robustly improves Bouchouev's model.
2. **The demand state, measured weekly at refineries, does not.** Refinery runs
   relative to normal do not significantly predict Cushing flows once the flow
   itself is known, and they barely move the spread fit. One reading: weekly flows
   already carry the demand information that reaches Cushing, which is the
   supply-rigidity mechanism again.
3. **Volatility regimes do not translate to the weekly inventory forecast.**
   Dvir–Rogoff's regimes are decades-long features of annual prices. Trailing
   26-week inventory-shock volatility does not predict forecast errors at Cushing,
   and widening the squeeze density with it makes the fit worse.
4. **The macro income cycle is the open lead.** It is Dvir–Rogoff's own variable,
   and it helped exactly where their model says the income state matters most. That
   rests on one episode and one specification found after the fact.

### Limits

- Capacity is a proxy: the most Cushing has held to date (the expanding
  maximum), not EIA's working-capacity series.
- The spread is priced from same-week inventories, which EIA publishes the
  following Wednesday. So this is a pricing relation, not a trading forecast.
- There is one test window, and 2019–2022 includes the 2020 collapse.
- E3's scale is undefined for the first 27 weeks of the panel (2011) and is set to 1
  there.
- The demand gaps are measured against a trailing five-year norm, so a trend in
  demand shows up as a persistent positive gap (PADD 2 averages +3.8%). The
  constant in the demand equation absorbs it.
