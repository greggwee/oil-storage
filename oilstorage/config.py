"""Paths, period definitions and model calibration.

Period dating follows Dvir & Rogoff.  The 2009 paper ("Three Epochs of Oil")
estimates break dates in the annual real price series; the 2014 paper
("Demand effects and speculation in oil markets") uses those dates to split the
monthly sample into a flexible-supply and a restricted-supply regime.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw"
EXTERNAL = DATA / "external"
OUTPUTS = ROOT / "outputs"

for _p in (RAW, EXTERNAL, OUTPUTS):
    _p.mkdir(parents=True, exist_ok=True)


def load_dotenv_if_present() -> None:
    """Load ``.env`` from the repo root, without overriding real env vars."""
    try:
        from dotenv import load_dotenv
    except ImportError:  # pragma: no cover
        return
    env = ROOT / ".env"
    if env.exists():
        load_dotenv(env, override=False)


def api_key(name: str) -> str | None:
    """Fetch an API key from the environment (keys are whitespace tolerant)."""
    load_dotenv_if_present()
    val = os.environ.get(name)
    return val.strip() if val else None


# ---------------------------------------------------------------------------
# Dvir & Rogoff (2009) epoch dating, annual real price series
# ---------------------------------------------------------------------------

#: Break dates estimated in DR2009 Table 2 (persistence) and Table 3 (volatility).
DR2009_PERSISTENCE_BREAKS = {"first": 1877, "second": 1972}
DR2009_VOLATILITY_BREAKS = [1878, 1934, 1972]

#: Sub-samples used to run the single-break HLT test twice (DR2009 Table 2).
DR2009_HLT_SAMPLES = {
    # (start, end, direction tested in the paper)
    "early": (1861, 1965, "I(1)->I(0)"),
    "late": (1881, None, "I(0)->I(1)"),  # None => through end of data
}

#: The four epochs implied by the volatility breaks.
DR2009_EPOCHS = [
    ("I", 1861, 1877),
    ("II", 1878, 1933),
    ("III", 1934, 1971),
    ("IV", 1972, None),
]


# ---------------------------------------------------------------------------
# Dvir & Rogoff (2014) monthly sub-samples
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Regime:
    """One of the two supply regimes estimated in DR2014."""

    name: str
    label: str
    start: str
    end: str | None
    #: Expected signs of the cointegrating vector g = (g1..g4) on
    #: (storage, availability, income, price) with g1 normalised to +1.
    expected_signs: tuple[int, int, int, int]

    def slice(self):
        return slice(self.start, self.end)


#: Period I: US market, supply flexible (Texas Railroad Commission era).
#: Storage co-moves with availability (g2<0) but falls with income and price
#: (g3>0, g4>0).
PERIOD_I = Regime(
    name="I",
    label="Flexible supply (US, 1931-1972)",
    start="1931-01",
    end="1972-12",
    expected_signs=(+1, -1, +1, +1),
)

#: Period II: global market, supply restricted.  Storage now rises with income
#: and price (g3<0, g4<0) -- the speculative-storage prediction.
PERIOD_II = Regime(
    name="II",
    label="Restricted supply (global, 1975-present)",
    start="1975-01",
    end=None,
    expected_signs=(+1, -1, -1, -1),
)

REGIMES = (PERIOD_I, PERIOD_II)

COINT_VARS = ("storage", "availability", "income", "price")


# ---------------------------------------------------------------------------
# Storage-model calibration (DR2014 footnote 8)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Calibration:
    """Baseline calibration from Dvir & Rogoff (2014), footnote 8."""

    gamma: float = 2.0      # inverse demand elasticity; -1/gamma = -0.5
    C: float = 0.02         # per-barrel storage cost
    beta: float = 0.97      # discount factor
    mu: float = 0.02        # trend income growth rate
    rho: float = 0.60       # AR(1) income persistence
    phi: float = 0.45       # growth-shock persistence
    sigma_eps: float = 0.10 # sd of AR(1) income shock
    sigma_nu: float = 0.02  # sd of growth shock
    Zbar: float | None = None  # effective supply capacity; default exp(mu)

    def __post_init__(self):
        if self.Zbar is None:
            import math
            object.__setattr__(self, "Zbar", math.exp(self.mu))

    @property
    def demand_elasticity(self) -> float:
        return -1.0 / self.gamma


BASELINE = Calibration()

#: The calibration DR2009's Figures 6-8 are actually drawn with -- which is not
#: quite what DR2009's footnote 28 says.  The footnote reports demand elasticity
#: -0.2, persistence 0.5, shock sd 0.01 and capacity 1.3.  The figures agree on
#: capacity (production starts at 1.30) and on the background shock sd (the
#: long-run no-storage volatility of 0.0158 is 2 * 0.01 * E|N(0,1)|), but:
#:
#: * every price is consistent with gamma = 2, i.e. elasticity -0.5, not -0.2:
#:   the baseline price of 0.615 is 1.275^-2 and the stockout price at a = 0.5
#:   is 4 = 0.5^-2;
#: * production converges to 1.103 after the shock, which needs persistence
#:   0.45 (1.3 * exp(-0.09/0.55)); 0.5 would give 1.086;
#: * the "three standard deviation" shock is 0.09 in the growth rate
#:   (availability falls from 1.30 / e^0.02 to 1.30 / e^0.11 = 1.165), which is
#:   nine standard deviations at the stated 0.01.
#:
#: Use this, not :data:`BASELINE`, to reproduce DR2009 Section 5.  With it the
#: solver matches Figure 6's availability, price and production paths and the
#: shape of Figure 8.  The storage spike is the one place the two persistence
#: values pull apart: the paper shows 0.021, 0.013, 0.0065; persistence 0.45
#: gives 0.016, 0.011, 0.003 and 0.5 gives 0.020, 0.014, 0.007.  So no single
#: value reproduces every panel, and the figure sits between the two.
DR2009_FIGURES = Calibration(
    gamma=2.0, C=0.02, beta=0.97, mu=0.02, phi=0.45, sigma_nu=0.01, Zbar=1.3
)

#: The growth-rate shock DR2009 apply in Figures 6-8, in levels of ``mu``.
DR2009_SHOCK = 0.09

#: Calibration for the integrated, two-boundary model.  It departs from Dvir
#: and Rogoff in the one way Bouchouev's critique demands: demand elasticity is
#: -0.1 rather than -0.5.  At that elasticity only the elasticity bounds their
#: model's storage (a fifth to a half of a period's supply in steady state; see
#: ``scripts/run_model.py`` part C), so it is paired with a capacity,
#: :data:`INTEGRATED_XMAX`.  Shock sizes are scaled down so that price volatility
#: stays in a sensible range at the steeper demand curve, and the storage cost is
#: lower so that inventories are held in normal times rather than only in
#: transitions.  It is an illustrative calibration chosen so that both
#: boundaries are visited, not an estimate.
INTEGRATED = Calibration(
    gamma=10.0, C=0.005, beta=0.97, mu=0.02, rho=0.60, phi=0.45,
    sigma_eps=0.03, sigma_nu=0.01,
)

#: Effective storage capacity for :data:`INTEGRATED`, as a share of one period's
#: trend supply.
INTEGRATED_XMAX = 0.12
