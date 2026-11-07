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
