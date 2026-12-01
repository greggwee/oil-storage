"""The extended commodity storage model of Dvir & Rogoff, solved numerically.

The model in one page
---------------------
Risk-neutral arbitrageurs can carry oil forward at cost ``C`` per barrel but
cannot hold negative stocks.  Availability is what has been extracted and not
yet burned (DR2014 eq. 1)::

    A_t = X_{t-1} + Z_t  =  Q_t + X_t

Demand is homogeneous of degree zero in (consumption, income), so only the
consumption-to-income ratio matters.  Writing lowercase for quantities
normalised by income ``Y_t``, inverse demand is CES (eq. 5)::

    P_t = q_t^-gamma = (a_t - x_t)^-gamma ,      -1/gamma = demand elasticity

Interior equilibrium is the no-arbitrage condition (eq. 13/20)::

    (a_t - x_t)^-gamma = beta * E_t[P_{t+1}] - C         if x_t > 0
    P_t = a_t^-gamma                                      if x_t = 0 (stockout)

What DR add to the canonical model is an explicit income process, in two
flavours, crossed with two supply regimes -- a 2x2 design.

**Demand.**  ``"ar1"``: income is stationary around a deterministic trend
``Ybar_t`` growing at ``mu``, with ``log y_{t+1} = rho log y_t + eps`` for
``y = Y/Ybar`` (eq. 6).  Business cycles in a mature economy.  ``"growth"``:
income has a *stochastic trend*, ``Y_{t+1} = exp(mu_{t+1}) Y_t`` with
``mu_{t+1} = (1-phi) mubar + phi mu_t + nu`` (eqs. 7-8).  Persistent growth
shocks, as in a fast-industrialising economy.

**Supply.**  Production is chosen one period ahead, so ``Z_{t+1}`` depends on
information at ``t``.  ``"restricted"``: output tracks *technology*, i.e. the
deterministic trend ``Ybar_t``, and ignores demand entirely (eq. 10) --
suppliers sit at installed capacity and nobody is obliged to accommodate a
demand increase.  ``"flexible"``: output moves with expected income (eqs.
11-12), which is what a competitive fringe or an activist regulator (the Texas
Railroad Commission) delivers.

Why the cross matters, and why relative income is a state
---------------------------------------------------------
In the canonical model storage *damps* shocks: buy when plentiful, sell when
scarce.  That survives under ``ar1`` demand -- a positive income shock is
expected to decay, so future prices are expected to be lower than today's, and
arbitrageurs sell into the spike.

The ``growth`` + ``restricted`` cell is the paper's headline, and its mechanism
runs through ``y = Y/Ybar``.  A positive growth shock raises the *level* of
income permanently, but supply is tied to the deterministic trend, so ``y``
jumps and never comes back: effective supply ``Zbar/y`` is permanently lower,
effective availability is permanently lower, and the price is permanently
higher.  Because ``mu`` is autocorrelated the transition is spread over several
periods, so the price is expected to go on rising *relative to its current,
post-shock level*.  That is what tips the arbitrageur's calculation: the
prospect of higher future prices beats the drop induced by today's higher
price, storage rises into a price increase, and it *amplifies* rather than
damps.  DR2009 reconcile high persistence with high volatility this way, and
DR2014 look for it in the sign of the inventory-price relationship.

Note that ``log y`` is a random walk under ``growth`` demand, so this state is
not stationary.  DR2014 (Section 2.5) carry it as a third state variable
regardless; we grid it over a bounded range, which makes the solution a local
approximation around ``y = 1``.  :attr:`StorageModel.exog_names` reports which
states a given cell actually needs -- only ``growth`` + ``restricted`` needs
all three, because that is the only cell where supply fails to track income.

State space and transitions
---------------------------
Effective availability ``a`` plus the exogenous states each cell requires::

    cell                      exogenous states
    ar1    + restricted       (log_y,)
    ar1    + flexible         (log_y,)
    growth + flexible         (mu,)
    growth + restricted       (mu, log_y)

Transitions::

    ar1:     log y' = rho log y + eps' ,  Y'/Y = exp(mu + (rho-1) log y + eps')
    growth:  mu'    = (1-phi) mubar + phi mu + nu' ,  Y'/Y = exp(mu')
             log y' = log y + mu' - mubar
    always:  a' = (x + z') / (Y'/Y)

and effective supply ``z' = Z_{t+1}/Y_t``, evaluated at the **current** state
because production is set a period ahead::

    ar1    + restricted:  Zbar / y                          (eq. 10)
    ar1    + flexible:    Zbar * y^(rho-1)                   (eq. 11)
    growth + restricted:  Zbar / y                           (eq. 10)
    growth + flexible:    Zbar * exp((1-phi)mubar + phi mu)   (eq. 12)

Solution method
---------------
Commodity storage models have no closed form -- the non-negativity constraint
is a complementarity condition -- so we follow Gustafson (1958) and iterate on
the equilibrium price function (DR2009 Appendix B uses spline collocation):

1. Grid over ``(a, exog)``.  Start from the no-storage price ``p = a^-gamma``.
2. At each node solve the scalar root problem for ``x`` in ``[0, a)``::

       (a - x)^-gamma  =  beta * E[p_k(a', exog')] - C

   The left side rises in ``x`` (storing leaves less to consume now) and the
   right side falls in ``x`` (storing leaves more available later), so the
   crossing is unique and bisection is safe.  Where the right side already sits
   below the left at ``x = 0``, nobody stores: that is the stockout.
3. Set ``p_{k+1} = (a - x)^-gamma`` and repeat to convergence.

Expectations use Gauss-Hermite quadrature over the single shock.  The
interpolation is multilinear, and exploits a structural shortcut: the
*exogenous* coordinates of the quadrature query points are fixed by the
transition rules and never change, either across bisection steps or across
outer iterations.  So the exogenous interpolation weights are precomputed once,
collapsing each iteration's work to one matrix product plus 1-D interpolation
in ``a`` on a uniform grid.  That is what makes the three-state cell tractable
in pure NumPy.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..config import BASELINE, Calibration

__all__ = ["StorageModel", "Solution", "solve"]

DEMAND_PROCESSES = ("ar1", "growth")
SUPPLY_REGIMES = ("restricted", "flexible")


def _gauss_hermite(n: int, sigma: float) -> tuple[np.ndarray, np.ndarray]:
    """Nodes and probability weights for a ``N(0, sigma^2)`` shock."""
    x, w = np.polynomial.hermite_e.hermegauss(n)
    return x * sigma, w / w.sum()


def _linear_weights(grid: np.ndarray, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Indices and weights for linear interpolation, clamped at the edges."""
    n = grid.size
    if n == 1:
        z = np.zeros(pts.shape, dtype=int)
        return z, z, np.zeros_like(pts)
    idx = np.clip(np.searchsorted(grid, pts) - 1, 0, n - 2)
    lo, hi = grid[idx], grid[idx + 1]
    frac = np.clip((pts - lo) / (hi - lo), 0.0, 1.0)
    return idx, idx + 1, frac


def _interp_a(values: np.ndarray, a_grid: np.ndarray, a_query: np.ndarray) -> np.ndarray:
    """Interpolate column-wise in ``a`` with linear extrapolation outside.

    ``values`` is ``(n_a, n_col)``; ``a_query`` is ``(..., n_col)``.  Column
    ``j`` of ``values`` is evaluated at ``a_query[..., j]``.
    """
    n_a = a_grid.size
    da = a_grid[1] - a_grid[0]
    pos = (a_query - a_grid[0]) / da
    i0 = np.clip(np.floor(pos).astype(np.intp), 0, n_a - 2)
    frac = pos - i0  # <0 or >1 outside the grid => linear extrapolation
    cols = np.broadcast_to(
        np.arange(a_query.shape[-1], dtype=np.intp), a_query.shape
    )
    v0 = values[i0, cols]
    v1 = values[i0 + 1, cols]
    return v0 + frac * (v1 - v0)


@dataclass
class Solution:
    """Converged price and storage rules on the solution grid."""

    model: "StorageModel"
    a_grid: np.ndarray
    exog_grids: tuple[np.ndarray, ...]
    exog_names: tuple[str, ...]
    price: np.ndarray      # shape (n_a, *exog dims)
    storage: np.ndarray
    iterations: int
    error: float
    converged: bool

    # -- interpolated rules -------------------------------------------------

    def _eval(self, values: np.ndarray, a, **exog) -> np.ndarray:
        a = np.atleast_1d(np.asarray(a, dtype=float))
        pts = [a]
        for name in self.exog_names:
            if name not in exog:
                raise TypeError(f"missing exogenous state {name!r}")
            pts.append(np.atleast_1d(np.asarray(exog[name], dtype=float)))
        pts = np.broadcast_arrays(*pts)
        shape = pts[0].shape
        flat = values.reshape(values.shape[0], -1)

        # Multilinear weights over the exogenous grid for each query point.
        n_e = flat.shape[1]
        dims = [g.size for g in self.exog_grids]
        weight = np.zeros(shape + (n_e,))
        corners = [(0,), (1,)]
        per_dim = []
        for g, q in zip(self.exog_grids, pts[1:]):
            lo, hi, frac = _linear_weights(g, q)
            per_dim.append((lo, hi, frac))
        n_dim = len(dims)
        for mask in range(1 << n_dim) if n_dim else [0]:
            w = np.ones(shape)
            flat_idx = np.zeros(shape, dtype=np.intp)
            for d in range(n_dim):
                lo, hi, frac = per_dim[d]
                take_hi = (mask >> d) & 1
                w = w * (frac if take_hi else 1.0 - frac)
                flat_idx = flat_idx * dims[d] + (hi if take_hi else lo)
            np.add.at(
                weight.reshape(-1, n_e),
                (np.arange(w.size), flat_idx.ravel()),
                w.ravel(),
            )
        collapsed = np.einsum("...e,ae->a...", weight, flat)
        out = _interp_a(
            collapsed.reshape(flat.shape[0], -1),
            self.a_grid,
            np.broadcast_to(pts[0].ravel(), (1, pts[0].size)),
        )
        return out.reshape(shape)

    def price_at(self, a, **exog) -> np.ndarray:
        return np.maximum(self._eval(self.price, a, **exog), 1e-12)

    def storage_at(self, a, **exog) -> np.ndarray:
        a_arr = np.atleast_1d(np.asarray(a, dtype=float))
        out = self._eval(self.storage, a, **exog)
        upper = np.maximum(np.broadcast_to(a_arr, out.shape) - 1e-9, 0.0)
        if self.model.x_max is not None:
            upper = np.minimum(upper, self.model.x_max)
        return np.clip(out, 0.0, upper)

    # -- spreads: the model in Bouchouev's coordinates -----------------------

    def _expect_grid(self, fn) -> np.ndarray:
        """``E[fn(a', exog')]`` at every grid node, under the storage rule.

        ``fn(a, exog_dict)`` is evaluated at next period's state for each
        quadrature node.  Returns an array shaped like :attr:`price`.
        """
        m = self.model
        names = self.exog_names
        mesh = np.meshgrid(*self.exog_grids, indexing="ij")
        state = {n: g.ravel() for n, g in zip(names, mesh)}
        n_a = self.a_grid.size
        n_e = state[names[0]].size
        z = np.broadcast_to(np.asarray(m.effective_supply(state), dtype=float), (n_e,))
        x = self.storage.reshape(n_a, n_e)
        shocks, weights = _gauss_hermite(m.n_quad, m.shock_sd)
        out = np.zeros((n_a, n_e))
        for eps, w in zip(shocks, weights):
            shock = np.full(n_e, eps)
            nxt = m.exog_next(state, shock)
            g = np.broadcast_to(m.growth_factor(state, nxt, shock), (n_e,))
            a_next = (x + z[None, :]) / g[None, :]
            exog_next = {
                n: np.broadcast_to(nxt[n][None, :], (n_a, n_e)).ravel() for n in names
            }
            out += w * np.asarray(fn(a_next.ravel(), exog_next)).reshape(n_a, n_e)
        return out.reshape(self.storage.shape)

    def _upper_bound(self, upper_tol: float = 1e-6) -> float:
        """Storage at or above this counts as being at capacity."""
        x_max = self.model.x_max
        return np.inf if x_max is None else x_max * (1.0 - upper_tol)

    def _front_at(self, a, exog: dict, upper_tol: float = 1e-6):
        """Front spread ``p - E[p']`` and storage at arbitrary states.

        In the interior the spread is known exactly from the arbitrage
        condition, ``p - (p + cost)/beta``, so it is computed that way rather
        than interpolated: the spread jumps at the kinks where a boundary
        starts to bind, and interpolating across a kink would smear a squeeze
        into states where carry holds.  At a boundary, ``E[p']`` is smooth and
        is interpolated.
        """
        m = self.model
        p = self.price_at(a, **exog)
        x = self.storage_at(a, **exog)
        interior = (x > 1e-9) & (x < self._upper_bound(upper_tol))
        expected_next = self._eval(self._spread_grids()["expected_next"], a, **exog)
        carry = p - (p + m.storage_cost(x)) / m.cal.beta
        return np.where(interior, carry, p - expected_next), x

    def _spread_grids(self) -> dict[str, np.ndarray]:
        """Front and deferred spreads on the grid, computed once."""
        cache = self.__dict__.setdefault("_cache", {})
        if "expected_next" not in cache:
            cache["expected_next"] = self._expect_grid(lambda a, e: self.price_at(a, **e))
            cache["front"] = self.price - cache["expected_next"]
            cache["deferred"] = self._expect_grid(lambda a, e: self._front_at(a, e)[0])
        return cache

    def spread_at(self, a, *, which: str = "deferred", **exog) -> np.ndarray:
        """The model's time spread, positive in backwardation.

        ``which="front"``
            ``P(t) - E_t[P(t+1)]``: spot against the next contract.  In the
            interior this is pinned at minus the cost of carry by arbitrage; it
            moves only when a boundary binds *today*.
        ``which="deferred"`` (default)
            ``E_t[P(t+1)] - E_t[P(t+2)]``: the first contract against the
            second, viewed before either expires.  This is the counterpart of
            the M1 - M2 spread in the data, and it is a smooth function of
            inventories because it averages over whether a boundary will bind
            at the front contract's expiry.
        """
        if which == "front":
            a_arr = np.atleast_1d(np.asarray(a, dtype=float))
            return self._front_at(a_arr, {k: np.atleast_1d(v) for k, v in exog.items()})[0]
        if which == "deferred":
            return self._eval(self._spread_grids()["deferred"], a, **exog)
        raise ValueError("which must be 'front' or 'deferred'")

    def spread_decomposition(self, *, upper_tol: float = 1e-6) -> dict[str, np.ndarray]:
        """Split the deferred spread by what happens at the front expiry.

        Returns grids for the probability of a stockout (``pi_low``) and of
        hitting capacity (``pi_high``) next period, and the part of the deferred
        spread contributed by each case::

            deferred = low + high + interior
                     = pi_low * B_low + pi_high * B_high + pi_int * (-carry)

        which is Bouchouev's eq. (3.12) -- the spread as the probability of an
        upside squeeze, less the probability of a downside one, less carry --
        with the squeeze sizes ``B`` determined by the model instead of being
        Dirac masses.  ``upper_tol`` sets how close to ``x_max`` counts as full.
        """
        cap = self._upper_bound(upper_tol)

        def parts(a, e):
            f_next, x_next = self._front_at(a, e, upper_tol)
            return x_next <= 1e-9, x_next >= cap, f_next

        out = {
            "pi_low": self._expect_grid(lambda a, e: parts(a, e)[0].astype(float)),
            "pi_high": self._expect_grid(lambda a, e: parts(a, e)[1].astype(float)),
            "low": self._expect_grid(lambda a, e: (lambda l, h, f: f * l)(*parts(a, e))),
            "high": self._expect_grid(lambda a, e: (lambda l, h, f: f * h)(*parts(a, e))),
        }
        out["deferred"] = self._spread_grids()["deferred"]
        out["interior"] = out["deferred"] - out["low"] - out["high"]
        return out

    def utilisation(self, x) -> np.ndarray:
        """Storage as a share of capacity -- Bouchouev's inventory variable."""
        if self.model.x_max is None:
            raise ValueError("utilisation needs a capacity x_max")
        return np.asarray(x, dtype=float) / self.model.x_max

    def mean_exog(self) -> dict[str, float]:
        """The unconditional mean of each exogenous state."""
        return {n: self.model.exog_mean(n) for n in self.exog_names}

    def stockout_threshold(self, **exog) -> float:
        """Smallest ``a`` at which storage turns positive (the kink ``a*``)."""
        if not exog:
            exog = self.mean_exog()
        xs = self.storage_at(self.a_grid, **{k: np.full_like(self.a_grid, v) for k, v in exog.items()})
        positive = np.flatnonzero(xs > 1e-8)
        return float(self.a_grid[positive[0]]) if positive.size else float("inf")

    @property
    def stockout_share(self) -> float:
        """Share of grid nodes at which the non-negativity constraint binds."""
        return float((self.storage <= 1e-8).mean())


@dataclass
class StorageModel:
    """One cell of the 2x2: a demand process crossed with a supply regime."""

    demand: str = "ar1"
    supply: str = "restricted"
    cal: Calibration = BASELINE
    n_a: int = 120
    n_exog: int = 13
    n_quad: int = 7
    a_min: float = 0.35
    a_max: float = 2.40
    exog_span: float = 3.0     # grid half-width, in unconditional sd
    logy_span: float = 0.45    # half-width for log relative income when it is
                               # a random walk and has no unconditional sd
    #: Effective storage capacity -- the second boundary.  ``None`` reproduces
    #: Dvir and Rogoff's model, which has only ``x >= 0``.  With a capacity,
    #: storage is capped at ``x_max`` and anything beyond must be consumed, so
    #: the price is forced down: the mirror image of a stockout, and the
    #: tank-tops case Bouchouev insists oil models need (*Virtual Barrels*,
    #: sec. 3.2).  Capacity is in effective units, i.e. it grows with income.
    x_max: float | None = None
    #: Curvature of the storage cost.  The per-barrel cost is
    #: ``C + cost_convexity * u / (1 - u)`` with ``u = x / x_max``, so it rises
    #: without limit as storage approaches capacity, as in the book's eq. (3.4).
    #: Zero keeps Dvir and Rogoff's constant cost and a hard cap.
    cost_convexity: float = 0.0

    def __post_init__(self):
        if self.demand not in DEMAND_PROCESSES:
            raise ValueError(f"demand must be one of {DEMAND_PROCESSES}")
        if self.supply not in SUPPLY_REGIMES:
            raise ValueError(f"supply must be one of {SUPPLY_REGIMES}")
        if self.cost_convexity and self.x_max is None:
            raise ValueError("a convex storage cost needs a capacity x_max")

    def storage_cost(self, x: np.ndarray) -> np.ndarray:
        """Marginal cost of carrying a barrel, given the amount stored."""
        x = np.asarray(x, dtype=float)
        if not self.cost_convexity:
            return np.full_like(x, self.cal.C)
        u = np.clip(x / self.x_max, 0.0, 1.0 - 1e-12)
        return self.cal.C + self.cost_convexity * u / (1.0 - u)

    # -- which states this cell needs ---------------------------------------

    @property
    def exog_names(self) -> tuple[str, ...]:
        if self.demand == "ar1":
            return ("log_y",)
        # growth: mu is always a state; relative income matters only when
        # supply is pinned to the deterministic trend rather than to income.
        return ("mu", "log_y") if self.supply == "restricted" else ("mu",)

    @property
    def shock_sd(self) -> float:
        return self.cal.sigma_eps if self.demand == "ar1" else self.cal.sigma_nu

    def exog_mean(self, name: str) -> float:
        if name == "mu":
            return self.cal.mu
        return 0.0  # log relative income, i.e. y = 1

    def exog_sd(self, name: str) -> float:
        if name == "mu":
            return self.cal.sigma_nu / np.sqrt(1.0 - self.cal.phi ** 2)
        if self.demand == "ar1":
            return self.cal.sigma_eps / np.sqrt(1.0 - self.cal.rho ** 2)
        return np.nan  # random walk: no unconditional sd

    def exog_grids(self) -> tuple[np.ndarray, ...]:
        grids = []
        for name in self.exog_names:
            sd = self.exog_sd(name)
            half = self.logy_span if not np.isfinite(sd) else self.exog_span * sd
            m = self.exog_mean(name)
            grids.append(np.linspace(m - half, m + half, self.n_exog))
        return tuple(grids)

    # -- transitions --------------------------------------------------------

    def exog_next(self, state: dict[str, np.ndarray], shock: np.ndarray) -> dict[str, np.ndarray]:
        """Next-period exogenous states."""
        out: dict[str, np.ndarray] = {}
        if self.demand == "ar1":
            out["log_y"] = self.cal.rho * state["log_y"] + shock
            return out
        mu_next = (1.0 - self.cal.phi) * self.cal.mu + self.cal.phi * state["mu"] + shock
        out["mu"] = mu_next
        if "log_y" in state:
            # Y'/Ybar' = exp(mu' - mubar) * Y/Ybar  (eq. 9): a random walk.
            out["log_y"] = state["log_y"] + mu_next - self.cal.mu
        return out

    def growth_factor(
        self,
        state: dict[str, np.ndarray],
        state_next: dict[str, np.ndarray],
        shock: np.ndarray,
    ) -> np.ndarray:
        """``Y_{t+1}/Y_t``, which deflates effective availability."""
        if self.demand == "ar1":
            return np.exp(
                self.cal.mu + (self.cal.rho - 1.0) * state["log_y"] + shock
            )
        return np.exp(state_next["mu"])

    def effective_supply(self, state: dict[str, np.ndarray]) -> np.ndarray:
        """``z' = Z_{t+1}/Y_t``, set one period ahead from the CURRENT state."""
        Z = self.cal.Zbar
        if self.supply == "restricted":
            # Output tracks technology (the deterministic trend), so effective
            # supply falls one-for-one with income relative to trend.
            log_y = state.get("log_y")
            if log_y is None:
                return np.asarray(Z, dtype=float)
            return Z * np.exp(-log_y)
        if self.demand == "ar1":
            return Z * np.exp((self.cal.rho - 1.0) * state["log_y"])
        return Z * np.exp(
            (1.0 - self.cal.phi) * self.cal.mu + self.cal.phi * state["mu"]
        )

    # -- the solver ---------------------------------------------------------

    def solve(
        self, *, tol: float = 1e-9, max_iter: int = 600, bisect: int = 60,
        verbose: bool = False,
    ) -> Solution:
        cal = self.cal
        names = self.exog_names
        a_grid = np.linspace(self.a_min, self.a_max, self.n_a)
        grids = self.exog_grids()
        dims = tuple(g.size for g in grids)
        n_e = int(np.prod(dims))
        n_q = self.n_quad
        shocks, qweights = _gauss_hermite(n_q, self.shock_sd)

        # Flatten the exogenous grid into n_e nodes.
        mesh = np.meshgrid(*grids, indexing="ij")
        state = {n: m.ravel() for n, m in zip(names, mesh)}                 # (n_e,)

        # Effective supply is a function of the CURRENT state only.
        z_now = np.broadcast_to(
            np.asarray(self.effective_supply(state), dtype=float), (n_e,)
        ).copy()                                                            # (n_e,)

        # Quadrature-expanded next states and growth factors: (n_e, n_q).
        state_q = {n: np.repeat(v[:, None], n_q, axis=1) for n, v in state.items()}
        shock_q = np.broadcast_to(shocks[None, :], (n_e, n_q))
        next_q = self.exog_next(state_q, shock_q)
        g_q = self.growth_factor(state_q, next_q, shock_q)                  # (n_e, n_q)

        # Fixed multilinear weights mapping the n_e price nodes onto each of the
        # n_e * n_q query points' exogenous coordinates.  Built once.
        n_pts = n_e * n_q
        W = np.zeros((n_pts, n_e))
        per_dim = [
            _linear_weights(g, next_q[n].ravel()) for g, n in zip(grids, names)
        ]
        rows = np.arange(n_pts)
        for mask in range(1 << len(dims)):
            w = np.ones(n_pts)
            flat_idx = np.zeros(n_pts, dtype=np.intp)
            for d, (lo, hi, frac) in enumerate(per_dim):
                take_hi = (mask >> d) & 1
                w = w * (frac if take_hi else 1.0 - frac)
                flat_idx = flat_idx * dims[d] + (hi if take_hi else lo)
            np.add.at(W, (rows, flat_idx), w)

        A = a_grid[:, None]
        spot = np.broadcast_to(A ** (-cal.gamma), (self.n_a, n_e)).copy()
        z_q = np.broadcast_to(z_now[:, None], (n_e, n_q))

        price = spot.copy()
        for it in range(1, max_iter + 1):
            # Collapse the exogenous dimension once per iteration: column
            # (e, q) of Pq is the price function in a, at that query's
            # next-period exogenous state.
            Pq = price @ W.T                                   # (n_a, n_pts)

            def expected(x: np.ndarray) -> np.ndarray:
                """``beta E[p(a', exog')] - C`` at every node, storing ``x``."""
                a_next = (x[:, :, None] + z_q[None, :, :]) / g_q[None, :, :]
                p_next = _interp_a(
                    Pq, a_grid, a_next.reshape(self.n_a, n_pts)
                ).reshape(self.n_a, n_e, n_q)
                return cal.beta * (np.maximum(p_next, 1e-12) @ qweights) - self.storage_cost(x)

            zero = np.zeros((self.n_a, n_e))
            interior = expected(zero) > spot

            lo = zero
            hi = np.broadcast_to(A, spot.shape) * (1.0 - 1e-10)
            if self.x_max is not None:
                # The second boundary.  If arbitrageurs would still like to
                # store more at the cap, the bisection runs into it and stops:
                # x = x_max, and the price is whatever clears forced consumption.
                cap = self.x_max * (1.0 - 1e-9 if self.cost_convexity else 1.0)
                hi = np.minimum(hi, cap)
            for _ in range(bisect):
                mid = 0.5 * (lo + hi)
                gap = np.maximum(
                    np.broadcast_to(A, spot.shape) - mid, 1e-300
                ) ** (-cal.gamma) - expected(mid)
                too_low = gap < 0.0
                lo = np.where(too_low, mid, lo)
                hi = np.where(too_low, hi, mid)

            new_storage = np.where(interior, 0.5 * (lo + hi), 0.0)
            new_price = np.maximum(
                np.broadcast_to(A, spot.shape) - new_storage, 1e-300
            ) ** (-cal.gamma)

            err = float(np.max(np.abs(new_price - price)))
            price = new_price
            storage = new_storage
            if verbose and (it % 10 == 0 or err < tol):
                print(f"  iter {it:4d}  sup|dp| = {err:.3e}")
            if err < tol:
                break

        shape = (self.n_a,) + dims
        return Solution(
            model=self,
            a_grid=a_grid,
            exog_grids=grids,
            exog_names=names,
            price=price.reshape(shape),
            storage=storage.reshape(shape),
            iterations=it,
            error=err,
            converged=err < tol,
        )

    # -- the analytic no-storage benchmark ----------------------------------

    def no_storage_price(self, a: np.ndarray) -> np.ndarray:
        """Price when storage is ruled out (DR2009 Appendix B): ``p = a^-gamma``."""
        return np.asarray(a, dtype=float) ** (-self.cal.gamma)

    @property
    def label(self) -> str:
        return f"{self.demand} demand / {self.supply} supply"


def solve(demand: str, supply: str, *, cal: Calibration = BASELINE, **kwargs) -> Solution:
    """Convenience wrapper: build the model and solve it."""
    return StorageModel(demand=demand, supply=supply, cal=cal, **kwargs).solve()
