"""Single-compartment Hodgkin-Huxley neuron.

Model (units: ms, mV, uF/cm^2, mS/cm^2, uA/cm^2; see biology/constants.py)

    C_m dV/dt = I_ext - I_Na - I_K - I_L

    I_Na = g_Na_max * m^3 * h * (V - E_Na)      fast sodium current
    I_K  = g_K_max  * n^4     * (V - E_K)       delayed-rectifier potassium
    I_L  = g_L                * (V - E_L)       leak (mostly Cl-, other ions)

    dx/dt = phi * (alpha_x(V) (1 - x) - beta_x(V) x),   x in {m, h, n}

The neuron class knows only the *right-hand side* of the ODE system. Time
stepping lives in simulation/integrators.py so models and solvers stay
independent.

SIMPLIFICATIONS (also listed in docs/equations.md)
  1. One isopotential compartment: no axon cable, no spatial spread.
  2. Only Na+, K+ and a lumped leak. No Ca2+, no pumps, no ion accumulation:
     E_Na and E_K are constants, not dynamic Nernst potentials.
  3. Gating particles are independent and numbers of channels are infinite
     (deterministic; no channel noise).
  4. Q10 temperature scaling is applied to gating rates only.
  5. Parameters are those of squid giant axon, not mammalian somatosensory
     neurons. This is a validated starting point, not a model of touch neurons.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

from biology.constants import SQUID_AXON_HH1952, HodgkinHuxleyParameters
from biology import gating

#: Order of the state vector y = [V, m, h, n]
STATE_NAMES = ("V", "m", "h", "n")


class HodgkinHuxleyNeuron:
    """Hodgkin-Huxley membrane patch (state vector y = [V, m, h, n])."""

    def __init__(
        self,
        params: HodgkinHuxleyParameters = SQUID_AXON_HH1952,
        temperature_c: float | None = None,
    ) -> None:
        self.params = params
        self.temperature_c = (
            params.reference_temperature_c if temperature_c is None else float(temperature_c)
        )
        self.phi = gating.temperature_factor(
            self.temperature_c, params.reference_temperature_c, params.q10
        )
        self._rest: np.ndarray | None = None

    # ------------------------------------------------------------------ currents
    def currents(self, v, m, h, n):
        """Return (I_Na, I_K, I_L) in uA/cm^2 (outward positive). Array-safe."""
        p = self.params
        i_na = p.g_na_max * m**3 * h * (v - p.e_na)
        i_k = p.g_k_max * n**4 * (v - p.e_k)
        i_leak = p.g_leak * (v - p.e_leak)
        return i_na, i_k, i_leak

    # ----------------------------------------------------------------------- ODE
    def rhs(self, t: float, y: np.ndarray, i_ext: float) -> np.ndarray:
        """Time derivatives [dV/dt (mV/ms), dm/dt, dh/dt, dn/dt (1/ms)].

        `t` is unused (the system is autonomous given i_ext) but kept so the
        signature matches standard ODE-solver conventions.
        """
        v, m, h, n = y
        i_na, i_k, i_leak = self.currents(v, m, h, n)
        phi = self.phi
        dv = (i_ext - i_na - i_k - i_leak) / self.params.c_m
        dm = phi * (gating.alpha_m(v) * (1.0 - m) - gating.beta_m(v) * m)
        dh = phi * (gating.alpha_h(v) * (1.0 - h) - gating.beta_h(v) * h)
        dn = phi * (gating.alpha_n(v) * (1.0 - n) - gating.beta_n(v) * n)
        return np.array([dv, dm, dh, dn])

    # ------------------------------------------------------------------- rest
    def resting_state(self) -> np.ndarray:
        """Steady state at I_ext = 0, found by solving I_Na+I_K+I_L = 0 with
        every gate at its voltage-dependent steady state. Returns [V, m, h, n].

        Gate steady states do not depend on temperature, so neither does rest.
        """
        if self._rest is None:
            def net_ionic_current(v: float) -> float:
                m, h, n = gating.gate_steady_states(v)
                return sum(self.currents(v, m, h, n))

            v_rest = brentq(net_ionic_current, -90.0, -40.0, xtol=1e-12)
            m, h, n = gating.gate_steady_states(v_rest)
            self._rest = np.array([v_rest, m, h, n])
        return self._rest.copy()
