"""High-level simulation driver: neuron + stimulus + integrator -> SimulationResult."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from simulation.integrators import integrate_rk4, integrate_scipy


@dataclass
class SimulationResult:
    """Time series from one run. Units: ms, mV, uA/cm^2 (outward-positive ionic currents)."""

    t: np.ndarray
    v: np.ndarray
    m: np.ndarray
    h: np.ndarray
    n: np.ndarray
    i_ext: np.ndarray
    i_na: np.ndarray
    i_k: np.ndarray
    i_leak: np.ndarray
    method: str
    dt: float
    temperature_c: float


def simulate(
    neuron,
    stimulus,
    t_stop: float,
    dt: float = 0.01,
    t_start: float = 0.0,
    method: str = "rk4",
    y0=None,
) -> SimulationResult:
    """Run a simulation. `y0` defaults to the neuron's resting state.

    method: "rk4" (fixed step, default) or "scipy" (adaptive reference solution).
    dt is the step for RK4 and the *output* spacing for "scipy".
    """
    y0 = neuron.resting_state() if y0 is None else np.asarray(y0, dtype=float)
    if method == "rk4":
        t, Y = integrate_rk4(neuron.rhs, y0, stimulus, t_start, t_stop, dt)
    elif method == "scipy":
        t, Y = integrate_scipy(neuron.rhs, y0, stimulus, t_start, t_stop, dt)
    else:
        raise ValueError(f"unknown method {method!r}; use 'rk4' or 'scipy'")

    v, m, h, n = Y.T
    i_na, i_k, i_leak = neuron.currents(v, m, h, n)
    i_ext = np.array([stimulus(tt) for tt in t])
    return SimulationResult(t=t, v=v, m=m, h=h, n=n, i_ext=i_ext, i_na=i_na, i_k=i_k,
                            i_leak=i_leak, method=method, dt=float(t[1] - t[0]),
                            temperature_c=neuron.temperature_c)
