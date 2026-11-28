"""Chunked, cancellable simulation run (Qt-free).

Uses the project's own RK4 integrator unchanged. The run is split into chunks
of whole time steps; the state at the end of one chunk is the initial state of
the next, so the result is identical to one uninterrupted RK4 run (tested).
Between chunks the run can be cancelled and progress reported. A GUI worker
thread calls `run()`; any thread may call `cancel()`.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Callable

import numpy as np

from biology import gating
from interface.settings import (
    REFERENCE_PARAMETERS, SimulationSettings, parameters_from_settings, require_valid,
)
from neurons.hodgkin_huxley import HodgkinHuxleyNeuron
from simulation.integrators import integrate_rk4
from simulation.runner import SimulationResult
from simulation.stimulus import ConstantCurrent


class SimulationError(RuntimeError):
    """The numerical solution became non-finite."""


@dataclass
class RunOutcome:
    result: SimulationResult
    settings: SimulationSettings
    completed: bool            # False if stopped early
    steps_done: int
    steps_total: int
    rest_voltage: float        # analytic rest of the *modified* parameters (NaN if none found)


class SimulationSession:
    def __init__(self, settings: SimulationSettings, chunk_ms: float = 20.0,
                 base_parameters=REFERENCE_PARAMETERS) -> None:
        self.settings = require_valid(settings)
        self.chunk_ms = chunk_ms
        self.parameters = parameters_from_settings(settings, base_parameters)
        self._cancel = threading.Event()

    def cancel(self) -> None:
        self._cancel.set()

    def run(self, progress: Callable[[float], None] | None = None) -> RunOutcome:
        s = self.settings
        neuron = HodgkinHuxleyNeuron(self.parameters)
        stimulus = ConstantCurrent(s.i_applied)
        dt, total = s.dt_ms, s.n_steps
        chunk = max(1, int(round(self.chunk_ms / dt)))

        m0, h0, n0 = gating.gate_steady_states(s.v_init)
        Y = np.empty((total + 1, 4))
        Y[0] = (s.v_init, m0, h0, n0)
        done = 0
        while done < total:
            if self._cancel.is_set():
                break
            n = min(chunk, total - done)
            _, out = integrate_rk4(neuron.rhs, Y[done], stimulus, done * dt, (done + n) * dt, dt)
            if not np.all(np.isfinite(out)):
                raise SimulationError(
                    f"Solution became non-finite near t = {done * dt:.3f} ms; try a smaller time step")
            Y[done + 1:done + n + 1] = out[1:]
            done += n
            if progress is not None:
                progress(done / total)

        Y = Y[:done + 1]
        t = np.arange(done + 1) * dt
        v, m, h, n_ = Y.T
        i_na, i_k, i_leak = neuron.currents(v, m, h, n_)
        result = SimulationResult(
            t=t, v=v, m=m, h=h, n=n_, i_ext=np.full(t.size, s.i_applied),
            i_na=i_na, i_k=i_k, i_leak=i_leak, method="rk4", dt=dt,
            temperature_c=neuron.temperature_c)
        try:
            rest = float(neuron.resting_state()[0])
        except ValueError:      # no zero-current voltage inside the solver's bracket
            rest = float("nan")
        return RunOutcome(result, s, done == total, done, total, rest)
