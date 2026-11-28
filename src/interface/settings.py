"""GUI-facing simulation settings: defaults, limits and validation (Qt-free).

The reference parameter set (`SQUID_AXON_HH1952`) is frozen and never mutated.
Each run builds its own modified copy with `dataclasses.replace`.

UNITS: ms, mV, uF/cm^2, mS/cm^2, uA/cm^2 (see biology/constants.py).

The min/max values below are *guard rails for the interface* (they keep the
numerics well behaved and the run time bounded). They are not claims about
what is biologically possible.

DEFINITIONS (also in docs/interface.md)
* i_applied   constant depolarising-positive current, applied for all t >= 0.
* v_init      initial membrane voltage. The gates m, h, n start at their
              steady-state values *at v_init*. With the default v_init (the
              reference resting potential to 4 d.p.) and i_applied = 0 the
              neuron stays at rest.
* duration_ms is rounded to a whole number of time steps; the simulated
              duration is round(duration/dt) * dt.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, fields, replace
from typing import Mapping

from biology.constants import SQUID_AXON_HH1952, HodgkinHuxleyParameters
from neurons.hodgkin_huxley import HodgkinHuxleyNeuron

REFERENCE_PARAMETERS: HodgkinHuxleyParameters = SQUID_AXON_HH1952

#: Upper bound on RK4 steps per run (bounds memory and run time).
MAX_STEPS = 2_000_000

#: Reference resting potential of the unmodified parameter set, rounded to the
#: 4 decimals shown in the interface (docs/validation.md: -64.9964 mV).
_REFERENCE_REST_V = round(float(HodgkinHuxleyNeuron(REFERENCE_PARAMETERS).resting_state()[0]), 4)


@dataclass(frozen=True)
class ParameterSpec:
    key: str
    label: str
    unit: str
    default: float
    minimum: float
    maximum: float
    decimals: int
    step: float


_R = REFERENCE_PARAMETERS
#: Order = order of the controls in the parameter panel.
PARAMETER_SPECS: tuple[ParameterSpec, ...] = (
    ParameterSpec("i_applied", "Applied current", "µA/cm²", 10.0, -100.0, 500.0, 2, 0.5),
    ParameterSpec("g_na", "Sodium conductance (g_Na)", "mS/cm²", _R.g_na_max, 0.0, 500.0, 2, 1.0),
    ParameterSpec("g_k", "Potassium conductance (g_K)", "mS/cm²", _R.g_k_max, 0.0, 200.0, 2, 1.0),
    ParameterSpec("g_leak", "Leak conductance (g_L)", "mS/cm²", _R.g_leak, 0.0, 10.0, 3, 0.05),
    ParameterSpec("c_m", "Membrane capacitance (C_m)", "µF/cm²", _R.c_m, 0.1, 10.0, 2, 0.1),
    ParameterSpec("v_init", "Initial membrane voltage", "mV", _REFERENCE_REST_V, -120.0, 80.0, 4, 1.0),
    ParameterSpec("duration_ms", "Simulation duration", "ms", 100.0, 1.0, 2000.0, 1, 10.0),
    ParameterSpec("dt_ms", "Integration time step (RK4)", "ms", 0.01, 0.001, 0.05, 4, 0.001),
)
SPEC_BY_KEY = {s.key: s for s in PARAMETER_SPECS}


@dataclass(frozen=True)
class SimulationSettings:
    i_applied: float = SPEC_BY_KEY["i_applied"].default
    g_na: float = SPEC_BY_KEY["g_na"].default
    g_k: float = SPEC_BY_KEY["g_k"].default
    g_leak: float = SPEC_BY_KEY["g_leak"].default
    c_m: float = SPEC_BY_KEY["c_m"].default
    v_init: float = SPEC_BY_KEY["v_init"].default
    duration_ms: float = SPEC_BY_KEY["duration_ms"].default
    dt_ms: float = SPEC_BY_KEY["dt_ms"].default

    @property
    def n_steps(self) -> int:
        return max(1, int(round(self.duration_ms / self.dt_ms)))


class ValidationError(ValueError):
    """Raised with every problem found, not just the first."""

    def __init__(self, errors: list[str]) -> None:
        super().__init__("; ".join(errors))
        self.errors = list(errors)


def default_settings() -> SimulationSettings:
    return SimulationSettings()


def validate_settings(s: SimulationSettings) -> list[str]:
    """Return a list of human-readable problems (empty list = valid)."""
    errors: list[str] = []
    for spec in PARAMETER_SPECS:
        value = getattr(s, spec.key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            errors.append(f"{spec.label}: must be a finite number")
        elif not spec.minimum <= value <= spec.maximum:
            errors.append(f"{spec.label}: {value:g} is outside {spec.minimum:g} to {spec.maximum:g} {spec.unit}")
    if not errors:
        if s.dt_ms > s.duration_ms:
            errors.append("Integration time step must not exceed the simulation duration")
        elif s.n_steps > MAX_STEPS:
            errors.append(f"Run would need {s.n_steps:,} steps (limit {MAX_STEPS:,}); "
                          "increase the time step or shorten the duration")
    return errors


def require_valid(s: SimulationSettings) -> SimulationSettings:
    errors = validate_settings(s)
    if errors:
        raise ValidationError(errors)
    return s


def settings_from_mapping(values: Mapping[str, object]) -> SimulationSettings:
    """Build settings from raw values (e.g. widget contents); unknown keys are errors."""
    known = {f.name for f in fields(SimulationSettings)}
    errors = [f"Unknown setting: {k}" for k in values if k not in known]
    kwargs = {}
    for key, raw in values.items():
        if key in known:
            try:
                kwargs[key] = float(raw)
            except (TypeError, ValueError):
                errors.append(f"{SPEC_BY_KEY[key].label}: {raw!r} is not a number")
    if errors:
        raise ValidationError(errors)
    return require_valid(SimulationSettings(**kwargs))


def parameters_from_settings(
    s: SimulationSettings, base: HodgkinHuxleyParameters = REFERENCE_PARAMETERS
) -> HodgkinHuxleyParameters:
    """Modified copy of `base` via dataclasses.replace; `base` is never mutated.

    Reversal potentials, reference temperature and Q10 are not user-editable
    and are carried over unchanged.
    """
    changes = {"c_m": s.c_m, "g_na_max": s.g_na, "g_k_max": s.g_k, "g_leak": s.g_leak}
    if all(getattr(base, k) == v for k, v in changes.items()):
        return replace(base)
    return replace(base, name=f"{base.name} (modified conductances/capacitance)", **changes)
