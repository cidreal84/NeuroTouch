"""Applied-current stimulus protocols (uA/cm^2 as a function of time in ms).

A stimulus is any callable `stimulus(t) -> float`. The classes here are
piecewise constant and expose:

    breakpoints          times (ms) at which the current jumps
    piecewise_constant   True

so a variable-step solver can be restarted exactly at each jump (see
integrators.integrate_scipy). Pulses are half-open: ON for t_on <= t < t_off.
For the fixed-step RK4 integrator, choose dt so that pulse edges fall on grid
points; otherwise the effective edge is shifted by up to dt/2.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ConstantCurrent:
    """I(t) = amplitude for all t."""

    amplitude: float  # uA/cm^2
    piecewise_constant: bool = True
    breakpoints: tuple = ()

    def __call__(self, t: float) -> float:
        return self.amplitude


@dataclass(frozen=True)
class PulseCurrent:
    """Rectangular current pulse: amplitude for t_on <= t < t_on + duration."""

    amplitude: float  # uA/cm^2
    t_on: float       # ms
    duration: float   # ms
    piecewise_constant: bool = True

    @property
    def breakpoints(self) -> tuple:
        return (self.t_on, self.t_on + self.duration)

    def __call__(self, t: float) -> float:
        return self.amplitude if self.t_on <= t < self.t_on + self.duration else 0.0


@dataclass(frozen=True)
class PulseTrain:
    """Repeated rectangular pulses with a fixed period."""

    amplitude: float  # uA/cm^2
    t_on: float       # ms, start of first pulse
    duration: float   # ms, width of each pulse
    period: float     # ms, onset-to-onset interval
    n_pulses: int
    piecewise_constant: bool = True

    def __post_init__(self) -> None:
        if not self.period > 0:
            raise ValueError("PulseTrain period must be positive")
        if self.n_pulses < 0:
            raise ValueError("PulseTrain n_pulses must be non-negative")

    @property
    def breakpoints(self) -> tuple:
        pts = []
        for k in range(self.n_pulses):
            start = self.t_on + k * self.period
            pts.extend((start, start + self.duration))
        return tuple(pts)

    def __call__(self, t: float) -> float:
        if t < self.t_on:
            return 0.0
        k = int((t - self.t_on) // self.period)
        if k >= self.n_pulses:
            return 0.0
        return self.amplitude if (t - self.t_on - k * self.period) < self.duration else 0.0
