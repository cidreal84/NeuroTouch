"""Voltage-dependent gating kinetics of the Hodgkin-Huxley model.

Each gating variable x in {m, h, n} is the probability that one gating
particle is in its permissive state. It obeys first-order kinetics

    dx/dt = phi * (alpha_x(V) * (1 - x) - beta_x(V) * x)

where alpha is the closed->open rate and beta the open->closed rate (1/ms),
and phi is the temperature factor (phi = 1 at the reference temperature).
Equivalently:

    dx/dt = (x_inf(V) - x) / tau_x(V)
    x_inf = alpha / (alpha + beta)         (independent of temperature)
    tau_x = 1 / (phi * (alpha + beta))     (ms)

The rate functions are the HH (1952) empirical fits, written for absolute
voltage (rest = -65 mV, V in mV). They are *curve fits* to voltage-clamp data
from squid axon, not first-principles channel physics.
"""
from __future__ import annotations

import math

import numpy as np

# Below this |u| the closed-form expression u/(1-exp(-u)) is replaced by its
# Taylor series to avoid 0/0.
_SINGULARITY_TOL = 1e-6


def _x_over_one_minus_exp_neg_x(u):
    """Return u / (1 - exp(-u)), with the removable singularity at u = 0 handled.

    The limit as u -> 0 is 1 (series: 1 + u/2 + u^2/12 + ...). expm1 keeps
    precision near zero. Works for Python/NumPy scalars and NumPy arrays.
    """
    if np.ndim(u) == 0:
        u = float(u)
        if abs(u) < _SINGULARITY_TOL:
            return 1.0 + 0.5 * u
        return -u / math.expm1(-u)
    u = np.asarray(u, dtype=float)
    small = np.abs(u) < _SINGULARITY_TOL
    safe = np.where(small, 1.0, u)
    return np.where(small, 1.0 + 0.5 * u, -safe / np.expm1(-safe))


# --- Potassium activation (n) -------------------------------------------------
def alpha_n(v):
    """alpha_n = 0.01 (V+55) / (1 - exp(-(V+55)/10))   [1/ms]"""
    return 0.1 * _x_over_one_minus_exp_neg_x((v + 55.0) / 10.0)


def beta_n(v):
    """beta_n = 0.125 exp(-(V+65)/80)   [1/ms]"""
    return 0.125 * np.exp(-(v + 65.0) / 80.0)


# --- Sodium activation (m) ----------------------------------------------------
def alpha_m(v):
    """alpha_m = 0.1 (V+40) / (1 - exp(-(V+40)/10))   [1/ms]"""
    return _x_over_one_minus_exp_neg_x((v + 40.0) / 10.0)


def beta_m(v):
    """beta_m = 4 exp(-(V+65)/18)   [1/ms]"""
    return 4.0 * np.exp(-(v + 65.0) / 18.0)


# --- Sodium inactivation (h) --------------------------------------------------
def alpha_h(v):
    """alpha_h = 0.07 exp(-(V+65)/20)   [1/ms]"""
    return 0.07 * np.exp(-(v + 65.0) / 20.0)


def beta_h(v):
    """beta_h = 1 / (1 + exp(-(V+35)/10))   [1/ms]"""
    return 1.0 / (1.0 + np.exp(-(v + 35.0) / 10.0))


def temperature_factor(temperature_c: float, reference_c: float = 6.3, q10: float = 3.0) -> float:
    """Q10 scaling of gating rate constants: phi = q10 ** ((T - T_ref) / 10).

    HH (1952) measured at 6.3 degC and proposed Q10 = 3 for the rate constants.
    This scales *gating kinetics only*; real channel conductances also depend on
    temperature (with a smaller Q10), which this model does not include.
    """
    return float(q10 ** ((temperature_c - reference_c) / 10.0))


def steady_state(alpha, beta):
    """x_inf = alpha / (alpha + beta)  (dimensionless, in [0, 1])."""
    return alpha / (alpha + beta)


def time_constant(alpha, beta, phi: float = 1.0):
    """tau = 1 / (phi * (alpha + beta))  [ms]."""
    return 1.0 / (phi * (alpha + beta))


def gate_steady_states(v):
    """Return (m_inf, h_inf, n_inf) at membrane potential v (mV)."""
    return (
        steady_state(alpha_m(v), beta_m(v)),
        steady_state(alpha_h(v), beta_h(v)),
        steady_state(alpha_n(v), beta_n(v)),
    )


def gate_time_constants(v, phi: float = 1.0):
    """Return (tau_m, tau_h, tau_n) in ms at membrane potential v (mV)."""
    return (
        time_constant(alpha_m(v), beta_m(v), phi),
        time_constant(alpha_h(v), beta_h(v), phi),
        time_constant(alpha_n(v), beta_n(v), phi),
    )
