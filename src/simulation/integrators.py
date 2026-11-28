"""Numerical integrators for  dy/dt = rhs(t, y, i_ext(t)).

Two independent methods are provided so each can validate the other:

* integrate_rk4     fixed-step classical 4th-order Runge-Kutta (own implementation).
                    Global error O(dt^4) for smooth input.
* integrate_scipy   adaptive Dormand-Prince (DOP853) from SciPy at tight tolerance,
                    restarted at every stimulus discontinuity. Used as the
                    reference solution in tests.

Both return samples on the same uniform grid.

Handling of the applied current
-------------------------------
* Piecewise-constant stimuli (`stimulus.piecewise_constant is True`, e.g. pulses):
  RK4 holds the current constant over each step at the value sampled at the step
  midpoint. This is exact when stimulus edges lie on grid points (choose dt
  accordingly) and avoids the O(dt) error a jump inside a step would otherwise cause.
* Smooth stimuli: the current is sampled at t, t+dt/2 and t+dt for the three
  distinct RK4 time levels, preserving 4th-order accuracy.
"""
from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp


def _grid(t_start: float, t_stop: float, dt: float) -> np.ndarray:
    """Uniform grid from t_start to t_stop with spacing as close to dt as possible."""
    if t_stop <= t_start:
        raise ValueError("t_stop must be greater than t_start")
    if dt <= 0:
        raise ValueError("dt must be positive")
    n_steps = max(1, int(round((t_stop - t_start) / dt)))
    return np.linspace(t_start, t_stop, n_steps + 1)


def integrate_rk4(rhs, y0, stimulus, t_start: float, t_stop: float, dt: float):
    """Classical RK4. Returns (t, Y) with Y.shape == (len(t), len(y0))."""
    t = _grid(t_start, t_stop, dt)
    h = t[1] - t[0]
    piecewise = getattr(stimulus, "piecewise_constant", False)
    y = np.asarray(y0, dtype=float)
    out = np.empty((t.size, y.size))
    out[0] = y
    for k in range(t.size - 1):
        tk = t[k]
        if piecewise:
            i0 = im = i1 = stimulus(tk + 0.5 * h)
        else:
            i0, im, i1 = stimulus(tk), stimulus(tk + 0.5 * h), stimulus(tk + h)
        k1 = rhs(tk, y, i0)
        k2 = rhs(tk + 0.5 * h, y + 0.5 * h * k1, im)
        k3 = rhs(tk + 0.5 * h, y + 0.5 * h * k2, im)
        k4 = rhs(tk + h, y + h * k3, i1)
        y = y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        out[k + 1] = y
    return t, out


def integrate_scipy(
    rhs, y0, stimulus, t_start: float, t_stop: float, dt: float,
    rtol: float = 1e-10, atol: float = 1e-12, method: str = "DOP853",
):
    """Adaptive reference integration, sampled on the same grid as RK4.

    If the stimulus is piecewise constant, integration is restarted at each
    breakpoint and the current is held at that segment's value, so the solver
    never steps across a discontinuity. Otherwise the stimulus is evaluated at
    the solver's time points (fine for smooth stimuli).
    """
    t_grid = _grid(t_start, t_stop, dt)
    piecewise = getattr(stimulus, "piecewise_constant", False)
    cuts = sorted(b for b in getattr(stimulus, "breakpoints", ()) if t_start < b < t_stop)
    edges = [t_start, *cuts, t_stop]

    y = np.asarray(y0, dtype=float)
    out = np.empty((t_grid.size, y.size))
    out[0] = y
    filled = 1
    for a, b in zip(edges[:-1], edges[1:]):
        if piecewise:
            u = stimulus(0.5 * (a + b))
            f = lambda t, yy, u=u: rhs(t, yy, u)
        else:
            f = lambda t, yy: rhs(t, yy, stimulus(t))
        wanted = t_grid[(t_grid > a) & (t_grid <= b)]
        t_eval = np.unique(np.concatenate([wanted, [b]]))  # always end exactly at b
        sol = solve_ivp(f, (a, b), y, method=method, t_eval=t_eval, rtol=rtol, atol=atol)
        if not sol.success:
            raise RuntimeError(f"solve_ivp failed on [{a}, {b}]: {sol.message}")
        keep = np.isin(sol.t, wanted)
        out[filled:filled + wanted.size] = sol.y.T[keep]
        filled += wanted.size
        y = sol.y[:, -1]
    return t_grid, out
