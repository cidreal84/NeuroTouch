"""Matplotlib figures for single-neuron simulations.

Functions take a SimulationResult and return a Figure; they never call
plt.show() or choose a backend, so they work headless and in tests.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from simulation.analysis import detect_spikes


def plot_overview(result, title: str = "Hodgkin-Huxley neuron", spike_threshold: float = 0.0):
    """Four stacked panels: membrane potential, applied current, gates, ionic currents."""
    fig, ax = plt.subplots(4, 1, figsize=(9, 10), sharex=True,
                           gridspec_kw={"height_ratios": [3, 1, 2, 2]})
    t = result.t
    ax[0].plot(t, result.v, color="k", lw=1.5)
    spikes = detect_spikes(t, result.v, spike_threshold)
    if spikes.size:
        ax[0].plot(spikes, np.full(spikes.size, spike_threshold), "r|", ms=12,
                   label=f"{spikes.size} spike(s)")
        ax[0].legend(loc="upper right")
    ax[0].set_ylabel("V (mV)")
    ax[0].set_title(f"{title}  [{result.method}, dt={result.dt:g} ms, {result.temperature_c:g} °C]")

    ax[1].plot(t, result.i_ext, color="tab:orange")
    ax[1].set_ylabel("I_ext\n(µA/cm²)")

    ax[2].plot(t, result.m, label="m (Na activation)")
    ax[2].plot(t, result.h, label="h (Na inactivation)")
    ax[2].plot(t, result.n, label="n (K activation)")
    ax[2].set_ylabel("gate probability")
    ax[2].set_ylim(-0.02, 1.02)
    ax[2].legend(loc="upper right", ncol=3, fontsize=8)

    ax[3].plot(t, result.i_na, label="I_Na (inward < 0)")
    ax[3].plot(t, result.i_k, label="I_K (outward > 0)")
    ax[3].plot(t, result.i_leak, label="I_L")
    ax[3].set_ylabel("ionic current\n(µA/cm²)")
    ax[3].set_xlabel("time (ms)")
    ax[3].legend(loc="upper right", ncol=3, fontsize=8)
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def plot_all_or_none(results, labels, title: str = "All-or-none response to brief pulses"):
    """Overlay V(t) for several stimulus strengths."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for r, lab in zip(results, labels):
        ax.plot(r.t, r.v, label=lab)
    ax.set_xlabel("time (ms)")
    ax.set_ylabel("V (mV)")
    ax.set_title(title)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def plot_phase_portrait(result, title: str = "Phase portrait: V vs n"):
    """Limit cycle / spike trajectory in the (V, n) plane."""
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot(result.v, result.n, lw=1)
    ax.plot(result.v[0], result.n[0], "go", label="start (rest)")
    ax.set_xlabel("V (mV)")
    ax.set_ylabel("n (K activation)")
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def plot_gating_functions(v_range=(-100.0, 60.0), num: int = 321):
    """Steady-state activation curves and time constants vs voltage (reference plot)."""
    from biology import gating
    v = np.linspace(*v_range, num)
    m_inf, h_inf, n_inf = gating.gate_steady_states(v)
    tau_m, tau_h, tau_n = gating.gate_time_constants(v)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for y, lab in ((m_inf, "m∞"), (h_inf, "h∞"), (n_inf, "n∞")):
        ax[0].plot(v, y, label=lab)
    for y, lab in ((tau_m, "τ_m"), (tau_h, "τ_h"), (tau_n, "τ_n")):
        ax[1].plot(v, y, label=lab)
    ax[0].set_ylabel("steady state")
    ax[1].set_ylabel("time constant (ms, 6.3 °C)")
    for a in ax:
        a.set_xlabel("V (mV)")
        a.legend()
        a.grid(alpha=0.3)
    fig.tight_layout()
    return fig
