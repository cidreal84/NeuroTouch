"""Three-panel figure for the Neuron Laboratory (voltage, ionic currents, gates).

Draws into a caller-supplied Figure so a GUI canvas can reuse it; never calls
plt.show() or picks a backend. Units: ms, mV, uA/cm^2 (ionic currents outward-positive).
"""
from __future__ import annotations

import numpy as np

from simulation.analysis import detect_spikes


def draw_lab_figure(fig, result, spike_threshold: float = 0.0):
    fig.clear()
    ax = fig.subplots(3, 1, sharex=True, gridspec_kw={"height_ratios": [3, 2, 2]})
    t = result.t
    ax[0].plot(t, result.v, color="k", lw=1.3)
    spikes = detect_spikes(t, result.v, spike_threshold)
    if spikes.size:
        ax[0].plot(spikes, np.full(spikes.size, spike_threshold), "r|", ms=10,
                   label=f"{spikes.size} spike(s)")
        ax[0].legend(loc="upper right", fontsize=8)
    ax[0].set_ylabel("V (mV)")
    ax[0].set_title("Membrane voltage")

    ax[1].plot(t, result.i_na, label="I_Na (inward < 0)")
    ax[1].plot(t, result.i_k, label="I_K (outward > 0)")
    ax[1].plot(t, result.i_leak, label="I_L")
    ax[1].set_ylabel("current (µA/cm²)")
    ax[1].legend(loc="upper right", ncol=3, fontsize=8)

    ax[2].plot(t, result.m, label="m (Na activation)")
    ax[2].plot(t, result.h, label="h (Na inactivation)")
    ax[2].plot(t, result.n, label="n (K activation)")
    ax[2].set_ylabel("gate probability")
    ax[2].set_ylim(-0.02, 1.02)
    ax[2].set_xlabel("time (ms)")
    ax[2].legend(loc="upper right", ncol=3, fontsize=8)
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    return fig
