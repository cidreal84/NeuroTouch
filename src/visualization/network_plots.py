"""Figures for multi-neuron network activity."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np


def plot_network_activity(result, neuron_indices=None):
    """Plot selected voltage traces, a spike raster, and edge conductances."""
    n_neurons = result.states.shape[1]
    indices = list(range(n_neurons)) if neuron_indices is None else list(neuron_indices)
    if not indices or any(
        isinstance(i, bool) or not isinstance(i, (int, np.integer)) or not 0 <= i < n_neurons
        for i in indices
    ):
        raise ValueError("neuron_indices must contain valid network cell indices")

    fig, (ax_v, ax_raster, ax_g) = plt.subplots(
        3, 1, figsize=(10, 8), sharex=True, gridspec_kw={"height_ratios": [3, 1, 1.5]}
    )
    for i in indices:
        ax_v.plot(result.t, result.v[:, i], label=f"Neuron {i}")
        spikes = result.spike_times[i]
        if spikes.size:
            ax_raster.vlines(spikes, i - 0.35, i + 0.35, linewidth=0.8)
    ax_v.set_ylabel("V (mV)")
    if len(indices) <= 12:
        ax_v.legend(loc="upper right", ncol=3, fontsize=8)
    ax_v.grid(alpha=0.25)

    ax_raster.set_ylabel("Neuron")
    ax_raster.set_yticks(indices)
    ax_raster.set_ylim(min(indices) - 0.6, max(indices) + 0.6)
    ax_raster.grid(axis="x", alpha=0.25)

    if result.g_syn.shape[1]:
        for edge_index, edge in enumerate(result.connections):
            ax_g.plot(
                result.t, result.g_syn[:, edge_index],
                label=f"{edge.pre_index} → {edge.post_index}",
            )
        ax_g.legend(loc="upper right", ncol=3, fontsize=8)
    else:
        ax_g.text(0.5, 0.5, "No synaptic connections", ha="center", va="center",
                  transform=ax_g.transAxes)
    ax_g.set_ylabel("g_syn\n(mS/cm²)")
    ax_g.set_xlabel("Time (ms)")
    ax_g.grid(alpha=0.25)
    fig.suptitle("NeuroTouch network activity")
    fig.tight_layout()
    return fig
