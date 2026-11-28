"""Probe feedback, excitation/inhibition, input timing, and network scaling.

All outcomes are deterministic simulations with squid-axon HH cells. The
synapse values are exploratory settings, not biological measurements.
"""
from __future__ import annotations

import csv
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np

from neurons.hodgkin_huxley import HodgkinHuxleyNeuron
from simulation.network import DirectedConnection, ExponentialSynapse, simulate_network
from simulation.stimulus import PulseCurrent
from visualization.network_plots import plot_network_activity


def _run(n_neurons, t_stop, dt, stimuli, connections):
    return simulate_network(
        [HodgkinHuxleyNeuron() for _ in range(n_neurons)],
        t_stop=t_stop,
        dt=dt,
        stimuli=stimuli,
        connections=connections,
    )


def run_recurrent_ring(n_neurons: int = 5, t_stop: float = 300.0, dt: float = 0.01):
    synapse = ExponentialSynapse.excitatory(
        weight=0.08, delay_ms=0.5, rise_tau_ms=0.4, tau_ms=2.5,
    )
    edges = [DirectedConnection(i, (i + 1) % n_neurons, synapse)
             for i in range(n_neurons)]
    stimuli = [PulseCurrent(20.0, 5.0, 1.0)] + [None] * (n_neurons - 1)
    return _run(n_neurons, t_stop, dt, stimuli, edges)


def run_ei_conditions():
    """Compare a near-threshold target with no input, E, I, and E plus I."""
    pulse = PulseCurrent(20.0, 5.0, 1.0)
    target = PulseCurrent(4.0, 6.5, 1.5)
    e = ExponentialSynapse.excitatory(weight=0.04, rise_tau_ms=0.4, tau_ms=2.5)
    inh = ExponentialSynapse.inhibitory(weight=0.10, rise_tau_ms=0.4, tau_ms=2.5)
    configurations = {
        "none": [],
        "excitatory": [DirectedConnection(0, 2, e)],
        "inhibitory": [DirectedConnection(1, 2, inh)],
        "excitatory_plus_inhibitory": [
            DirectedConnection(0, 2, e), DirectedConnection(1, 2, inh),
        ],
    }
    return {
        name: _run(3, 25.0, 0.01, [pulse, pulse, target], edges)
        for name, edges in configurations.items()
    }


def run_timing_sweep(offsets_ms=(0.0, 0.5, 1.0, 1.5, 2.0, 3.0)):
    """Two individually subthreshold E inputs; vary the second presynaptic pulse."""
    synapse = ExponentialSynapse.excitatory(
        weight=0.03, rise_tau_ms=0.4, tau_ms=2.5,
    )
    edges = [DirectedConnection(i, 2, synapse) for i in (0, 1)]
    results = {}
    for offset in offsets_ms:
        stimuli = [PulseCurrent(20.0, 5.0, 1.0),
                   PulseCurrent(20.0, 5.0 + offset, 1.0), None]
        results[float(offset)] = _run(3, 25.0, 0.01, stimuli, edges)
    return results


def run_single_subthreshold_input():
    synapse = ExponentialSynapse.excitatory(
        weight=0.03, rise_tau_ms=0.4, tau_ms=2.5,
    )
    return _run(
        2, 25.0, 0.01, [PulseCurrent(20.0, 5.0, 1.0), None],
        [DirectedConnection(0, 1, synapse)],
    )


def run_timestep_sweep(steps_ms=(0.02, 0.01, 0.005, 0.0025, 0.00125)):
    pulse = PulseCurrent(20.0, 5.0, 1.0)
    synapse = ExponentialSynapse.excitatory(
        weight=0.03, rise_tau_ms=0.4, tau_ms=2.5,
    )
    edges = [DirectedConnection(i, 2, synapse) for i in (0, 1)]
    return {
        float(dt): _run(
            3, 25.0, float(dt), [pulse, pulse, None], edges,
        )
        for dt in steps_ms
    }


def run_size_sweep(sizes=(5, 25, 50), t_stop=30.0):
    results = {}
    for n_neurons in sizes:
        synapse = ExponentialSynapse.excitatory(
            weight=0.08, delay_ms=0.5, rise_tau_ms=0.4, tau_ms=2.5,
        )
        edges = [DirectedConnection(i, (i + 1) % n_neurons, synapse)
                 for i in range(n_neurons)]
        stimuli = [PulseCurrent(20.0, 5.0, 1.0)] + [None] * (n_neurons - 1)
        start = perf_counter()
        result = _run(n_neurons, t_stop, 0.01, stimuli, edges)
        elapsed = perf_counter() - start
        trace_bytes = sum(
            array.nbytes for array in
            (result.states, result.i_ext, result.g_syn, result.i_syn_out, result.i_syn_total)
        )
        results[n_neurons] = (result, elapsed, trace_bytes)
    return results


def main() -> None:
    output_dir = Path(__file__).parent / "output" / "06_network_dynamics"
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []

    recurrent = run_recurrent_ring()
    rows.append({
        "category": "recurrent_ring", "condition": "5-cell excitatory ring",
        "dt_ms": recurrent.dt, "neurons": recurrent.v.shape[1],
        "connections": recurrent.g_syn.shape[1],
        "post_spikes": ";".join(str(x.size) for x in recurrent.spike_times),
        "post_peak_mV": "", "max_voltage_mV": float(recurrent.v.max()),
        "max_trace_delta_mV": "", "runtime_s": "", "trace_bytes": "",
    })
    plot_network_activity(recurrent).savefig(output_dir / "recurrent_ring.png", dpi=160)

    single_input = run_single_subthreshold_input()
    rows.append({
        "category": "subthreshold_single_input", "condition": "one_0.03_mS_cm2_input",
        "dt_ms": single_input.dt, "neurons": single_input.v.shape[1],
        "connections": single_input.g_syn.shape[1],
        "post_spikes": int(single_input.spike_times[1].size),
        "post_peak_mV": float(single_input.v[:, 1].max()),
        "max_voltage_mV": float(single_input.v.max()),
        "max_trace_delta_mV": "", "runtime_s": "", "trace_bytes": "",
    })

    ei = run_ei_conditions()
    for name, result in ei.items():
        rows.append({
            "category": "excitation_inhibition", "condition": name,
            "dt_ms": result.dt, "neurons": result.v.shape[1],
            "connections": result.g_syn.shape[1],
            "post_spikes": int(result.spike_times[2].size),
            "post_peak_mV": float(result.v[:, 2].max()),
            "max_voltage_mV": float(result.v.max()),
            "max_trace_delta_mV": "", "runtime_s": "", "trace_bytes": "",
        })

    timing = run_timing_sweep()
    for offset, result in timing.items():
        rows.append({
            "category": "input_timing", "condition": f"offset_{offset:g}_ms",
            "dt_ms": result.dt, "neurons": result.v.shape[1],
            "connections": result.g_syn.shape[1],
            "post_spikes": int(result.spike_times[2].size),
            "post_peak_mV": float(result.v[:, 2].max()),
            "max_voltage_mV": float(result.v.max()),
            "max_trace_delta_mV": "", "runtime_s": "", "trace_bytes": "",
        })

    timestep = run_timestep_sweep()
    reference = timestep[min(timestep)]
    for dt, result in timestep.items():
        stride = round(dt / reference.dt)
        delta = float(np.max(np.abs(result.v - reference.v[::stride])))
        ref_spikes = reference.spike_times[2]
        target_spikes = result.spike_times[2]
        rows.append({
            "category": "timestep", "condition": f"dt_{dt:g}_ms",
            "dt_ms": dt, "neurons": result.v.shape[1],
            "connections": result.g_syn.shape[1],
            "post_spikes": int(result.spike_times[2].size),
            "post_peak_mV": float(result.v[:, 2].max()),
            "max_voltage_mV": float(result.v.max()),
            "max_trace_delta_mV": delta, "runtime_s": "", "trace_bytes": "",
            "post_spike_time_ms": float(target_spikes[0]) if target_spikes.size else "",
            "target_peak_error_to_fine_mV": abs(
                float(result.v[:, 2].max()) - float(reference.v[:, 2].max())
            ),
            "target_spike_time_error_to_fine_ms": (
                abs(float(target_spikes[0]) - float(ref_spikes[0]))
                if target_spikes.size and ref_spikes.size else ""
            ),
        })

    sizes = run_size_sweep()
    for n_neurons, (result, elapsed, trace_bytes) in sizes.items():
        rows.append({
            "category": "size_scaling", "condition": f"{n_neurons}_cell_ring",
            "dt_ms": result.dt, "neurons": n_neurons,
            "connections": result.g_syn.shape[1],
            "post_spikes": ";".join(str(x.size) for x in result.spike_times),
            "post_peak_mV": "", "max_voltage_mV": float(result.v.max()),
            "max_trace_delta_mV": "", "runtime_s": elapsed,
            "trace_bytes": trace_bytes,
        })

    with (output_dir / "network_dynamics.csv").open("w", newline="", encoding="utf-8") as f:
        fieldnames = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    labels = list(ei)
    readable_labels = [label.replace("_plus_", " + ").replace("_", " ") for label in labels]
    axes[0].barh(readable_labels, [ei[key].v[:, 2].max() for key in labels], color="tab:blue")
    axes[0].axvline(0.0, color="black", linewidth=0.8, alpha=0.6)
    axes[0].set_xlabel("Target peak voltage (mV)")
    axes[1].plot(list(timing), [timing[x].v[:, 2].max() for x in timing], "o-", label="peak V")
    axes[1].set_xlabel("Second input offset (ms)")
    axes[1].set_ylabel("Target peak voltage (mV)")
    axes[1].grid(alpha=0.25)
    fig.suptitle("HH network input timing and excitatory/inhibitory interaction")
    fig.tight_layout()
    fig.savefig(output_dir / "synaptic_interactions.png", dpi=160)
    plt.close(fig)
    print(f"Saved {len(rows)} conditions to {output_dir}")


if __name__ == "__main__":
    main()
