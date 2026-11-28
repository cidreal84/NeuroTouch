"""Five-cell independence check followed by one and multiple connections."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from neurons.hodgkin_huxley import HodgkinHuxleyNeuron
from simulation.network import DirectedConnection, ExponentialSynapse, simulate_network
from simulation.runner import simulate
from simulation.stimulus import PulseCurrent
from visualization.network_plots import plot_network_activity


def run_demo():
    pulse = PulseCurrent(amplitude=20.0, t_on=5.0, duration=1.0)
    cells = [HodgkinHuxleyNeuron() for _ in range(5)]

    # Stage 1: all five cells receive the same input, with no connections.
    independent = simulate_network(cells, 30.0, dt=0.01, stimuli=pulse)
    reference = simulate(HodgkinHuxleyNeuron(), pulse, 30.0, dt=0.01)
    max_error = max(float(np.max(np.abs(independent.v[:, i] - reference.v))) for i in range(5))

    # Stage 2: one directed edge. Only cell 0 receives the external pulse.
    single_edge = simulate_network(
        [HodgkinHuxleyNeuron() for _ in range(5)], 30.0, dt=0.01,
        stimuli=[pulse, None, None, None, None],
        connections=[DirectedConnection(
            0, 1, ExponentialSynapse.excitatory(weight=0.25, delay_ms=1.0,
                                                 rise_tau_ms=0.4, tau_ms=2.5),
        )],
    )

    # Stage 3: two active presynaptic cells converge on cell 2.
    multiple_edges = simulate_network(
        [HodgkinHuxleyNeuron() for _ in range(5)], 30.0, dt=0.01,
        stimuli=[pulse, pulse, None, None, None],
        connections=[
            DirectedConnection(0, 2, ExponentialSynapse.excitatory(
                weight=0.15, delay_ms=1.0, rise_tau_ms=0.4, tau_ms=2.5)),
            DirectedConnection(1, 2, ExponentialSynapse.excitatory(
                weight=0.15, delay_ms=1.0, rise_tau_ms=0.4, tau_ms=2.5)),
        ],
    )
    return independent, single_edge, multiple_edges, max_error


def main() -> None:
    independent, single_edge, multiple_edges, max_error = run_demo()
    output_dir = Path(__file__).parent / "output" / "05_multineuron_network"
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_network_activity(multiple_edges).savefig(output_dir / "network_activity.png", dpi=160)
    rows = []
    for scenario, result in (
        ("five_independent", independent),
        ("one_connection", single_edge),
        ("two_inputs_to_one_cell", multiple_edges),
    ):
        for i in range(result.v.shape[1]):
            rows.append((scenario, i, result.spike_times[i].size,
                         float(result.v[:, i].max())))
    with (output_dir / "network_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(("scenario", "neuron_index", "spike_count", "peak_voltage_mV"))
        writer.writerows(rows)
    print(f"Five independent-cell max voltage error vs single-cell runner: {max_error:.3g} mV")
    print(f"One-edge connection count: {len(single_edge.connections)}")
    print(f"Convergent connection count: {len(multiple_edges.connections)}")
    print(f"Results: {output_dir}")


if __name__ == "__main__":
    main()
