"""Regression checks for the three existing network experiments (03-05)."""
import numpy as np
from experiments_module import load_experiment


def test_experiment_03_pair_demo_remains_functional():
    result = load_experiment("03_coupled_neurons.py")["run_experiment"]()
    assert result.pre_spikes.size == 1
    assert result.post_spikes.size == 1
    assert np.max(result.g_syn) == 0.2
    assert np.all(np.isfinite(result.post_v))


def test_experiment_04_delay_sweep_keeps_all_conditions():
    rows = load_experiment("04_synaptic_delay.py")["run_sweep"]()
    assert len(rows) == 2 * 3 * 5
    assert {row["synapse_type"] for row in rows} == {"excitatory", "inhibitory"}
    assert {row["weight_mS_cm2"] for row in rows} == {0.1, 0.2, 0.4}
    assert {row["delay_ms"] for row in rows} == {0.0, 1.0, 2.0, 5.0, 10.0}
    assert all(row["pre_spike_count"] == 1 for row in rows)


def test_experiment_05_five_cell_demo_remains_functional():
    independent, single_edge, multiple_edges, max_error = (
        load_experiment("05_multineuron_network.py")["run_demo"]()
    )
    assert independent.v.shape[1] == 5
    assert max_error == 0.0
    assert single_edge.spike_times[1].size == 1
    assert multiple_edges.spike_times[2].size == 1
    assert multiple_edges.g_syn.shape[1] == 2
