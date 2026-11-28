"""Validation of the multi-neuron runner against established single/pair paths."""
import numpy as np
import pytest

from neurons.hodgkin_huxley import HodgkinHuxleyNeuron
from simulation.analysis import detect_network_spikes
from simulation.network import (
    DirectedConnection,
    ExponentialSynapse,
    simulate_network,
    simulate_pair,
)
from simulation.runner import simulate
from simulation.stimulus import ConstantCurrent, PulseCurrent
from visualization.network_plots import plot_network_activity


def test_five_identical_independent_neurons_match_single_cell_simulator():
    pulse = PulseCurrent(20.0, 5.0, 1.0)
    network = simulate_network(
        [HodgkinHuxleyNeuron() for _ in range(5)],
        t_stop=25.0,
        dt=0.01,
        stimuli=pulse,
    )
    reference = simulate(HodgkinHuxleyNeuron(), pulse, 25.0, dt=0.01)
    assert network.v.shape == (2501, 5)
    assert network.states.shape == (2501, 5, 4)
    for i in range(5):
        assert np.array_equal(network.v[:, i], reference.v)
        assert np.array_equal(network.m[:, i], reference.m)
    assert network.g_syn.shape == (2501, 0)
    assert network.i_syn_total.shape == (2501, 5)


def test_per_neuron_inputs_and_single_connection_match_pair_runner():
    pulse = PulseCurrent(20.0, 5.0, 1.0)
    synapse = ExponentialSynapse.excitatory(
        weight=0.25, delay_ms=1.5, rise_tau_ms=0.4, tau_ms=2.5,
    )
    network = simulate_network(
        [HodgkinHuxleyNeuron(), HodgkinHuxleyNeuron()],
        t_stop=30.0,
        dt=0.01,
        stimuli=[pulse, None],
        connections=[DirectedConnection(0, 1, synapse)],
    )
    pair = simulate_pair(
        HodgkinHuxleyNeuron(), HodgkinHuxleyNeuron(), 30.0, dt=0.01,
        stimulus_pre=pulse, synapse=synapse,
    )
    assert np.allclose(network.v[:, 0], pair.pre_v, atol=1e-10, rtol=0)
    assert np.allclose(network.v[:, 1], pair.post_v, atol=1e-10, rtol=0)
    assert np.allclose(network.g_syn[:, 0], pair.g_syn, atol=1e-10, rtol=0)
    assert np.allclose(network.i_syn_total[:, 1], pair.i_syn_out, atol=1e-10, rtol=0)


def test_multiple_incoming_connections_sum_currents_and_match_combined_weight():
    pulse = PulseCurrent(20.0, 5.0, 1.0)
    stimuli = [pulse, pulse, None]
    neurons = [HodgkinHuxleyNeuron() for _ in range(3)]
    synapse_a = ExponentialSynapse.excitatory(
        weight=0.1, rise_tau_ms=0.5, tau_ms=3.0, delay_ms=1.0,
    )
    synapse_b = ExponentialSynapse.excitatory(
        weight=0.2, rise_tau_ms=0.5, tau_ms=3.0, delay_ms=1.0,
    )
    multi = simulate_network(
        neurons, 30.0, dt=0.01, stimuli=stimuli,
        connections=[DirectedConnection(0, 2, synapse_a), DirectedConnection(1, 2, synapse_b)],
    )
    combined = simulate_network(
        [HodgkinHuxleyNeuron() for _ in range(3)], 30.0, dt=0.01, stimuli=stimuli,
        connections=[DirectedConnection(
            0, 2, ExponentialSynapse.excitatory(
                weight=0.3, rise_tau_ms=0.5, tau_ms=3.0, delay_ms=1.0,
            ),
        )],
    )
    assert np.allclose(multi.i_syn_total[:, 2], multi.i_syn_out.sum(axis=1))
    assert np.allclose(multi.v[:, 2], combined.v[:, 2], atol=1e-10, rtol=0)
    assert np.allclose(multi.g_syn[:, 1], 2.0 * multi.g_syn[:, 0], atol=1e-12, rtol=0)


def test_network_spike_detection_returns_one_array_per_neuron():
    t = np.arange(5.0)
    v = np.array([[-1, -1], [1, -1], [-1, 1], [1, -1], [-1, -1]], dtype=float)
    spikes = detect_network_spikes(t, v)
    assert len(spikes) == 2
    assert np.allclose(spikes[0], [0.5, 2.5])
    assert np.allclose(spikes[1], [1.5])


def test_network_plot_handles_connected_and_unconnected_runs():
    neurons = [HodgkinHuxleyNeuron() for _ in range(2)]
    independent = simulate_network(neurons, 10.0, stimuli=ConstantCurrent(0.0))
    connected = simulate_network(
        neurons, 10.0, stimuli=[ConstantCurrent(0.0), None],
        connections=[DirectedConnection(0, 1, ExponentialSynapse.excitatory())],
    )
    assert len(plot_network_activity(independent).axes) == 3
    assert len(plot_network_activity(connected).axes) == 3


@pytest.mark.parametrize(
    "neurons, kwargs, message",
    [
        ([], {}, "at least one neuron"),
        ([HodgkinHuxleyNeuron()], {"connections": [DirectedConnection(0, 1)]}, "post_index"),
        ([HodgkinHuxleyNeuron()], {"connections": [DirectedConnection(0, 0, None)]}, "ExponentialSynapse"),
        ([HodgkinHuxleyNeuron()], {"stimuli": [ConstantCurrent(0.0), ConstantCurrent(0.0)]}, "stimuli"),
        ([HodgkinHuxleyNeuron()], {"y0": np.zeros((2, 4))}, "y0"),
    ],
)
def test_network_rejects_invalid_configuration(neurons, kwargs, message):
    with pytest.raises(ValueError, match=message):
        simulate_network(neurons, 10.0, **kwargs)
