"""Tests for the first directed chemical-coupling model."""
import numpy as np
import pytest

from neurons.hodgkin_huxley import HodgkinHuxleyNeuron
from simulation.network import ExponentialSynapse, simulate_pair
from simulation.runner import simulate
from simulation.stimulus import ConstantCurrent, PulseCurrent


def test_zero_weight_pair_matches_two_independent_hh_runs():
    pre_stim = PulseCurrent(20.0, 5.0, 1.0)
    post_stim = ConstantCurrent(2.0)
    pair = simulate_pair(
        HodgkinHuxleyNeuron(), HodgkinHuxleyNeuron(), 25.0, dt=0.01,
        stimulus_pre=pre_stim, stimulus_post=post_stim,
        synapse=ExponentialSynapse(weight=0.0),
    )
    pre_ref = simulate(HodgkinHuxleyNeuron(), pre_stim, 25.0, dt=0.01)
    post_ref = simulate(HodgkinHuxleyNeuron(), post_stim, 25.0, dt=0.01)
    assert np.array_equal(pair.pre_v, pre_ref.v)
    assert np.array_equal(pair.post_v, post_ref.v)
    assert np.array_equal(pair.g_syn, np.zeros_like(pair.g_syn))


def test_spike_adds_conductance_which_decays_exponentially():
    tau = 2.0
    result = simulate_pair(
        HodgkinHuxleyNeuron(), HodgkinHuxleyNeuron(), 30.0, dt=0.01,
        stimulus_pre=PulseCurrent(20.0, 5.0, 1.0),
        synapse=ExponentialSynapse(weight=0.2, tau_ms=tau, e_syn_mv=0.0),
    )
    assert result.pre_spikes.size == 1
    event_index = np.flatnonzero(result.g_syn >= 0.2 - 1e-12)[0]
    later_index = event_index + 100
    assert result.g_syn[later_index] == pytest.approx(
        0.2 * np.exp(-(result.t[later_index] - result.t[event_index]) / tau),
        rel=1e-8,
    )
    assert np.min(result.i_syn_out) < 0.0  # inward current for E_syn=0 mV at rest


def test_excitatory_and_inhibitory_reversal_potentials_change_post_voltage():
    pre = HodgkinHuxleyNeuron()
    post = HodgkinHuxleyNeuron()
    pulse = PulseCurrent(20.0, 5.0, 1.0)
    uncoupled = simulate_pair(
        pre, post, 30.0, dt=0.01, stimulus_pre=pulse,
        synapse=ExponentialSynapse(weight=0.0),
    )
    excitatory = simulate_pair(
        pre, post, 30.0, dt=0.01, stimulus_pre=pulse,
        synapse=ExponentialSynapse(weight=0.2, e_syn_mv=0.0),
    )
    inhibitory = simulate_pair(
        pre, post, 30.0, dt=0.01, stimulus_pre=pulse,
        synapse=ExponentialSynapse(weight=0.2, e_syn_mv=-80.0),
    )
    assert np.max(excitatory.post_v) > np.max(uncoupled.post_v)
    assert np.min(inhibitory.post_v) < np.min(uncoupled.post_v)
    assert np.array_equal(excitatory.pre_v, inhibitory.pre_v)


def test_synapse_presets_set_excitation_and_inhibition_reversals():
    assert ExponentialSynapse.excitatory().e_syn_mv == 0.0
    assert ExponentialSynapse.inhibitory().e_syn_mv == -80.0


def test_configurable_strength_sets_peak_conductance():
    result = simulate_pair(
        HodgkinHuxleyNeuron(), HodgkinHuxleyNeuron(), 20.0, dt=0.01,
        stimulus_pre=PulseCurrent(20.0, 5.0, 1.0),
        synapse=ExponentialSynapse.excitatory(weight=0.35),
    )
    assert np.max(result.g_syn) == pytest.approx(0.35, abs=1e-10)


def test_finite_rise_synapse_has_normalized_double_exponential_dynamics():
    result = simulate_pair(
        HodgkinHuxleyNeuron(), HodgkinHuxleyNeuron(), 30.0, dt=0.01,
        stimulus_pre=PulseCurrent(20.0, 5.0, 1.0),
        synapse=ExponentialSynapse.excitatory(
            weight=0.3, rise_tau_ms=0.5, tau_ms=3.0,
        ),
    )
    active = np.flatnonzero(result.g_syn > 0.0)
    assert active.size > 10
    assert result.g_syn[active[0]] < 0.3
    assert np.max(result.g_syn) == pytest.approx(0.3, abs=1e-4)
    peak = int(np.argmax(result.g_syn))
    assert result.g_syn[peak + 100] < result.g_syn[peak]


def test_synaptic_delay_shifts_conductance_onset():
    args = dict(
        pre_neuron=HodgkinHuxleyNeuron(), post_neuron=HodgkinHuxleyNeuron(),
        t_stop=30.0, dt=0.01,
        stimulus_pre=PulseCurrent(20.0, 5.0, 1.0),
    )
    immediate = simulate_pair(
        **args, synapse=ExponentialSynapse.excitatory(weight=0.2, delay_ms=0.0),
    )
    delayed = simulate_pair(
        **args, synapse=ExponentialSynapse.excitatory(weight=0.2, delay_ms=1.5),
    )
    immediate_onset = immediate.t[np.flatnonzero(immediate.g_syn > 0.0)[0]]
    delayed_onset = delayed.t[np.flatnonzero(delayed.g_syn > 0.0)[0]]
    assert delayed_onset - immediate_onset == pytest.approx(1.5, abs=1e-10)
    assert np.array_equal(immediate.pre_spikes, delayed.pre_spikes)


@pytest.mark.parametrize(
    "kwargs", [
        {"weight": -1.0}, {"tau_ms": 0.0}, {"tau_ms": float("inf")},
        {"e_syn_mv": float("nan")},
        {"delay_ms": -0.1}, {"rise_tau_ms": -0.1},
        {"rise_tau_ms": 2.0, "tau_ms": 2.0},
    ],
)
def test_synapse_rejects_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        ExponentialSynapse(**kwargs)


def test_pair_rejects_invalid_duration_and_step():
    neuron = HodgkinHuxleyNeuron()
    with pytest.raises(ValueError):
        simulate_pair(neuron, neuron, 0.0)
    with pytest.raises(ValueError):
        simulate_pair(neuron, neuron, 1.0, dt=-0.01)


def test_pair_limits_total_step_count():
    neuron = HodgkinHuxleyNeuron()
    with pytest.raises(ValueError, match="limit"):
        simulate_pair(neuron, neuron, 2001.0, dt=0.001)
