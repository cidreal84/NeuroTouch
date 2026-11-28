"""Scientific behavior and numerical checks for recurrent HH networks."""
import numpy as np

from experiments_module import load_experiment


def test_five_cell_recurrent_ring_relays_activity_without_numerical_blowup():
    run = load_experiment("06_network_dynamics.py")["run_recurrent_ring"]
    result = run(n_neurons=5, t_stop=100.0, dt=0.01)
    assert np.all(np.isfinite(result.states))
    assert result.v.min() > -82.0
    assert result.v.max() < 60.0
    assert all(times.size >= 4 for times in result.spike_times)


def test_inhibition_can_counter_excitation_at_a_near_threshold_target():
    conditions = load_experiment("06_network_dynamics.py")["run_ei_conditions"]()
    assert conditions["none"].spike_times[2].size == 0
    assert conditions["excitatory"].spike_times[2].size == 1
    assert conditions["inhibitory"].spike_times[2].size == 0
    assert conditions["excitatory_plus_inhibitory"].spike_times[2].size == 0


def test_two_subthreshold_inputs_sum_only_when_they_arrive_close_together():
    experiment = load_experiment("06_network_dynamics.py")
    timing = experiment["run_timing_sweep"]()
    single = experiment["run_single_subthreshold_input"]()
    assert single.spike_times[1].size == 0
    # The pair can trigger a spike when synchronous or 1 ms apart.
    assert timing[0.0].spike_times[2].size == 1
    assert timing[1.0].spike_times[2].size == 1
    assert timing[1.5].spike_times[2].size == 0
    assert timing[3.0].spike_times[2].size == 0


def test_network_voltage_converges_with_refined_timestep_for_multiple_synapses():
    sweep = load_experiment("06_network_dynamics.py")["run_timestep_sweep"](
        steps_ms=(0.02, 0.01, 0.005),
    )
    coarse, medium, fine = sweep[0.02], sweep[0.01], sweep[0.005]
    assert coarse.spike_times[2].size == medium.spike_times[2].size == fine.spike_times[2].size == 1
    assert abs(coarse.v[:, 2].max() - fine.v[:, 2].max()) < 0.03
    assert abs(medium.v[:, 2].max() - fine.v[:, 2].max()) < 0.001
    assert abs(coarse.spike_times[2][0] - fine.spike_times[2][0]) < 0.001


def test_ring_network_remains_finite_as_neuron_and_edge_counts_increase():
    run = load_experiment("06_network_dynamics.py")["run_size_sweep"]
    results = run(sizes=(5, 10, 25), t_stop=20.0)
    assert list(results) == [5, 10, 25]
    for n_neurons, (result, _elapsed, trace_bytes) in results.items():
        assert result.v.shape[1] == result.g_syn.shape[1] == n_neurons
        assert np.all(np.isfinite(result.states))
        assert result.v.min() > -82.0 and result.v.max() < 60.0
        assert trace_bytes > 0
    assert results[25][2] > results[5][2]
