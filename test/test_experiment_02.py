"""Tests for Experiment 02 (sustained current vs firing frequency).

The experiment file name starts with a digit, so it is loaded by path with importlib.
Importing it must have no side effects (no simulation, no files written).
"""
import dataclasses
import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from neurons.hodgkin_huxley import HodgkinHuxleyNeuron
from simulation.analysis import detect_spikes
from simulation.runner import simulate

_PATH = Path(__file__).resolve().parents[1] / "experiments" / "02_current_frequency.py"
_spec = importlib.util.spec_from_file_location("exp02", _PATH)
exp02 = importlib.util.module_from_spec(_spec)
sys.modules["exp02"] = exp02  # needed so @dataclass can resolve its module
_spec.loader.exec_module(exp02)


@pytest.fixture(scope="module")
def experiment():
    return exp02.run_experiment()


# --------------------------------------------------------------- protocol constants
def test_protocol_matches_specification():
    assert exp02.CURRENTS_UA_CM2 == (10.0, 15.0, 20.0)
    assert exp02.CONTROL_UA_CM2 == 10.0
    assert exp02.T_STOP_MS == 200.0
    assert exp02.T_ON_MS == 10.0
    assert exp02.DT_MS == 0.01
    assert exp02.METHOD == "rk4"
    lo, hi = exp02.MEASUREMENT_WINDOW_MS
    assert exp02.T_ON_MS < lo < hi <= exp02.T_STOP_MS


def test_stimulus_is_zero_before_onset_and_constant_during():
    for amp in exp02.CURRENTS_UA_CM2:
        stim = exp02.make_stimulus(amp)
        assert stim(0.0) == 0.0
        assert stim(exp02.T_ON_MS - 1e-9) == 0.0
        assert stim(exp02.T_ON_MS) == amp
        assert stim(100.0) == amp
        assert stim(exp02.T_STOP_MS - 1e-9) == amp
        assert stim(exp02.T_STOP_MS) == 0.0  # nothing on after the intended period


# ------------------------------------------------------------ measurement arithmetic
def test_measure_known_spike_times_exact_values():
    r = exp02.measure([20.0, 30.0, 45.0], window_ms=(25.0, 50.0), current_ua_cm2=7.0)
    assert r.n_spikes == 3
    assert r.isis_ms == [10.0, 15.0]
    assert r.last_isi_ms == 15.0
    assert r.steady_rate_hz == pytest.approx(1000.0 / 15.0)
    assert r.n_spikes_in_window == 2                       # 30 and 45; 20 is outside
    assert r.mean_rate_window_hz == pytest.approx(2 / 25.0 * 1000.0)
    assert r.last_isi_vs_previous_pct == pytest.approx(50.0)


def test_window_is_half_open():
    r = exp02.measure([10.0, 20.0], window_ms=(10.0, 20.0))
    assert r.n_spikes_in_window == 1  # includes 10.0, excludes 20.0


@pytest.mark.parametrize("spikes", [[], [42.0]])
def test_fewer_than_two_spikes_gives_undefined_steady_rate(spikes):
    r = exp02.measure(spikes, current_ua_cm2=1.0)
    assert r.n_spikes == len(spikes)
    assert r.steady_rate_hz is None            # not 0, not NaN, not invented
    assert r.last_isi_ms is None
    assert r.isis_ms == []
    assert r.last_isi_vs_previous_pct is None


def test_zero_spikes_in_window_is_a_real_zero_but_steady_rate_stays_undefined():
    r = exp02.measure([], window_ms=(110.0, 200.0))
    assert r.mean_rate_window_hz == 0.0
    assert r.steady_rate_hz is None


def test_subthreshold_current_is_silent_and_reported_as_undefined():
    _, _, runs = exp02.run_experiment(currents=(0.0,))
    _, res = runs[0]
    assert res.n_spikes == 0
    assert res.steady_rate_hz is None
    assert res.mean_rate_window_hz == 0.0


def test_comparison_text_does_not_compare_undefined_rates():
    a = exp02.measure([], current_ua_cm2=10.0)
    b = exp02.measure([20.0, 40.0], current_ua_cm2=20.0)
    assert "cannot be answered" in exp02.research_question_answer([a, b])
    assert "not possible" in exp02.comparison_to_control([a, b])[0]


def test_research_question_reports_direction_from_data_not_assumption():
    low_rate = exp02.measure([20.0, 40.0])    # last ISI 20 ms -> 50 Hz
    high_rate = exp02.measure([20.0, 30.0])   # last ISI 10 ms -> 100 Hz
    at = lambda r, amp: dataclasses.replace(r, current_ua_cm2=amp)
    assert "INCREASED" in exp02.research_question_answer([at(low_rate, 10.0), at(high_rate, 20.0)])
    assert "DECREASED" in exp02.research_question_answer([at(high_rate, 10.0), at(low_rate, 20.0)])
    assert "UNCHANGED" in exp02.research_question_answer([at(low_rate, 10.0), at(low_rate, 20.0)])


# ------------------------------------------------------------------ real simulation
def test_all_conditions_share_the_same_initial_state(experiment):
    neuron, y0, runs = experiment
    for sim, _ in runs:
        assert np.array_equal([sim.v[0], sim.m[0], sim.h[0], sim.n[0]], y0)
        assert sim.method == "rk4"
        assert sim.dt == pytest.approx(0.01)
        assert sim.temperature_c == neuron.temperature_c
        assert sim.t[-1] == pytest.approx(200.0)


def test_baseline_is_quiescent_and_stimulus_timing_is_exact(experiment):
    for sim, res in experiment[2]:
        before = sim.t < exp02.T_ON_MS - 1e-6
        assert np.all(sim.i_ext[before] == 0.0)
        assert np.max(np.abs(sim.v[before] - sim.v[0])) < 1e-6   # no drift at rest
        assert all(s > exp02.T_ON_MS for s in res.spike_times_ms)


def test_simulated_values_are_finite_and_gates_bounded(experiment):
    for sim, res in experiment[2]:
        assert np.all(np.isfinite(sim.v))
        for g in (sim.m, sim.h, sim.n):
            assert g.min() >= 0.0 and g.max() <= 1.0
        assert res.n_spikes >= 2  # all three conditions fire repetitively in this model


def test_control_reproduces_experiment_01_repetitive_firing_protocol(experiment):
    """Control == Experiment 01's tonic run (same stimulus call), so rates must match."""
    from simulation.stimulus import PulseCurrent
    neuron = HodgkinHuxleyNeuron()
    tonic = simulate(neuron, PulseCurrent(10.0, 10.0, 190.0), 200.0, dt=0.01)
    expected = detect_spikes(tonic.t, tonic.v)
    control = experiment[2][0][1]
    assert np.allclose(control.spike_times_ms, expected, atol=0, rtol=0)


def test_rk4_steady_rates_agree_with_adaptive_reference_solver():
    """The measured last ISI must not be an RK4 artefact: compare with DOP853."""
    neuron = HodgkinHuxleyNeuron()
    y0 = neuron.resting_state()
    for amp in exp02.CURRENTS_UA_CM2:
        stim = exp02.make_stimulus(amp)
        rk4 = simulate(neuron, stim, 200.0, 0.01, method="rk4", y0=y0)
        ref = simulate(neuron, stim, 200.0, 0.01, method="scipy", y0=y0)
        a = exp02.measure(detect_spikes(rk4.t, rk4.v))
        b = exp02.measure(detect_spikes(ref.t, ref.v))
        assert a.n_spikes == b.n_spikes
        assert abs(a.last_isi_ms - b.last_isi_ms) < 0.01          # ms
        assert abs(a.steady_rate_hz - b.steady_rate_hz) < 0.1     # Hz


def test_outputs_are_written(tmp_path):
    out = tmp_path / "02"
    results = exp02.main(argv=[], out_dir=out)
    assert len(results) == 3
    for name in ("voltage_traces.png", "current_vs_frequency.png", "results.json", "results.csv"):
        assert (out / name).stat().st_size > 0
    import json
    doc = json.loads((out / "results.json").read_text())
    assert "not an experimental biological measurement" in doc["data_kind"]
    assert all(c["steady_rate_hz"] is None or math.isfinite(c["steady_rate_hz"])
               for c in doc["conditions"])
