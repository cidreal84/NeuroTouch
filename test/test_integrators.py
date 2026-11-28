"""Numerical-accuracy and stability tests for the integrators and stimuli."""
import numpy as np

from neurons.hodgkin_huxley import HodgkinHuxleyNeuron
from simulation.analysis import detect_spikes
from simulation.integrators import integrate_rk4, integrate_scipy
from simulation.runner import simulate
from simulation.stimulus import ConstantCurrent, PulseCurrent, PulseTrain


def test_rk4_solves_linear_test_ode_accurately():
    t, y = integrate_rk4(lambda t, y, i: -y, [1.0], ConstantCurrent(0.0), 0.0, 1.0, 0.1)
    assert abs(y[-1, 0] - np.exp(-1.0)) < 1e-6


def test_grid_validation():
    for bad in ((1.0, 0.5, 0.1), (0.0, 1.0, -0.1), (0.0, 1.0, 0.0)):
        try:
            integrate_rk4(lambda t, y, i: -y, [1.0], ConstantCurrent(0.0), *bad)
        except ValueError:
            continue
        raise AssertionError(f"expected ValueError for {bad}")


def test_rk4_and_scipy_reference_agree_on_action_potential():
    neuron = HodgkinHuxleyNeuron()
    stim = PulseCurrent(10.0, 5.0, 1.0)
    a = simulate(neuron, stim, 30.0, 0.01, method="rk4")
    b = simulate(neuron, stim, 30.0, 0.01, method="scipy")
    assert a.t.shape == b.t.shape
    assert np.max(np.abs(a.v - b.v)) < 0.01  # mV
    ta, tb = detect_spikes(a.t, a.v), detect_spikes(b.t, b.v)
    assert ta.size == tb.size == 1
    assert abs(ta[0] - tb[0]) < 1e-3  # ms


def test_rk4_converges_at_high_order():
    neuron = HodgkinHuxleyNeuron()
    stim = PulseCurrent(10.0, 5.0, 1.0)
    ref = simulate(neuron, stim, 30.0, 0.01, method="scipy").v
    errs = []
    for stride in (4, 2, 1):  # dt = 0.04, 0.02, 0.01 (stimulus edges on every grid)
        res = simulate(neuron, stim, 30.0, 0.01 * stride, method="rk4")
        errs.append(np.max(np.abs(res.v - ref[::stride])))
    assert errs[0] > errs[1] > errs[2]
    assert errs[0] / errs[1] > 8.0  # ideal 4th order gives 16
    assert errs[1] / errs[2] > 8.0


def test_results_are_stable_across_time_steps():
    neuron = HodgkinHuxleyNeuron()
    stim = PulseCurrent(10.0, 5.0, 1.0)
    times = []
    for dt in (0.05, 0.02, 0.01, 0.005):
        res = simulate(neuron, stim, 40.0, dt)
        assert np.all(np.isfinite(res.v))
        spikes = detect_spikes(res.t, res.v)
        assert spikes.size == 1
        times.append(spikes[0])
    assert max(times) - min(times) < 0.05  # ms


def test_long_sustained_run_is_finite_and_bounded():
    neuron = HodgkinHuxleyNeuron()
    res = simulate(neuron, ConstantCurrent(10.0), 500.0, 0.02)
    assert np.all(np.isfinite(res.v))
    assert res.v.max() < neuron.params.e_na + 5.0
    assert res.v.min() > neuron.params.e_k - 5.0


def test_pulse_and_pulse_train_stimuli():
    p = PulseCurrent(3.0, 2.0, 1.0)
    assert p(1.99) == 0.0 and p(2.0) == 3.0 and p(2.99) == 3.0 and p(3.0) == 0.0
    tr = PulseTrain(amplitude=4.0, t_on=1.0, duration=0.5, period=2.0, n_pulses=3)
    assert tr(0.5) == 0.0
    assert tr(1.2) == 4.0 and tr(1.6) == 0.0
    assert tr(3.2) == 4.0 and tr(5.2) == 4.0 and tr(7.2) == 0.0
    assert tr.breakpoints == (1.0, 1.5, 3.0, 3.5, 5.0, 5.5)
