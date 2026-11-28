"""Validation tests for the single-compartment Hodgkin-Huxley neuron.

Reference behaviour tested (squid axon parameters, 6.3 degC):
  * resting potential about -65 mV, stable
  * spike peak below E_Na, afterhyperpolarisation near but not below E_K
  * all-or-none firing, absolute refractoriness
  * repetitive firing above a sustained-current threshold, rate rising with current
  * depolarisation block at very large sustained current
  * narrower spikes at higher temperature (Q10 scaling)
Numerical bounds are deliberately generous bands around textbook behaviour, not
exact literature numbers; see docs/validation.md for the measured values.
"""
import numpy as np

from biology import gating
from neurons.hodgkin_huxley import HodgkinHuxleyNeuron
from simulation.analysis import detect_spikes, first_spike_features, steady_rate_hz
from simulation.runner import simulate
from simulation.stimulus import ConstantCurrent, PulseCurrent

DT = 0.01


def _pulse(neuron, amp, t_on=5.0, dur=1.0, t_stop=40.0, dt=DT):
    return simulate(neuron, PulseCurrent(amp, t_on, dur), t_stop, dt)


def _sustained(neuron, amp, t_stop=200.0, dt=DT):
    return simulate(neuron, PulseCurrent(amp, 10.0, t_stop - 10.0), t_stop, dt)


# ------------------------------------------------------------------ resting state
def test_resting_potential_is_about_minus_65_mV():
    rest = HodgkinHuxleyNeuron().resting_state()
    assert abs(rest[0] - (-65.0)) < 0.05


def test_rest_is_a_fixed_point_with_steady_state_gates():
    neuron = HodgkinHuxleyNeuron()
    rest = neuron.resting_state()
    assert np.max(np.abs(neuron.rhs(0.0, rest, 0.0))) < 1e-9
    m_inf, h_inf, n_inf = gating.gate_steady_states(rest[0])
    assert np.allclose(rest[1:], [m_inf, h_inf, n_inf])
    assert abs(sum(neuron.currents(*rest))) < 1e-9


def test_rest_independent_of_temperature():
    r1 = HodgkinHuxleyNeuron(temperature_c=6.3).resting_state()
    r2 = HodgkinHuxleyNeuron(temperature_c=25.0).resting_state()
    assert np.allclose(r1, r2)


def test_no_drift_at_rest():
    res = simulate(HodgkinHuxleyNeuron(), ConstantCurrent(0.0), 200.0, DT)
    assert np.ptp(res.v) < 1e-6


def test_rest_is_stable_to_small_perturbation():
    neuron = HodgkinHuxleyNeuron()
    y0 = neuron.resting_state()
    y0[0] += 5.0  # 5 mV depolarisation, subthreshold
    res = simulate(neuron, ConstantCurrent(0.0), 100.0, DT, y0=y0)
    assert len(detect_spikes(res.t, res.v)) == 0
    assert abs(res.v[-1] - neuron.resting_state()[0]) < 0.1


# ----------------------------------------------------------- single action potential
def test_subthreshold_stimuli_do_not_spike():
    neuron = HodgkinHuxleyNeuron()
    res = _pulse(neuron, 5.0)  # 1 ms, 5 uA/cm^2
    assert len(detect_spikes(res.t, res.v)) == 0
    assert res.v.max() < -55.0
    res = _sustained(neuron, 2.0)  # weak sustained current
    assert len(detect_spikes(res.t, res.v)) == 0


def test_brief_suprathreshold_pulse_gives_exactly_one_action_potential():
    neuron = HodgkinHuxleyNeuron()
    res = _pulse(neuron, 10.0)
    assert len(detect_spikes(res.t, res.v)) == 1
    f = first_spike_features(res.t, res.v)
    p = neuron.params
    assert 30.0 < f["peak_v"] < p.e_na               # overshoot, bounded by E_Na
    assert 95.0 < f["amplitude"] < 115.0
    assert 1.0 < f["half_width"] < 2.5               # ms at 6.3 degC
    assert p.e_k - 0.5 < f["trough_v"] < -70.0       # undershoot toward E_K, not below it
    assert abs(res.v[-1] - neuron.resting_state()[0]) < 1.0  # returns to rest


def test_action_potential_is_all_or_none():
    neuron = HodgkinHuxleyNeuron()
    peaks = []
    for amp in (8.0, 10.0, 20.0, 50.0):
        res = _pulse(neuron, amp)
        assert len(detect_spikes(res.t, res.v)) == 1
        peaks.append(res.v.max())
    assert max(peaks) - min(peaks) < 8.0  # 6x stronger stimulus, nearly identical spike
    assert _pulse(neuron, 6.0).v.max() < -55.0  # just below threshold: graded, no spike


def test_threshold_for_1ms_pulse_lies_between_6_and_8_uA_cm2():
    # Regression check of the model's own threshold (measured here, not a literature value).
    neuron = HodgkinHuxleyNeuron()
    below, above = _pulse(neuron, 6.0), _pulse(neuron, 8.0)
    assert len(detect_spikes(below.t, below.v)) == 0
    assert len(detect_spikes(above.t, above.v)) == 1


def test_absolute_refractory_period():
    neuron = HodgkinHuxleyNeuron()

    def two_pulses(gap):
        class Two:
            piecewise_constant = True
            breakpoints = (5.0, 6.0, 5.0 + gap, 6.0 + gap)
            def __call__(self, t):
                return 20.0 if (5.0 <= t < 6.0 or 5.0 + gap <= t < 6.0 + gap) else 0.0
        return simulate(neuron, Two(), 60.0, DT)

    close = two_pulses(2.0)   # second pulse during the first spike
    far = two_pulses(30.0)    # second pulse after full recovery
    assert len(detect_spikes(close.t, close.v)) == 1
    assert len(detect_spikes(far.t, far.v)) == 2


# ------------------------------------------------------------- repetitive firing
def test_sustained_current_onset_of_repetitive_firing():
    neuron = HodgkinHuxleyNeuron()
    weak = _sustained(neuron, 5.0)
    strong = _sustained(neuron, 7.0)
    assert len(detect_spikes(weak.t, weak.v)) <= 1
    assert len(detect_spikes(strong.t, strong.v)) >= 8


def test_firing_rate_increases_with_current():
    neuron = HodgkinHuxleyNeuron()
    rates = []
    for amp in (8.0, 10.0, 20.0, 50.0):
        res = _sustained(neuron, amp)
        rates.append(steady_rate_hz(detect_spikes(res.t, res.v)))
    assert all(b > a for a, b in zip(rates, rates[1:]))
    assert 40.0 < rates[1] < 100.0  # ~50-70 Hz at 10 uA/cm^2 for squid axon at 6.3 degC


def test_depolarisation_block_at_very_large_sustained_current():
    neuron = HodgkinHuxleyNeuron()
    res = _sustained(neuron, 100.0)
    assert np.all(np.isfinite(res.v))
    assert len(detect_spikes(res.t, res.v)) <= 2  # fires then stops: sodium inactivated


# ------------------------------------------------------------------- invariants
def test_gating_variables_remain_probabilities():
    neuron = HodgkinHuxleyNeuron()
    for res in (_pulse(neuron, 10.0), _sustained(neuron, 10.0), _sustained(neuron, 100.0)):
        for g in (res.m, res.h, res.n):
            assert g.min() > -1e-6 and g.max() < 1.0 + 1e-6


def test_current_balance_identity():
    # C dV/dt must equal I_ext - I_Na - I_K - I_L at every stored point.
    neuron = HodgkinHuxleyNeuron()
    res = _pulse(neuron, 10.0)
    for k in range(0, res.t.size, 97):
        y = np.array([res.v[k], res.m[k], res.h[k], res.n[k]])
        dv = neuron.rhs(res.t[k], y, res.i_ext[k])[0]
        balance = res.i_ext[k] - res.i_na[k] - res.i_k[k] - res.i_leak[k]
        assert abs(neuron.params.c_m * dv - balance) < 1e-9


# ------------------------------------------------------------------ temperature
def test_higher_temperature_gives_narrower_spikes():
    cold = HodgkinHuxleyNeuron(temperature_c=6.3)
    warm = HodgkinHuxleyNeuron(temperature_c=18.5)
    rc = _pulse(cold, 20.0, dt=0.005)
    rw = _pulse(warm, 20.0, dt=0.005)
    wc = first_spike_features(rc.t, rc.v)["half_width"]
    ww = first_spike_features(rw.t, rw.v)["half_width"]
    assert ww < 0.5 * wc
