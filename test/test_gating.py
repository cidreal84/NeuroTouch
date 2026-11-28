"""Tests for biology/gating.py (HH rate functions, steady states, temperature)."""
import numpy as np

from biology import gating


def test_rate_functions_finite_and_continuous_at_removable_singularities():
    # alpha_n has 0/0 form at V=-55 (limit 0.1/ms); alpha_m at V=-40 (limit 1.0/ms).
    for fn, v0, limit in ((gating.alpha_n, -55.0, 0.1), (gating.alpha_m, -40.0, 1.0)):
        at = fn(v0)
        assert np.isfinite(at)
        assert abs(at - limit) < 1e-12
        for dv in (1e-9, 1e-7, 1e-4, 1e-2):
            assert abs(fn(v0 + dv) - limit) < 0.2 * dv + 1e-9
            assert abs(fn(v0 - dv) - limit) < 0.2 * dv + 1e-9


def test_scalar_and_array_paths_agree():
    v = np.array([-100.0, -65.0, -55.0, -40.0, 0.0, 40.0])
    for fn in (gating.alpha_n, gating.beta_n, gating.alpha_m, gating.beta_m,
               gating.alpha_h, gating.beta_h):
        arr = fn(v)
        for vi, ai in zip(v, arr):
            assert abs(fn(float(vi)) - ai) < 1e-12


def test_steady_states_at_rest_match_standard_values():
    # Textbook values for the HH model at V = -65 mV (e.g. Dayan & Abbott; Gerstner et al.).
    m_inf, h_inf, n_inf = gating.gate_steady_states(-65.0)
    assert abs(m_inf - 0.0529) < 5e-4
    assert abs(h_inf - 0.5961) < 5e-4
    assert abs(n_inf - 0.3177) < 5e-4


def test_steady_states_are_probabilities_and_time_constants_positive():
    v = np.linspace(-120.0, 80.0, 401)
    for x_inf in gating.gate_steady_states(v):
        assert np.all(x_inf >= 0.0) and np.all(x_inf <= 1.0)
    for tau in gating.gate_time_constants(v):
        assert np.all(tau > 0.0) and np.all(np.isfinite(tau))


def test_activation_increases_and_inactivation_decreases_with_depolarisation():
    v = np.linspace(-80.0, 20.0, 201)
    m_inf, h_inf, n_inf = gating.gate_steady_states(v)
    assert np.all(np.diff(m_inf) > 0)
    assert np.all(np.diff(n_inf) > 0)
    assert np.all(np.diff(h_inf) < 0)


def test_sodium_activation_is_faster_than_inactivation_and_potassium():
    # The separation of time scales (tau_m << tau_h, tau_n) underlies the spike upstroke.
    tau_m, tau_h, tau_n = gating.gate_time_constants(-65.0)
    assert tau_m < 0.5 * tau_n
    assert tau_m < 0.5 * tau_h


def test_temperature_factor_q10():
    assert gating.temperature_factor(6.3) == 1.0
    assert abs(gating.temperature_factor(16.3) - 3.0) < 1e-12
    assert abs(gating.temperature_factor(26.3) - 9.0) < 1e-12
    assert gating.temperature_factor(0.0) < 1.0


def test_time_constants_scale_inversely_with_phi():
    base = gating.gate_time_constants(-30.0, phi=1.0)
    fast = gating.gate_time_constants(-30.0, phi=3.0)
    for b, f in zip(base, fast):
        assert abs(b / f - 3.0) < 1e-12
