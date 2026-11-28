"""Direct comparison with Hodgkin & Huxley (1952), J. Physiol. 117:500-544.

Source of every reference number below (typed from the paper, checked against the PDF):
  * eqns (12),(13),(20),(21),(23),(24), p. 519 - rate constants
  * Table 3, p. 520                            - constants
  * Table 4, p. 527                            - characteristics of calculated action potentials
  * Fig. 12 / p. 535                           - threshold (6 mV: no spike, 7 mV: spike)

The paper's V is a displacement from rest, depolarisation NEGATIVE. Here V_abs = -65 - V_paper.
"Membrane action potential" = zero applied current after an instantaneous displacement V0, gates at
their resting values (p. 522). Displacements are measured from this implementation's own rest.
Tolerances are 1-2 %: the paper quotes 3-4 significant figures and integrated by hand (Hartree).
Quantities that depend on paper step-size resolution (the +0.012 ms peak-interval at 18.5 C) are not tested.
"""
import numpy as np

from biology import gating as g
from biology.constants import SQUID_AXON_HH1952 as P
from neurons.hodgkin_huxley import HodgkinHuxleyNeuron
from simulation.runner import simulate
from simulation.stimulus import ConstantCurrent


def test_rate_functions_equal_paper_equations_in_original_sign_convention():
    vp = np.linspace(-120, 60, 3601) + 0.0137            # displacement, depolarisation negative
    paper = (0.01 * (vp + 10) / (np.exp((vp + 10) / 10) - 1), 0.125 * np.exp(vp / 80),      # (12),(13)
             0.1 * (vp + 25) / (np.exp((vp + 25) / 10) - 1), 4 * np.exp(vp / 18),            # (20),(21)
             0.07 * np.exp(vp / 20), 1 / (np.exp((vp + 30) / 10) + 1))                       # (23),(24)
    v = -65.0 - vp
    ours = (g.alpha_n(v), g.beta_n(v), g.alpha_m(v), g.beta_m(v), g.alpha_h(v), g.beta_h(v))
    for a, b in zip(paper, ours):
        assert np.allclose(a, b, rtol=1e-10, atol=0)


def test_constants_equal_table_3_converted_to_absolute_voltage():
    assert (P.c_m, P.g_na_max, P.g_k_max, P.g_leak) == (1.0, 120.0, 36.0, 0.3)
    assert P.e_na == -65.0 + 115.0 and P.e_k == -65.0 - 12.0
    assert abs(P.e_leak - (-65.0 + 10.613)) < 1e-12
    assert (P.reference_temperature_c, P.q10) == (6.3, 3.0)


def test_q10_factor_at_18_5_c_is_close_to_papers_quoted_value():
    # p. 526 quotes 3.84; 3**((18.5-6.3)/10) = 3.82 (0.5 % apart: the paper's rounding)
    assert abs(g.temperature_factor(18.5) - 3.84) < 0.03


def _spike(x0=15.0, temp=6.3, anode_break=False, t_stop=8.0, dt=0.002):   # anode break needs t_stop ~ 20
    neuron = HodgkinHuxleyNeuron(temperature_c=temp)
    rest = neuron.resting_state()
    if anode_break:                                         # held 30 mV hyperpolarised, I = 0 (p. 535-6)
        v0 = rest[0] - 30.0
        y0 = np.array([v0, *g.gate_steady_states(v0)])
    else:
        y0 = rest.copy()
        y0[0] += x0
    r = simulate(neuron, ConstantCurrent(0.0), t_stop, dt, y0=y0)
    x, t = r.v - rest[0], r.t
    ip = int(np.argmax(x))
    gtot = P.g_na_max * r.m**3 * r.h + P.g_k_max * r.n**4 + P.g_leak
    # NaN when a crossing does not exist (e.g. a 90 mV start is already above 20 mV; subthreshold runs)
    up = np.where((x[:ip] < 20) & (x[1:ip + 1] >= 20))[0]
    dn = np.where((x[ip:-1] > 0) & (x[ip + 1:] <= 0))[0]
    return dict(height=x.max(), g_peak=gtot.max(),
                rise=t[ip] - t[up[0]] if up.size else np.nan,
                fall=t[ip + dn[0]] - t[ip] if dn.size else np.nan,
                max_rate=np.gradient(r.v, t).max()), x


def _check(measured, **expected):
    for key, (value, rel) in expected.items():
        assert abs(measured[key] - value) <= rel * value, (key, measured[key], value)


def test_table4_membrane_ap_15mv_at_6_3c():
    m, _ = _spike(15)
    _check(m, height=(105.4, 0.01), g_peak=(37.0, 0.01), rise=(0.59, 0.02), fall=(2.21, 0.02), max_rate=(311, 0.01))


def test_table4_membrane_ap_7mv_90mv_100mv_at_6_3c():
    _check(_spike(7)[0], height=(102.1, 0.01), g_peak=(33.4, 0.01), rise=(0.62, 0.02), max_rate=(277, 0.01))
    _check(_spike(90)[0], height=(108.5, 0.01), g_peak=(44.8, 0.01))
    _check(_spike(100)[0], height=(108.8, 0.01), g_peak=(45.5, 0.01))


def test_table4_anode_break_at_6_3c():
    m, _ = _spike(anode_break=True, t_stop=20.0)
    _check(m, height=(112.1, 0.01), g_peak=(53.4, 0.01), rise=(0.50, 0.02), fall=(2.54, 0.02), max_rate=(414, 0.01))


def test_table4_membrane_ap_15mv_at_18_5c():
    m, _ = _spike(15, temp=18.5, t_stop=4.0, dt=0.001)
    _check(m, height=(96.8, 0.01), g_peak=(30.7, 0.01), rise=(0.275, 0.02), fall=(0.61, 0.02), max_rate=(564, 0.01))


def test_threshold_lies_between_6_and_7_mv_as_in_figure_12():
    assert _spike(6.0, t_stop=12.0)[0]["height"] < 30        # subthreshold: no spike
    assert _spike(7.0, t_stop=12.0)[0]["height"] > 90        # spike
