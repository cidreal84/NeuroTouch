"""Edge-case hardening and characterisation tests (added after an external code review).

Regression values below describe THIS implementation's behaviour; they are not literature values.
"""
import csv
from dataclasses import replace

import numpy as np

from interface.results import CSV_COLUMNS, export_csv
from interface.session import SimulationSession
from interface.settings import PARAMETER_SPECS, default_settings
from neurons.hodgkin_huxley import HodgkinHuxleyNeuron
from simulation.analysis import detect_spikes, first_spike_features, mean_rate_hz
from simulation.runner import simulate
from simulation.stimulus import ConstantCurrent, PulseCurrent, PulseTrain

NEURON = HodgkinHuxleyNeuron()


def _raises(exc, fn, *a):
    try:
        fn(*a)
    except exc:
        return True
    return False


def test_pulse_train_rejects_bad_period_and_count():
    assert _raises(ValueError, PulseTrain, 10.0, 1.0, 1.0, 0.0, 3)
    assert _raises(ValueError, PulseTrain, 10.0, 1.0, 1.0, -5.0, 3)
    assert _raises(ValueError, PulseTrain, 10.0, 1.0, 1.0, 10.0, -1)
    assert PulseTrain(10.0, 1.0, 1.0, 10.0, 3)(11.5) == 10.0      # valid input unchanged


def test_mean_rate_rejects_empty_or_reversed_interval():
    assert _raises(ValueError, mean_rate_hz, [1.0], 5.0, 5.0)
    assert _raises(ValueError, mean_rate_hz, [1.0], 10.0, 5.0)
    assert mean_rate_hz([1.0, 2.0, 3.0], 0.0, 10.0) == 300.0


def test_first_spike_half_width_is_independent_of_time_step():
    widths = []
    for dt in (0.02, 0.005, 0.001, 0.0005):          # 0.0005 ms used to fall outside the sample window
        r = simulate(NEURON, PulseCurrent(20.0, 5.0, 1.0), 20.0, dt)
        widths.append(first_spike_features(r.t, r.v)["half_width"])
    assert not np.any(np.isnan(widths))
    assert max(widths) - min(widths) < 0.01


def test_rk4_pulse_edge_shift_is_bounded_by_half_a_step():
    # Documented limitation: RK4 samples a piecewise-constant stimulus at step midpoints, so an
    # off-grid edge moves by up to dt/2. Aligned edges are accurate.
    def first_spike(dt, t_on):
        r = simulate(NEURON, PulseCurrent(7.0, t_on, 1.0), 15.0, dt)
        return detect_spikes(r.t, r.v)[0]
    dt = 0.05
    assert abs(first_spike(dt, 5.00) - first_spike(0.001, 5.00)) < 0.002          # on grid
    assert abs(first_spike(dt, 5.02) - first_spike(0.001, 5.02)) <= dt / 2 + 1e-3  # off grid


def _sustained(i, t_stop=300.0):
    return simulate(NEURON, ConstantCurrent(float(i)), t_stop, 0.01)


def test_depolarisation_block_reaches_a_fixed_point_at_high_current():
    r = _sustained(200)
    late = r.t >= 200
    assert len(detect_spikes(r.t, r.v, 0.0)) == 1                  # one full spike, then no more
    assert np.ptp(r.v[late]) < 0.01                                # steady depolarised state
    assert r.v[late].mean() > r.v[0] + 15.0                        # clearly depolarised vs rest
    assert r.h[late].max() < 0.1                                   # sodium inactivated


def test_100_uA_cm2_keeps_oscillating_below_zero_mV_after_the_first_spike():
    r = _sustained(100)
    late = r.t >= 200
    assert len(detect_spikes(r.t, r.v, 0.0)) == 1                  # only the first spike reaches 0 mV
    assert np.ptp(r.v[late]) > 10.0 and r.v[late].max() < -10.0    # sub-threshold oscillation persists
    assert len(detect_spikes(r.t, r.v, -20.0)) >= 3


def test_csv_without_settings_is_unchanged_plain_csv(tmp_path):
    out = SimulationSession(replace(default_settings(), duration_ms=5.0)).run()
    path = export_csv(out.result, tmp_path / "plain.csv")
    assert path.read_text().splitlines()[0] == ",".join(CSV_COLUMNS)


def test_csv_with_settings_records_every_setting_and_stays_machine_readable(tmp_path):
    s = replace(default_settings(), i_applied=12.5, g_na=100.0, c_m=2.0, duration_ms=5.0)
    out = SimulationSession(s).run()
    path = export_csv(out.result, tmp_path / "meta.csv", s)
    lines = path.read_text().splitlines()
    meta = [ln for ln in lines if ln.startswith("# ")]
    assert lines[len(meta)] == ",".join(CSV_COLUMNS)               # header row follows the comments
    for spec in PARAMETER_SPECS:
        assert any(ln.startswith(f"# {spec.key} = ") for ln in meta), spec.key
    assert any("i_applied = 12.5" in ln for ln in meta) and any("g_na = 100.0" in ln for ln in meta)
    data = np.genfromtxt(path, delimiter=",", names=True, skip_header=len(meta))
    assert data.shape[0] == out.result.t.size and np.allclose(data["V_mV"], out.result.v, atol=1e-8)
    with open(path, newline="") as fh:                              # csv module + comment stripping
        rows = list(csv.reader(ln for ln in fh if not ln.startswith("#")))
    assert tuple(rows[0]) == CSV_COLUMNS and len(rows) == out.result.t.size + 1
