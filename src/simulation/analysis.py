"""Spike detection and waveform measurements (time in ms, voltage in mV)."""
from __future__ import annotations

import numpy as np


def detect_spikes(t, v, threshold: float = 0.0) -> np.ndarray:
    """Times (ms) of upward threshold crossings, linearly interpolated.

    HH spikes cross 0 mV once on the way up, so no refractory logic is needed
    for this model; a noisy or multi-compartment model would need hysteresis.
    """
    t = np.asarray(t)
    v = np.asarray(v)
    idx = np.where((v[:-1] < threshold) & (v[1:] >= threshold))[0]
    frac = (threshold - v[idx]) / (v[idx + 1] - v[idx])
    return t[idx] + frac * (t[idx + 1] - t[idx])


def detect_network_spikes(t, voltages, threshold: float = 0.0) -> tuple[np.ndarray, ...]:
    """Detect upward crossings for voltage shaped ``(time, neuron)``."""
    values = np.asarray(voltages)
    if values.ndim != 2 or values.shape[0] != len(t):
        raise ValueError("voltages must have shape (len(t), n_neurons)")
    return tuple(detect_spikes(t, values[:, i], threshold) for i in range(values.shape[1]))


def mean_rate_hz(spike_times, t_start: float, t_stop: float) -> float:
    """Spikes per second over [t_start, t_stop) (times in ms)."""
    if not t_stop > t_start:
        raise ValueError("t_stop must be greater than t_start")
    spike_times = np.asarray(spike_times)
    count = np.sum((spike_times >= t_start) & (spike_times < t_stop))
    return float(count) / (t_stop - t_start) * 1000.0


def steady_rate_hz(spike_times) -> float:
    """Firing rate from the last inter-spike interval (adapted/steady rate). NaN if < 2 spikes."""
    spike_times = np.asarray(spike_times)
    if spike_times.size < 2:
        return float("nan")
    return 1000.0 / float(spike_times[-1] - spike_times[-2])


_HALF_WIDTH_BACK_MS = 2.0
_HALF_WIDTH_FORWARD_MS = 20.0


def first_spike_features(t, v, threshold: float = 0.0, ahp_window_ms: float = 15.0) -> dict:
    """Measure the first action potential in a trace.

    Returns dict with: v_rest (first sample), peak_v, peak_time, amplitude
    (peak - v_rest), half_width (ms, at half amplitude), trough_v (minimum within
    ahp_window_ms after the peak: the afterhyperpolarisation), threshold_crossing_time.
    """
    t = np.asarray(t)
    v = np.asarray(v)
    up = detect_spikes(t, v, threshold)
    if up.size == 0:
        raise ValueError("no spike found")
    i_cross = int(np.searchsorted(t, up[0]))
    below = np.where(v[i_cross:] < threshold)[0]
    i_end = i_cross + (below[0] if below.size else len(v) - i_cross)
    i_peak = i_cross + int(np.argmax(v[i_cross:i_end + 1]))
    v_rest = float(v[0])
    peak_v = float(v[i_peak])
    half = v_rest + 0.5 * (peak_v - v_rest)

    def crossing(i_a, i_b, rising):
        seg = v[i_a:i_b + 1]
        cond = (seg[:-1] < half) & (seg[1:] >= half) if rising else (seg[:-1] >= half) & (seg[1:] < half)
        j = np.where(cond)[0]
        if j.size == 0:
            return float("nan")
        j = i_a + int(j[0])
        return float(t[j] + (half - v[j]) / (v[j + 1] - v[j]) * (t[j + 1] - t[j]))

    # Search windows are defined in time (2 ms back, 20 ms forward), not sample counts, so the
    # result does not depend on dt. At dt = 0.01 ms these equal the former 200 / 2000 samples.
    i_lo = int(np.searchsorted(t, t[i_cross] - _HALF_WIDTH_BACK_MS))
    i_hi = min(len(v) - 1, int(np.searchsorted(t, t[i_peak] + _HALF_WIDTH_FORWARD_MS)))
    t_up = crossing(i_lo, i_peak, True)
    t_down = crossing(i_peak, i_hi, False)
    win = (t >= t[i_peak]) & (t <= t[i_peak] + ahp_window_ms)
    return {
        "v_rest": v_rest,
        "peak_v": peak_v,
        "peak_time": float(t[i_peak]),
        "amplitude": peak_v - v_rest,
        "half_width": t_down - t_up,
        "trough_v": float(v[win].min()),
        "threshold_crossing_time": float(up[0]),
    }
