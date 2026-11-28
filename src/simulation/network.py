"""One-way chemical coupling between two Hodgkin-Huxley neurons.

The presynaptic cell remains an ordinary HH neuron. Each upward crossing of
``threshold_mv`` schedules a conductance event after ``delay_ms``. Events use
an instantaneous rise or normalized double-exponential rise/decay kinetics.
The synaptic outward current is
``g_syn * (V_post - e_syn_mv)`` and is included in the postsynaptic membrane
equation. This is a spike-triggered conductance approximation: it does not
model presynaptic calcium, vesicle release, transmitter concentration, or
receptor-state kinetics.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np

from neurons.hodgkin_huxley import HodgkinHuxleyNeuron
from simulation.stimulus import ConstantCurrent

MAX_NETWORK_STEPS = 2_000_000


@dataclass(frozen=True)
class ExponentialSynapse:
    """Spike-triggered conductance (weight in mS/cm^2, times in ms).

    ``weight`` is the peak conductance contributed by one isolated event.
    ``rise_tau_ms=0`` retains an instantaneous jump followed by exponential
    decay. A positive rise constant selects normalized double-exponential
    kinetics. The reversal potential controls whether the synapse is
    depolarizing (typically 0 mV) or hyperpolarizing (typically -80 mV).
    """

    weight: float = 0.2
    tau_ms: float = 2.0
    e_syn_mv: float = 0.0
    threshold_mv: float = 0.0
    delay_ms: float = 0.0
    rise_tau_ms: float = 0.0

    @classmethod
    def excitatory(cls, **kwargs) -> "ExponentialSynapse":
        """Construct a depolarizing synapse preset."""
        return cls(e_syn_mv=0.0, **kwargs)

    @classmethod
    def inhibitory(cls, **kwargs) -> "ExponentialSynapse":
        """Construct a hyperpolarizing synapse preset."""
        return cls(e_syn_mv=-80.0, **kwargs)

    def __post_init__(self) -> None:
        for name in (
            "weight", "tau_ms", "e_syn_mv", "threshold_mv", "delay_ms",
            "rise_tau_ms",
        ):
            value = getattr(self, name)
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        if self.weight < 0.0:
            raise ValueError("weight must be non-negative")
        if self.tau_ms <= 0.0:
            raise ValueError("tau_ms must be positive")
        if self.delay_ms < 0.0:
            raise ValueError("delay_ms must be non-negative")
        if self.rise_tau_ms < 0.0:
            raise ValueError("rise_tau_ms must be non-negative")
        if self.rise_tau_ms >= self.tau_ms and self.rise_tau_ms > 0.0:
            raise ValueError("rise_tau_ms must be less than tau_ms")

    @property
    def _peak_fraction(self) -> float:
        """Peak of exp(-t/tau_decay)-exp(-t/tau_rise), for unit event traces."""
        if self.rise_tau_ms == 0.0:
            return 1.0
        tr, td = self.rise_tau_ms, self.tau_ms
        t_peak = math.log(td / tr) / (1.0 / tr - 1.0 / td)
        return math.exp(-t_peak / td) - math.exp(-t_peak / tr)


@dataclass
class CoupledPairResult:
    """Full-resolution traces for a directed presynaptic-to-postsynaptic pair."""

    t: np.ndarray
    pre_v: np.ndarray
    pre_m: np.ndarray
    pre_h: np.ndarray
    pre_n: np.ndarray
    post_v: np.ndarray
    post_m: np.ndarray
    post_h: np.ndarray
    post_n: np.ndarray
    g_syn: np.ndarray
    i_syn_out: np.ndarray
    i_pre: np.ndarray
    i_post: np.ndarray
    pre_spikes: np.ndarray
    post_spikes: np.ndarray
    dt: float
    method: str = "rk4"


def _input_value(stimulus, t: float) -> float:
    return float(stimulus(t))


def _initial_state(neuron: HodgkinHuxleyNeuron, y0) -> np.ndarray:
    if y0 is None:
        return neuron.resting_state()
    state = np.asarray(y0, dtype=float)
    if state.shape != (4,) or not np.all(np.isfinite(state)):
        raise ValueError("each initial state must be a finite [V, m, h, n] vector")
    return state.copy()


def simulate_pair(
    pre_neuron: HodgkinHuxleyNeuron,
    post_neuron: HodgkinHuxleyNeuron,
    t_stop: float,
    dt: float = 0.01,
    stimulus_pre=None,
    stimulus_post=None,
    synapse: ExponentialSynapse | None = None,
    y0_pre=None,
    y0_post=None,
) -> CoupledPairResult:
    """Simulate a unidirectional HH pair with fixed-step classical RK4.

    Presynaptic threshold crossings schedule events after ``synapse.delay_ms``.
    Events apply at the first sample boundary at or after arrival, so timing
    quantization is bounded by one timestep. Stimuli use the same callable
    protocol as ``simulation.runner.simulate``.
    """
    if not math.isfinite(t_stop) or t_stop <= 0.0:
        raise ValueError("t_stop must be finite and positive")
    if not math.isfinite(dt) or dt <= 0.0:
        raise ValueError("dt must be finite and positive")
    if synapse is None:
        synapse = ExponentialSynapse()
    stimulus_pre = ConstantCurrent(0.0) if stimulus_pre is None else stimulus_pre
    stimulus_post = ConstantCurrent(0.0) if stimulus_post is None else stimulus_post

    n_steps = max(1, int(round(t_stop / dt)))
    if n_steps > MAX_NETWORK_STEPS:
        raise ValueError(f"run needs {n_steps:,} steps (limit {MAX_NETWORK_STEPS:,})")
    t = np.linspace(0.0, t_stop, n_steps + 1)
    h_step = float(t[1] - t[0])
    # State 8 is the decay trace. State 9 is the optional rise trace.
    y = np.zeros((n_steps + 1, 10), dtype=float)
    y[0, :4] = _initial_state(pre_neuron, y0_pre)
    y[0, 4:8] = _initial_state(post_neuron, y0_post)
    pre_spike_times: list[float] = []
    pending_arrivals: list[float] = []
    next_arrival = 0

    pre_piecewise = getattr(stimulus_pre, "piecewise_constant", False)
    post_piecewise = getattr(stimulus_post, "piecewise_constant", False)

    def rhs(time: float, state: np.ndarray, i_pre: float, i_post: float) -> np.ndarray:
        out = np.empty(10, dtype=float)
        out[:4] = pre_neuron.rhs(time, state[:4], i_pre)
        syn_out = _conductance_from_state(state, synapse) * (state[4] - synapse.e_syn_mv)
        out[4:8] = post_neuron.rhs(time, state[4:8], i_post - syn_out)
        out[8] = -state[8] / synapse.tau_ms
        out[9] = -state[9] / synapse.rise_tau_ms if synapse.rise_tau_ms > 0.0 else 0.0
        return out

    for k in range(n_steps):
        tk, h = float(t[k]), h_step
        tm, t1 = tk + 0.5 * h, tk + h
        if pre_piecewise:
            u0_pre = um_pre = u1_pre = _input_value(stimulus_pre, tm)
        else:
            u0_pre, um_pre, u1_pre = (_input_value(stimulus_pre, q) for q in (tk, tm, t1))
        if post_piecewise:
            u0_post = um_post = u1_post = _input_value(stimulus_post, tm)
        else:
            u0_post, um_post, u1_post = (_input_value(stimulus_post, q) for q in (tk, tm, t1))

        y0 = y[k]
        k1 = rhs(tk, y0, u0_pre, u0_post)
        k2 = rhs(tm, y0 + 0.5 * h * k1, um_pre, um_post)
        k3 = rhs(tm, y0 + 0.5 * h * k2, um_pre, um_post)
        k4 = rhs(t1, y0 + h * k3, u1_pre, u1_post)
        y[k + 1] = y0 + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

        v0, v1 = y0[0], y[k + 1, 0]
        if v0 < synapse.threshold_mv <= v1:
            fraction = (synapse.threshold_mv - v0) / (v1 - v0)
            spike_time = tk + fraction * h
            pre_spike_times.append(spike_time)
            pending_arrivals.append(spike_time + synapse.delay_ms)

        # Apply due events at the first sample boundary at or after arrival.
        # The timing quantization is bounded by one integration step.
        while next_arrival < len(pending_arrivals) and pending_arrivals[next_arrival] <= t1:
            event_amplitude = synapse.weight / synapse._peak_fraction
            y[k + 1, 8] += event_amplitude
            if synapse.rise_tau_ms > 0.0:
                y[k + 1, 9] += event_amplitude
            next_arrival += 1

    pre_v, pre_m, pre_h, pre_n = y[:, :4].T
    post_v, post_m, post_h, post_n = y[:, 4:8].T
    g_syn = np.asarray([_conductance_from_state(row, synapse) for row in y])
    i_syn_out = g_syn * (post_v - synapse.e_syn_mv)
    i_pre = np.asarray([_input_value(stimulus_pre, q) for q in t])
    i_post = np.asarray([_input_value(stimulus_post, q) for q in t])
    post_spikes = _detect_spikes(t, post_v, synapse.threshold_mv)
    return CoupledPairResult(
        t=t, pre_v=pre_v, pre_m=pre_m, pre_h=pre_h, pre_n=pre_n,
        post_v=post_v, post_m=post_m, post_h=post_h, post_n=post_n,
        g_syn=g_syn, i_syn_out=i_syn_out, i_pre=i_pre, i_post=i_post,
        pre_spikes=np.asarray(pre_spike_times), post_spikes=post_spikes,
        dt=h_step,
    )


def _detect_spikes(t: np.ndarray, v: np.ndarray, threshold: float) -> np.ndarray:
    idx = np.flatnonzero((v[:-1] < threshold) & (v[1:] >= threshold))
    frac = (threshold - v[idx]) / (v[idx + 1] - v[idx])
    return t[idx] + frac * (t[idx + 1] - t[idx])


def _conductance_from_state(state: np.ndarray, synapse: ExponentialSynapse) -> float:
    if synapse.rise_tau_ms == 0.0:
        return float(state[8])
    return float(state[8] - state[9])


@dataclass(frozen=True)
class DirectedConnection:
    """One directed synapse from ``pre_index`` to ``post_index``."""

    pre_index: int
    post_index: int
    synapse: ExponentialSynapse = ExponentialSynapse()


@dataclass
class NetworkResult:
    """Network traces. States have shape ``(time, neuron, [V, m, h, n])``."""

    t: np.ndarray
    states: np.ndarray
    i_ext: np.ndarray
    g_syn: np.ndarray
    i_syn_out: np.ndarray
    i_syn_total: np.ndarray
    spike_times: tuple[np.ndarray, ...]
    connections: tuple[DirectedConnection, ...]
    dt: float
    method: str = "rk4"

    @property
    def v(self) -> np.ndarray:
        return self.states[:, :, 0]

    @property
    def m(self) -> np.ndarray:
        return self.states[:, :, 1]

    @property
    def h(self) -> np.ndarray:
        return self.states[:, :, 2]

    @property
    def n(self) -> np.ndarray:
        return self.states[:, :, 3]


def _normalize_stimuli(stimuli, n_neurons: int) -> tuple:
    if stimuli is None:
        return tuple(ConstantCurrent(0.0) for _ in range(n_neurons))
    if callable(stimuli):
        return (stimuli,) * n_neurons
    normalized = tuple(ConstantCurrent(0.0) if s is None else s for s in stimuli)
    if len(normalized) != n_neurons or not all(callable(s) for s in normalized):
        raise ValueError("stimuli must be one callable or one callable per neuron")
    return normalized


def _network_synapse_state(state: np.ndarray, connection_index: int,
                           synapse: ExponentialSynapse, n_neurons: int) -> float:
    offset = 4 * n_neurons + 2 * connection_index
    if synapse.rise_tau_ms == 0.0:
        return float(state[offset])
    return float(state[offset] - state[offset + 1])


def simulate_network(
    neurons: Sequence[HodgkinHuxleyNeuron],
    t_stop: float,
    dt: float = 0.01,
    stimuli=None,
    connections: Sequence[DirectedConnection] = (),
    y0=None,
    spike_threshold_mv: float = 0.0,
) -> NetworkResult:
    """Advance HH neurons and directed conductance synapses on one RK4 grid.

    ``stimuli`` may be a single callable broadcast to all cells, a sequence of
    one callable per cell, or ``None`` for zero current. ``y0`` is either
    ``None`` (each cell starts at rest) or an ``(n_neurons, 4)`` array.
    Connection events are applied at the first sample boundary at or after
    arrival, retaining the pair runner's at-most-one-step event quantization.
    Synaptic current is outward-positive and summed over all incoming edges.
    """
    neurons = tuple(neurons)
    connections = tuple(connections)
    n_neurons = len(neurons)
    n_connections = len(connections)
    if n_neurons == 0:
        raise ValueError("at least one neuron is required")
    if not math.isfinite(t_stop) or t_stop <= 0.0:
        raise ValueError("t_stop must be finite and positive")
    if not math.isfinite(dt) or dt <= 0.0:
        raise ValueError("dt must be finite and positive")
    if not math.isfinite(spike_threshold_mv):
        raise ValueError("spike_threshold_mv must be finite")
    for edge in connections:
        if not isinstance(edge, DirectedConnection):
            raise ValueError("connections must contain DirectedConnection objects")
        for name, index in (("pre_index", edge.pre_index), ("post_index", edge.post_index)):
            if isinstance(index, bool) or not isinstance(index, (int, np.integer)):
                raise ValueError(f"connection {name} must be an integer")
            if not 0 <= index < n_neurons:
                raise ValueError(f"connection {name} {index} is outside the network")
        if not isinstance(edge.synapse, ExponentialSynapse):
            raise ValueError("each connection must have an ExponentialSynapse")

    stimuli = _normalize_stimuli(stimuli, n_neurons)
    n_steps = max(1, int(round(t_stop / dt)))
    if n_steps > MAX_NETWORK_STEPS:
        raise ValueError(f"run needs {n_steps:,} steps (limit {MAX_NETWORK_STEPS:,})")
    t = np.linspace(0.0, t_stop, n_steps + 1)
    h_step = float(t[1] - t[0])
    if y0 is None:
        initial_cells = np.asarray([neuron.resting_state() for neuron in neurons])
    else:
        initial_cells = np.asarray(y0, dtype=float)
        if initial_cells.shape != (n_neurons, 4) or not np.all(np.isfinite(initial_cells)):
            raise ValueError("y0 must be a finite array with shape (n_neurons, 4)")

    n_state = 4 * n_neurons + 2 * n_connections
    y = np.zeros((n_steps + 1, n_state), dtype=float)
    y[0, :4 * n_neurons] = initial_cells.reshape(-1)
    pre_spike_times: list[list[float]] = [[] for _ in neurons]
    pending_arrivals: list[list[float]] = [[] for _ in connections]
    next_arrival = [0] * n_connections

    def rhs(time: float, state: np.ndarray, currents: np.ndarray) -> np.ndarray:
        out = np.zeros(n_state, dtype=float)
        cells = state[:4 * n_neurons].reshape(n_neurons, 4)
        cell_derivatives = out[:4 * n_neurons].reshape(n_neurons, 4)
        for i, neuron in enumerate(neurons):
            cell_derivatives[i] = neuron.rhs(time, cells[i], float(currents[i]))

        total_syn_out = np.zeros(n_neurons, dtype=float)
        for j, edge in enumerate(connections):
            g = _network_synapse_state(state, j, edge.synapse, n_neurons)
            total_syn_out[edge.post_index] += g * (
                cells[edge.post_index, 0] - edge.synapse.e_syn_mv
            )
        # Add outward-positive synaptic current to the injected current with
        # the negative sign used by the HH membrane equation.
        for i, neuron in enumerate(neurons):
            if total_syn_out[i] != 0.0:
                cell_derivatives[i, 0] -= total_syn_out[i] / neuron.params.c_m

        for j, edge in enumerate(connections):
            offset = 4 * n_neurons + 2 * j
            synapse = edge.synapse
            out[offset] = -state[offset] / synapse.tau_ms
            if synapse.rise_tau_ms > 0.0:
                out[offset + 1] = -state[offset + 1] / synapse.rise_tau_ms
        return out

    for k in range(n_steps):
        tk, h = float(t[k]), h_step
        tm, t1 = tk + 0.5 * h, tk + h
        piecewise = [getattr(s, "piecewise_constant", False) for s in stimuli]
        sample_times = (
            [tm if is_piecewise else tk for is_piecewise in piecewise],
            [tm] * n_neurons,
            [tm if is_piecewise else t1 for is_piecewise in piecewise],
        )
        sampled = [
            np.asarray([float(s(q)) for s, q in zip(stimuli, times)])
            for times in sample_times
        ]

        y0_step = y[k]
        k1 = rhs(tk, y0_step, sampled[0])
        k2 = rhs(tm, y0_step + 0.5 * h * k1, sampled[1])
        k3 = rhs(tm, y0_step + 0.5 * h * k2, sampled[1])
        k4 = rhs(t1, y0_step + h * k3, sampled[2])
        y[k + 1] = y0_step + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

        cells_start = y0_step[:4 * n_neurons].reshape(n_neurons, 4)
        cells_end = y[k + 1, :4 * n_neurons].reshape(n_neurons, 4)
        for i in range(n_neurons):
            if cells_start[i, 0] < spike_threshold_mv <= cells_end[i, 0]:
                frac = (spike_threshold_mv - cells_start[i, 0]) / (
                    cells_end[i, 0] - cells_start[i, 0]
                )
                pre_spike_times[i].append(tk + frac * h)

        for j, edge in enumerate(connections):
            v0 = cells_start[edge.pre_index, 0]
            v1 = cells_end[edge.pre_index, 0]
            threshold = edge.synapse.threshold_mv
            if v0 < threshold <= v1:
                frac = (threshold - v0) / (v1 - v0)
                spike_time = tk + frac * h
                pending_arrivals[j].append(spike_time + edge.synapse.delay_ms)
            while (next_arrival[j] < len(pending_arrivals[j])
                   and pending_arrivals[j][next_arrival[j]] <= t1):
                offset = 4 * n_neurons + 2 * j
                event_amplitude = edge.synapse.weight / edge.synapse._peak_fraction
                y[k + 1, offset] += event_amplitude
                if edge.synapse.rise_tau_ms > 0.0:
                    y[k + 1, offset + 1] += event_amplitude
                next_arrival[j] += 1

    states = y[:, :4 * n_neurons].reshape(n_steps + 1, n_neurons, 4).copy()
    i_ext = np.asarray([[float(s(q)) for s in stimuli] for q in t], dtype=float)
    g_syn = np.empty((n_steps + 1, n_connections), dtype=float)
    i_syn_out = np.empty_like(g_syn)
    i_syn_total = np.zeros((n_steps + 1, n_neurons), dtype=float)
    for j, edge in enumerate(connections):
        g_syn[:, j] = [
            _network_synapse_state(row, j, edge.synapse, n_neurons) for row in y
        ]
        i_syn_out[:, j] = g_syn[:, j] * (
            states[:, edge.post_index, 0] - edge.synapse.e_syn_mv
        )
        i_syn_total[:, edge.post_index] += i_syn_out[:, j]

    return NetworkResult(
        t=t,
        states=states,
        i_ext=i_ext,
        g_syn=g_syn,
        i_syn_out=i_syn_out,
        i_syn_total=i_syn_total,
        spike_times=tuple(np.asarray(times, dtype=float) for times in pre_spike_times),
        connections=connections,
        dt=h_step,
    )
