# Architecture

## Dependency direction

    biology  <-  neurons  <-  simulation  <-  visualization
                                  ^                 ^
                                  +---- experiments +

Lower layers never import upper layers. `biology` knows nothing about solvers; `neurons`
knows nothing about stimuli or plotting; `simulation` knows nothing about plotting.

## Modules (milestone 1)

| File | Responsibility |
|------|----------------|
| `biology/constants.py` | Units/sign conventions; `HodgkinHuxleyParameters`; `SQUID_AXON_HH1952` |
| `biology/gating.py` | alpha/beta rate functions, steady states, time constants, Q10 factor |
| `neurons/hodgkin_huxley.py` | `HodgkinHuxleyNeuron`: currents, ODE right-hand side, resting state |
| `simulation/stimulus.py` | `ConstantCurrent`, `PulseCurrent`, `PulseTrain` (callables of t) |
| `simulation/integrators.py` | Own fixed-step RK4 and SciPy DOP853 reference solver |
| `simulation/runner.py` | `simulate(...)` -> `SimulationResult` |
| `simulation/network.py` | directed pair and multi-neuron `simulate_network(...)` |
| `simulation/analysis.py` | spike detection, rates, first-spike waveform features |
| `visualization/plots.py` | overview, all-or-none, phase portrait, gating-function plots |

## Key interfaces

* Neuron: `rhs(t, y, i_ext) -> dy/dt`, `resting_state() -> y0`, `currents(...)`. Any future
  model (other channels, multi-compartment) that offers this interface runs unchanged
  through the same integrators, runner and plots (the plots currently assume the
  V, m, h, n state of HH and will need generalising for other models).
* Stimulus: any `callable(t) -> uA/cm^2`; optional `piecewise_constant` and `breakpoints`
  attributes let integrators handle discontinuities exactly.

## Design decisions

* Two independent integrators so each validates the other.
* Parameters are frozen dataclasses, so a run cannot silently mutate a reference set.
* Packages are top-level (`neurons`, `biology`, ...) to match the requested layout. If
  the project grows or is published, move them under a `neurotouch.` namespace to avoid
  name clashes.

## Compute budget

One HH neuron at dt = 0.01 ms: ~0.3 ms of CPU per simulated ms in pure Python/NumPy
(500 ms sustained run in about a second). Fine for an M2 Pro/16 GB. Networks of thousands
of neurons will need vectorised state arrays; that is a later design step.

## Interface layers (Neuron Laboratory)

    simulation  <-  interface (Qt-free)  <-  gui (PySide6)
    visualization.lab_plots  <-  gui.graph_panel

| File | Responsibility |
|------|----------------|
| `interface/settings.py` | Parameter specs (units, ranges, defaults), `SimulationSettings`, validation, `parameters_from_settings` (`dataclasses.replace`; reference set never mutated) |
| `interface/session.py` | `SimulationSession`: chunked, cancellable RK4 run using the existing integrator |
| `interface/results.py` | `summarize`, `export_csv` |
| `visualization/lab_plots.py` | Three-panel figure drawn into a caller-supplied `Figure` |
| `gui/` | PySide6 widgets and a `QThread` worker; contains no numerics |

`interface/` and `gui/` are new top-level packages; the four original packages are unchanged.

## Milestone 2: coupled HH pair

`simulate_pair(...)` remains the original directed two-cell runner and result
type. It uses fixed-step RK4 and supports a configurable reversal potential,
peak conductance, delay, and optional rise/decay kinetics. `experiments/03` and
`experiments/04` exercise pair behavior and delay sweeps.

## Milestone 3: multi-neuron network initial slice

`simulate_network(neurons, t_stop, ...)` advances a sequence of HH cells and
directed `DirectedConnection` edges together on one fixed RK4 grid. Cell state
has shape `(time, neuron, 4)` in `[V, m, h, n]` order. Inputs can be one callable
broadcast to the cells, a callable per cell, or omitted for zero input.
Each connection keeps its own `ExponentialSynapse` settings and conductance
traces. Outward-positive synaptic currents are summed by postsynaptic cell and
subtracted in that cell's membrane equation. Delayed event timing is quantized
to the first sample boundary at or after arrival (at most one time step).

`NetworkResult` contains state, input, per-edge conductance/current, summed
synaptic-current, and per-cell spike-time arrays. `detect_network_spikes` and
`plot_network_activity` provide initial network analysis and visualization.
`experiments/05_multineuron_network.py` validates five independent cells against
the single-cell runner before demonstrating a single edge and convergent input.

`experiments/06_network_dynamics.py` probes a recurrent excitatory ring,
excitatory/inhibitory interactions, timing-dependent summation, timestep
sensitivity, and increasing ring sizes. The ring cases are deterministic
simulation demonstrations; stable finite traces over the measured interval do
not establish indefinitely stable activity or biological perception.

The single-cell `simulate(...)`, `SimulationResult`, GUI, and single-cell plot
interfaces remain unchanged. `simulate_pair(...)` also remains available as a
pair-specific reference. Current scope is HH cells with fixed-step RK4; it does
not add spatial compartments, stochastic release, transmitter/receptor states,
or a network editor. Full traces are stored, so memory grows with simulated
steps, neuron count, and edge count. Synapse values remain illustrative.
