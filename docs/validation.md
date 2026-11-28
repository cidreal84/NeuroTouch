# Validation (milestone 1)

Measured with the code in this repo: RK4, dt = 0.01 ms, 6.3 degC unless stated.

## Results

| Check | Measured | Expected behaviour |
|---|---|---|
| Resting potential | -64.9964 mV | about -65 mV |
| Rest gates (m, h, n) | 0.0530, 0.5960, 0.3177 | textbook 0.053, 0.596, 0.318 |
| dV/dt at rest, I = 0 | < 1e-9 mV/ms | fixed point |
| Drift over 200 ms at rest | < 1e-6 mV | none |
| Spike peak (1 ms, 10 uA/cm^2) | +39.1 mV | well above 0, below E_Na = +50 |
| Spike amplitude | 104 mV | about 100 mV |
| Half-width | 1.45 ms | about 1-2 ms |
| Afterhyperpolarisation | -76.2 mV | close to, not below, E_K = -77 |
| 1 ms pulse: 6 vs 8 uA/cm^2 | no spike vs spike | sharp threshold (all-or-none) |
| Peak vs amplitude (8-50 uA/cm^2) | 37.9 to 43.0 mV | nearly constant |
| Second pulse 2 ms after first | no 2nd spike | refractory |
| Sustained 5 / 6 / 7 uA/cm^2 (500 ms) | 1 / 2 / 29 spikes | onset of repetitive firing between 6 and 7 |
| Rate at 10 uA/cm^2 | 68 Hz | 50-70 Hz range |
| Sustained 100 uA/cm^2 | 1 spike reaching 0 mV, then sub-0 mV oscillation (see "High-current behaviour") | full-amplitude spiking stops |
| Spike at 18.5 degC | half-width 0.42 ms, peak +30 mV | narrower and smaller than at 6.3 degC |

## Numerical accuracy

* Max |V error| vs DOP853 reference: 4.3e-2 mV (dt 0.04), 2.0e-3 (0.02), 1.1e-4 (0.01);
  successive ratios 22 and 19, consistent with 4th order.
* Spike time vs dt (0.05, 0.02, 0.01, 0.005 ms): 7.2738, 7.2745, 7.2746, 7.2746 ms.
* All gates stay within [0, 1] in every tested protocol.

## Discrepancies and caveats

1. **Rest is -64.996, not -65.000 mV.** HH's E_L = -10.613 mV (relative to rest) is rounded; the
   exact zero-current voltage with these constants is the value above. Negligible, but real.
2. **Literature comparison in the table above is from memory, not from source checks** (partly superseded:
   the model itself has since been checked against the paper, see "Comparison with HH (1952)" below). The expected-behaviour column
   uses commonly cited HH characteristics (peak near +40 mV, ~100 mV amplitude, ~1-2 ms width,
   AHP toward E_K, repetitive-firing onset around 6 uA/cm^2, rates of tens of Hz). The
   development environment had no network access, so I could not verify exact figures against
   the paper or a reference simulator such as NEURON/Brian2. Before citing, confirm these numbers
   against HH 1952 and one independent implementation.
3. **The 6-8 uA/cm^2 threshold for a 1 ms pulse is a regression value** (a measured property of
   this implementation), not a literature number.
4. **Test bounds are bands**, not exact values, so they catch regressions without claiming
   precision the published model does not carry.
5. Sustained current of 6 uA/cm^2 produces a transient second spike and then silence over 500 ms;
   this lies near the model's bifurcation, where behaviour is sensitive to history.
6. Test counts: the original 31 (core) plus later additions; the full suite is now larger (see the test
   files). The build sandbox could not install pytest, so counts reported there came from a minimal
   stand-in runner; the authoritative result is `pytest` on your machine (last confirmed run: 66 passed
   before the paper-comparison and hardening tests were added).

## Comparison with HH (1952)  (checked against the paper PDF; `tests/test_paper_comparison.py`)

Reference: Hodgkin & Huxley (1952), J. Physiol. 117:500-544. The paper's "membrane action potential"
protocol is reproduced exactly: zero applied current after an instantaneous displacement, gates at
resting values (p. 522). Displacements are measured from this implementation's own rest (-64.9964 mV).

**Verified exactly**
* Rate functions: eqns (12), (13), (20), (21), (23), (24) transcribed independently in the paper's
  original sign convention (depolarisation negative) and compared with `biology/gating.py` over
  -120 to +60 mV: agreement to rounding error (relative difference < 1e-12).
* Constants: Table 3 (C = 1.0, g_Na = 120, g_K = 36, g_L = 0.3, V_Na = -115, V_K = +12,
  V_l = -10.613 mV) convert exactly to E_Na = +50, E_K = -77, E_L = -54.387 mV with a -65 mV offset.

**Reproduces Table 4 (p. 527)** (paper value / this code):

| Case | Spike height (mV) | Peak conductance (mS/cm^2) | Rise 20 mV to peak (ms) | Fall peak to V=0 (ms) | Max rate of rise (V/s) |
|---|---|---|---|---|---|
| 6.3 C, 15 mV | 105.4 / 105.41 | 37.0 / 37.02 | 0.59 / 0.592 | 2.21 / 2.208 | 311 / 310.9 |
| 6.3 C, 7 mV | 102.1 / 102.12 | 33.4 / 33.36 | 0.62 / 0.624 | - | 277 / 277.2 |
| 6.3 C, 90 mV | 108.5 / 108.53 | 44.8 / 44.78 | - | - | - |
| 6.3 C, 100 mV | 108.8 / 108.75 | 45.5 / 45.55 | - | - | - |
| 6.3 C, anode break | 112.1 / 112.06 | 53.4 / 53.46 | 0.50 / 0.497 | 2.54 / 2.543 | 414 / 414.2 |
| 18.5 C, 15 mV | 96.8 / 96.91 | 30.7 / 30.78 | 0.275 / 0.277 | 0.61 / 0.615 | 564 / 563.1 |

The unit tests allow 1-2 %; the largest difference seen is 0.8 %. Also matching: positive-phase
amplitude (11.2 vs 11.19 mV at 6.3 C), positive-phase duration (14.15 vs 14.2 ms), and the
threshold: a 6 mV displacement gives no spike and 7 mV does (Fig. 12; threshold here ~6.5 mV).

**Small differences, not errors**
* Q10 factor at 18.5 C: the paper quotes 3.84 (p. 526); 3**((18.5-6.3)/10) = 3.82. The code uses the formula.
* Interval from voltage peak to conductance peak at 18.5 C: paper +0.012 ms, code +0.004 ms. The
  difference is 8 microseconds, about one step of the paper's hand integration, so not meaningful.

**Still NOT verified**
* The "expected behaviour" bands in the first table that are not in the paper: the 68 Hz rate at
  10 uA/cm^2, repetitive-firing onset between 6 and 7 uA/cm^2, and the 100 uA/cm^2 depolarisation
  block. The paper gives no such figures, so these remain regression values until compared with an
  independent simulator (NEURON/Brian2).
* Propagated action potentials, conduction velocity, ionic fluxes (Table 5), refractory-period
  curves (Fig. 20) and the small-signal linear solution (Fig. 24) are not implemented or compared.
* Agreement with the paper shows the implementation matches the published *model*. HH themselves
  state (p. 541) that the equations are an empirical description, not evidence for any mechanism.

## High-current behaviour (measured here; regression values, not literature)

Sustained current, 300 ms, dt = 0.01 ms, 6.3 degC. A "spike" is an upward crossing of 0 mV.

| I (uA/cm^2) | spikes (> 0 mV) | last 100 ms (V range, mV) | h range |
|---|---|---|---|
| 20 | 26 | -73.6 to +25.1 | 0.07-0.38 |
| 50 | 35 | -69.4 to +7.5 | 0.05-0.25 |
| 100 | 1 | -60.5 to -20.1 (oscillating, 6 crossings of -20 mV) | 0.05-0.14 |
| 150 | 1 | -47.2 to -39.0 (decaying oscillation) | 0.06-0.08 |
| 200 | 1 | -40.8 (fixed point) | 0.055 |
| 400 | 1 | -33.7 (fixed point) | 0.027 |

So "depolarisation block" here means: full-amplitude spiking ends, sodium is largely inactivated, and
the voltage either oscillates at small amplitude below 0 mV (around 100 uA/cm^2) or settles at a
depolarised fixed point (about 200 uA/cm^2 and above). Pinned by `tests/test_hardening.py`. The exact
currents at which these regimes begin have not been compared with literature or another simulator.

## Known limitations found in review (see `tests/test_hardening.py`)
* RK4 samples a piecewise-constant stimulus at step midpoints, so a pulse edge that is not on the
  time grid shifts by up to dt/2 (measured: 20 us at dt = 0.05 ms for an edge 0.02 ms off-grid).
  Experiments keep edges on the grid; the DOP853 path splits at breakpoints and is unaffected.
* `simulate()` and `SimulationResult` assume the four Hodgkin-Huxley states (v, m, h, n); another
  neuron family needs a model-neutral state/result type first.
* Large CSV exports (about 2 million rows) run on the GUI thread and can make the window appear frozen.

## Milestones 2 and 3: pair and multi-neuron validation

`tests/test_network.py` covers pair behavior including uncoupled equivalence,
synaptic decay, excitatory/inhibitory effects, configurable strength, finite
rise kinetics, delay, and parameter validation. `tests/test_multineuron_network.py`
checks five independent cells against the single-cell runner, a connected
network against the pair runner, summation from multiple incoming connections,
spike detection, visualization, and invalid configurations.

**Initial Milestone 3 test run:** 108 passed in 26.43 s on Python 3.15.2 with NumPy 2.5.5,
SciPy 1.18.1, Matplotlib 3.11.2, pytest 9.2.0, and PySide6 6.12.0. The optional
GUI smoke test ran in this environment; no tests were skipped.

**Network parity checks from that run:** five identical independent-cell
voltage traces matched the single-cell runner exactly (maximum voltage error
0 mV). One connected edge matched `simulate_pair` within 1e-10 mV. Two
simultaneous incoming conductances matched one connection with their summed
strength within 1e-10 mV. `experiments/05_multineuron_network.py` ran and wrote
the network plot and summary CSV under `experiments/output/05_multineuron_network/`.

These are software/numerical checks, not biological validation. Synapse
parameters remain illustrative, and event timing is quantized by up to one
fixed integration step. The new runner stores full per-step, per-cell, and
per-edge traces; memory use grows with simulated steps, cells, and connections.

## Network behavior probes

`experiments/06_network_dynamics.py` probes recurrent propagation, E/I
interaction, input timing, threshold summation, timestep sensitivity, and ring
size. `tests/test_network_experiments.py` keeps experiments 03-05 under
regression coverage. `tests/test_network_dynamics.py` checks the behaviors
below and tests that outputs stay finite.

**Current full suite:** 116 passed in 41.35 s on Python 3.15.2 with NumPy
2.5.5, SciPy 1.18.1, Matplotlib 3.11.2, pytest 9.2.0, and PySide6 6.12.0.
The optional GUI smoke test ran; no tests were skipped.

**Measured simulation outcomes (dt = 0.01 ms unless stated):**

* A five-cell directed excitatory ring, one input pulse, 300 ms run: cells
  produced 15-16 spikes each; all voltages remained finite between -76.2 and
  +40.5 mV. This shows recurrent propagation over this finite run, not
  indefinite stability.
* Near-threshold target with a 4 uA/cm^2 applied pulse: baseline had no spike;
  a 0.04 mS/cm^2 excitatory input produced one spike; a 0.10 mS/cm^2 inhibitory
  input alone did not; adding that inhibition to the excitatory case suppressed
  the target spike.
* One 0.03 mS/cm^2 excitatory input was subthreshold (peak -62.4 mV). Two such
  inputs triggered a spike when synchronous or 1 ms apart; a 1.5 ms offset did
  not. For the selected timing sweep, offsets from 1.5 to 3 ms stayed
  subthreshold.
* With two interacting excitatory inputs, target peak voltage converged from
  36.379 mV at dt = 0.02 ms to 36.404 mV at dt = 0.005 ms. The target threshold
  crossing differed by about 3.7 microseconds between dt = 0.005 and the
  dt = 0.00125 reference. Whole-trace maximum voltage difference was about
  1.0 mV at coarser steps, primarily reflecting small spike-time shifts on
  steep upstrokes. Event timing is quantized to the integration grid.
* In a 30 ms ring-size sweep, the 5-, 25-, and 50-cell/edge cases took about
  0.41, 1.82, and 3.57 seconds in this environment. Stored state/current traces
  used about 0.96, 4.80, and 9.60 MB. These timings are local measurements,
  not performance targets; the runner has not been optimized.

These experiments establish code behavior for the chosen deterministic HH
parameters. They do not model perception or establish biological network
behavior.
