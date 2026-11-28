# Neuron Laboratory: definitions and limits

Units: ms, mV, uF/cm^2, mS/cm^2, uA/cm^2 (as everywhere in NeuroTouch).

## What the controls mean
* **Applied current**: constant, depolarising-positive, applied for all t >= 0.
* **g_Na, g_K, g_L, C_m**: replace the reference values for that run only, through
  `dataclasses.replace`. `SQUID_AXON_HH1952` is frozen and is never mutated. Reversal potentials
  (E_Na, E_K, E_L), reference temperature (6.3 degC) and Q10 are not editable.
* **Initial membrane voltage**: m, h, n start at their steady-state values *at that voltage*.
  Default is the reference resting potential to 4 d.p. (-64.9964 mV), so with zero current the
  neuron stays at rest (tested: drift < 1e-3 mV over 100 ms).
* **Duration / time step**: the run takes round(duration/dt) RK4 steps; the simulated duration is
  that many steps times dt (e.g. 10 ms at dt = 0.003 ms gives 9.999 ms).

## Results
* **Resting voltage**: the zero-current fixed point of the *parameters used* (modified g_L, g_K,
  g_Na move it), found as in `HodgkinHuxleyNeuron.resting_state()`. "none found" if no root lies in
  its -90 to -40 mV bracket. It is a property of the parameters, not of the trace.
* **Max / min voltage**: of the simulated trace. **Spikes**: upward crossings of 0 mV
  (`simulation.analysis.detect_spikes`). **Duration**: time actually simulated; shorter than
  requested if the run was stopped (the results panel says so).

## Buttons
Run (validates, then runs in a worker thread) | Stop (ends after the current 20 ms chunk; the partial
trace is kept and labelled) | Reset (clears graphs/results, keeps parameters) | Restore defaults
(parameters only, keeps results) | Export CSV (full-resolution trace, units in the header; the GUI export also starts with `# ` comment
lines recording all eight settings, the parameter set, reversal potentials, temperature and Q10, so a run
can be reproduced from its file. Read with `pandas.read_csv(path, comment="#")`).

## Limits
Ranges in `interface/settings.py` are interface guard rails (numerical stability and bounded run
time, at most 2,000,000 steps), not claims about biology. The default applied current is 10 uA/cm^2
(the Experiment 01 repetitive-firing value); there is no stimulus onset delay or pulse option.

## Verification status
* Qt-free core: unit-tested, including chunked == direct RK4 (agreement 4e-10 mV with several chunks,
  exact with one; the gap is floating-point rounding amplified at the spike upstroke), stop returns an
  exact prefix of the full run, CSV round trip, reference parameters untouched.
* PySide6 layer: the developer reports successfully launching and running the GUI on their Mac.
  The GUI smoke test is skipped in environments without PySide6; the temporary validation
  environment used for Milestone 2 did not include PySide6.
