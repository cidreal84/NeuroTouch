"""Experiment 02 - sustained applied current vs firing frequency (Hodgkin-Huxley).

RESEARCH QUESTION
    Does increasing the sustained applied current from 10 to 20 uA/cm^2 decrease the
    steady firing frequency of the existing Hodgkin-Huxley neuron?

    The direction of any change is NOT assumed. The script reports what the simulation
    produced; the question is answered from those numbers only.

WHAT THIS IS (AND IS NOT)
    Every number here is a SIMULATION OUTPUT of a deterministic ODE model (squid giant
    axon parameters, Hodgkin & Huxley 1952, at the model's reference temperature). None
    of it is an experimental biological measurement, and the model has no noise, so
    there are no error bars: re-running gives identical values. Whether a real neuron
    behaves this way is a separate empirical question this script cannot answer.

DESIGN (one independent variable, everything else held fixed)
    varied    sustained applied current: 10 (control), 15, 20 uA/cm^2
    fixed     neuron model + parameter set (SQUID_AXON_HH1952), temperature (the
              parameter set's reference temperature), resting initial state (neuron
              .resting_state()), duration 200 ms, current onset 10 ms, integrator RK4,
              dt 0.01 ms, spike threshold 0 mV.

STIMULUS
    PulseCurrent(amplitude, t_on=10 ms, duration=190 ms): exactly 0 for t < 10 ms,
    `amplitude` for 10 <= t < 200 ms. ConstantCurrent was not used because it is
    non-zero at all times and so cannot provide a zero-current baseline before onset.
    The stimulus window ends at the end of the simulation, so the current is
    "sustained" for the whole run after onset. Both edges lie on the dt grid, which is
    what the RK4 integrator needs to apply a step exactly.

HOW RATES ARE CALCULATED
    Spike times     upward crossings of 0 mV in V(t), linearly interpolated between
                    samples (simulation.analysis.detect_spikes).
    ISI             difference between consecutive spike times (ms).
    Last ISI        t[last spike] - t[second-to-last spike].
    Steady rate     1000 / last ISI  (Hz), i.e. the instantaneous rate at the END of
                    the run (simulation.analysis.steady_rate_hz). It reflects the
                    adapted rate only if the ISIs have settled; the change of the last
                    ISI relative to the one before it is reported as a diagnostic.
                    With fewer than two spikes there is no ISI, so the steady rate is
                    reported as UNDEFINED (None / "n/a"), never as 0 Hz or a guess.
    Mean rate       (spikes with 110 <= t < 200 ms) / 90 ms * 1000  (Hz), the same
                    window for every condition (the last 90 ms of the stimulus, starting
                    100 ms after onset so the initial transient is excluded). A zero
                    spike count in this window is a genuine measured 0 Hz. Because the
                    window is short, one spike changes this value by 1000/90 = 11.1 Hz,
                    so it is coarse; the last-ISI rate is the finer measure.

Outputs -> experiments/output/02_current_frequency/
    voltage_traces.png, current_vs_frequency.png, results.json, results.csv

Run from the project root:   python experiments/02_current_frequency.py
Add --show to open the figures interactively as well.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from neurons.hodgkin_huxley import HodgkinHuxleyNeuron  # noqa: E402
from simulation.analysis import detect_spikes, mean_rate_hz, steady_rate_hz  # noqa: E402
from simulation.runner import SimulationResult, simulate  # noqa: E402
from simulation.stimulus import PulseCurrent  # noqa: E402

OUT_DIR = ROOT / "experiments" / "output" / "02_current_frequency"

# ------------------------------------------------------------------ fixed protocol
CURRENTS_UA_CM2 = (10.0, 15.0, 20.0)  # varied quantity; first entry is the control
CONTROL_UA_CM2 = 10.0
T_STOP_MS = 200.0                     # simulation duration
T_ON_MS = 10.0                        # current onset
STIM_DURATION_MS = T_STOP_MS - T_ON_MS  # current stays on until the end of the run
DT_MS = 0.01
METHOD = "rk4"
SPIKE_THRESHOLD_MV = 0.0
MEASUREMENT_WINDOW_MS = (T_ON_MS + 100.0, T_STOP_MS)  # [110, 200): common to all conditions

DATA_KIND = (
    "Simulation output of a deterministic Hodgkin-Huxley model (squid giant axon "
    "parameters); not an experimental biological measurement."
)


@dataclass
class ConditionResult:
    """Measurements for one applied-current condition. None = undefined (not measurable)."""

    current_ua_cm2: float
    n_spikes: int
    spike_times_ms: list
    isis_ms: list
    last_isi_ms: float | None
    steady_rate_hz: float | None
    last_isi_vs_previous_pct: float | None   # steadiness diagnostic; needs >= 3 spikes
    n_spikes_in_window: int
    mean_rate_window_hz: float


def make_stimulus(amplitude_ua_cm2: float) -> PulseCurrent:
    """0 before onset, `amplitude` from onset to the end of the run."""
    return PulseCurrent(amplitude_ua_cm2, T_ON_MS, STIM_DURATION_MS)


def measure(spike_times_ms, window_ms=MEASUREMENT_WINDOW_MS, current_ua_cm2: float = float("nan")
            ) -> ConditionResult:
    """Spike-based measurements from spike times alone (no voltage trace needed)."""
    st = np.asarray(spike_times_ms, dtype=float)
    isis = np.diff(st)
    rate = steady_rate_hz(st)  # NaN if fewer than two spikes
    last_isi = float(isis[-1]) if isis.size >= 1 else None
    change = None
    if isis.size >= 2 and isis[-2] > 0:
        change = float((isis[-1] - isis[-2]) / isis[-2] * 100.0)
    lo, hi = window_ms
    return ConditionResult(
        current_ua_cm2=float(current_ua_cm2),
        n_spikes=int(st.size),
        spike_times_ms=[float(x) for x in st],
        isis_ms=[float(x) for x in isis],
        last_isi_ms=last_isi,
        steady_rate_hz=None if math.isnan(rate) else float(rate),
        last_isi_vs_previous_pct=change,
        n_spikes_in_window=int(np.sum((st >= lo) & (st < hi))),
        mean_rate_window_hz=float(mean_rate_hz(st, lo, hi)),
    )


def check_protocol(sim: SimulationResult, amplitude_ua_cm2: float, spike_times_ms) -> None:
    """Fail loudly if the stimulus or the baseline was not what the design says."""
    eps = 1e-6
    before = sim.t < T_ON_MS - eps
    during = (sim.t >= T_ON_MS + eps) & (sim.t < T_ON_MS + STIM_DURATION_MS - eps)
    after = sim.t >= T_ON_MS + STIM_DURATION_MS + eps  # empty by design; kept for safety
    if not np.all(sim.i_ext[before] == 0.0):
        raise RuntimeError("applied current is not zero before onset")
    if not np.all(sim.i_ext[during] == amplitude_ua_cm2):
        raise RuntimeError("applied current is not constant during the stimulus period")
    if after.any() and not np.all(sim.i_ext[after] == 0.0):
        raise RuntimeError("applied current is not zero after the stimulus period")
    if np.any(np.asarray(spike_times_ms) < T_ON_MS):
        raise RuntimeError("spike detected before current onset (resting state not stable?)")


def run_condition(neuron: HodgkinHuxleyNeuron, amplitude_ua_cm2: float, y0) -> tuple:
    """Simulate one condition with the shared neuron and shared initial state."""
    sim = simulate(neuron, make_stimulus(amplitude_ua_cm2), T_STOP_MS, dt=DT_MS,
                   method=METHOD, y0=y0)
    spikes = detect_spikes(sim.t, sim.v, SPIKE_THRESHOLD_MV)
    check_protocol(sim, amplitude_ua_cm2, spikes)
    return sim, measure(spikes, MEASUREMENT_WINDOW_MS, amplitude_ua_cm2)


def run_experiment(currents=CURRENTS_UA_CM2) -> tuple:
    """Run all conditions. Returns (neuron, y0, [(SimulationResult, ConditionResult), ...])."""
    neuron = HodgkinHuxleyNeuron()   # default parameter set and temperature, same for all
    y0 = neuron.resting_state()      # same resting initial state, same for all
    runs = [run_condition(neuron, a, y0) for a in currents]
    return neuron, y0, runs


# ----------------------------------------------------------------------- reporting
def _fmt(x, spec=".2f", unit=""):
    return "n/a (<2 spikes)" if x is None else f"{x:{spec}}{unit}"


def comparison_to_control(results) -> list:
    """Neutral, data-driven statements about each condition relative to the control."""
    ctrl = next(r for r in results if r.current_ua_cm2 == CONTROL_UA_CM2)
    lines = []
    for r in results:
        if r is ctrl:
            continue
        if r.steady_rate_hz is None or ctrl.steady_rate_hz is None:
            lines.append(f"{r.current_ua_cm2:g} vs {CONTROL_UA_CM2:g} uA/cm^2: steady rate "
                         "comparison not possible (a condition has <2 spikes).")
            continue
        d = r.steady_rate_hz - ctrl.steady_rate_hz
        word = "higher than" if d > 1e-9 else "lower than" if d < -1e-9 else "identical to"
        lines.append(f"{r.current_ua_cm2:g} uA/cm^2 steady rate is {word} control "
                     f"({r.steady_rate_hz:.2f} vs {ctrl.steady_rate_hz:.2f} Hz, "
                     f"difference {d:+.2f} Hz).")
    return lines


def research_question_answer(results) -> str:
    """Answer the 10 -> 20 uA/cm^2 question from the measured values only."""
    by = {r.current_ua_cm2: r for r in results}
    lo, hi = by.get(10.0), by.get(20.0)
    if lo is None or hi is None or lo.steady_rate_hz is None or hi.steady_rate_hz is None:
        return ("Research question cannot be answered: the steady rate is undefined for "
                "10 and/or 20 uA/cm^2 (fewer than two spikes).")
    d = hi.steady_rate_hz - lo.steady_rate_hz
    if d < -1e-9:
        verdict = "DECREASED"
    elif d > 1e-9:
        verdict = "INCREASED"
    else:
        verdict = "was UNCHANGED"
    return (f"In this simulation the steady (last-ISI) firing rate {verdict} from "
            f"{lo.steady_rate_hz:.2f} Hz at 10 uA/cm^2 to {hi.steady_rate_hz:.2f} Hz at "
            f"20 uA/cm^2 ({d:+.2f} Hz). This describes the model only; it is not a "
            "biological measurement.")


def build_report(results) -> str:
    lo, hi = MEASUREMENT_WINDOW_MS
    out = [
        "Experiment 02 - sustained current vs firing frequency (SIMULATION OUTPUT)",
        f"Protocol: HH squid-axon parameters, RK4, dt={DT_MS:g} ms, duration={T_STOP_MS:g} ms, "
        f"onset={T_ON_MS:g} ms, spike threshold={SPIKE_THRESHOLD_MV:g} mV",
        f"Mean-rate window (common): [{lo:g}, {hi:g}) ms",
        "",
        f"{'I (uA/cm^2)':>11} {'spikes':>7} {'last ISI (ms)':>15} {'steady rate (Hz)':>18} "
        f"{'spikes in win':>14} {'mean rate (Hz)':>15}",
    ]
    for r in results:
        out.append(f"{r.current_ua_cm2:>11g} {r.n_spikes:>7d} {_fmt(r.last_isi_ms, '.3f'):>15} "
                   f"{_fmt(r.steady_rate_hz):>18} {r.n_spikes_in_window:>14d} "
                   f"{r.mean_rate_window_hz:>15.2f}")
    out += ["", "Spike times (ms):"]
    for r in results:
        out.append(f"  {r.current_ua_cm2:g} uA/cm^2: " +
                   (", ".join(f"{x:.3f}" for x in r.spike_times_ms) or "none"))
    out += ["", "Steadiness check (last ISI vs the one before it):"]
    for r in results:
        out.append(f"  {r.current_ua_cm2:g} uA/cm^2: " +
                   ("needs >= 3 spikes" if r.last_isi_vs_previous_pct is None
                    else f"{r.last_isi_vs_previous_pct:+.2f} %"))
    out += ["", *comparison_to_control(results), "", research_question_answer(results)]
    return "\n".join(out)


def write_tables(results, neuron, y0, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    p = neuron.params
    doc = {
        "data_kind": DATA_KIND,
        "research_question": "Does increasing sustained applied current from 10 to 20 "
                             "uA/cm^2 decrease the steady firing frequency?",
        "protocol": {
            "currents_ua_cm2": list(CURRENTS_UA_CM2), "control_ua_cm2": CONTROL_UA_CM2,
            "duration_ms": T_STOP_MS, "onset_ms": T_ON_MS, "stimulus_end_ms": T_STOP_MS,
            "stimulus_class": "PulseCurrent (0 before onset)", "integrator": METHOD,
            "dt_ms": DT_MS, "spike_threshold_mv": SPIKE_THRESHOLD_MV,
            "measurement_window_ms": list(MEASUREMENT_WINDOW_MS),
        },
        "model": {
            "parameter_set": p.name, "source": p.source,
            "temperature_c": neuron.temperature_c,
            "resting_state_V_m_h_n": [float(x) for x in y0],
        },
        "definitions": {
            "steady_rate_hz": "1000 / (last inter-spike interval in ms); null if < 2 spikes",
            "mean_rate_window_hz": "spikes with t in the measurement window / window length "
                                   "* 1000; 0 is a genuine measured zero",
            "null": "undefined / not measurable, deliberately not reported as a number",
        },
        "conditions": [asdict(r) for r in results],
        "comparison_to_control": comparison_to_control(results),
        "research_question_answer": research_question_answer(results),
    }
    (out_dir / "results.json").write_text(json.dumps(doc, indent=2))
    with open(out_dir / "results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["current_ua_cm2", "n_spikes", "n_spikes_in_window", "last_isi_ms",
                    "steady_rate_hz", "mean_rate_window_hz", "spike_times_ms"])
        for r in results:
            w.writerow([r.current_ua_cm2, r.n_spikes, r.n_spikes_in_window,
                        "" if r.last_isi_ms is None else f"{r.last_isi_ms:.6f}",
                        "" if r.steady_rate_hz is None else f"{r.steady_rate_hz:.6f}",
                        f"{r.mean_rate_window_hz:.6f}",
                        ";".join(f"{x:.4f}" for x in r.spike_times_ms)])


# ------------------------------------------------------------------------- figures
def plot_voltage_traces(runs):
    """One voltage panel per condition (shared axes) plus the applied currents."""
    import matplotlib.pyplot as plt

    n = len(runs)
    fig, ax = plt.subplots(n + 1, 1, figsize=(9, 2.6 * n + 1.8), sharex=True,
                           gridspec_kw={"height_ratios": [3] * n + [1.2]})
    lo, hi = MEASUREMENT_WINDOW_MS
    for a, (sim, res) in zip(ax[:n], runs):
        a.plot(sim.t, sim.v, color="k", lw=1.0)
        a.axvspan(lo, hi, color="tab:blue", alpha=0.08, label="measurement window")
        a.axvline(T_ON_MS, color="tab:orange", ls="--", lw=1, label="current onset")
        if res.spike_times_ms:
            a.plot(res.spike_times_ms, np.full(len(res.spike_times_ms), SPIKE_THRESHOLD_MV),
                   "r|", ms=10, label="detected spikes")
        rate = "steady rate n/a (<2 spikes)" if res.steady_rate_hz is None \
            else f"steady rate {res.steady_rate_hz:.1f} Hz"
        tag = " (control)" if res.current_ua_cm2 == CONTROL_UA_CM2 else ""
        a.set_title(f"{res.current_ua_cm2:g} µA/cm²{tag}: {res.n_spikes} spikes, {rate}",
                    fontsize=10, loc="left")
        a.set_ylabel("V (mV)")
        a.grid(alpha=0.3)
    ax[0].legend(loc="upper right", fontsize=8, ncol=3)
    for sim, res in runs:
        ax[n].plot(sim.t, sim.i_ext, label=f"{res.current_ua_cm2:g}")
    ax[n].set_ylabel("I_ext\n(µA/cm²)")
    ax[n].set_xlabel("time (ms)")
    top = max(r.current_ua_cm2 for _, r in runs)
    ax[n].set_ylim(-1.0, 1.7 * top)  # headroom so the legend does not cover the traces
    ax[n].legend(title="µA/cm²", fontsize=8, ncol=n, loc="upper right")
    ax[n].grid(alpha=0.3)
    fig.suptitle("Experiment 02: simulated HH membrane potential under sustained current\n"
                 f"(simulation output; RK4, dt={DT_MS:g} ms, {runs[0][0].temperature_c:g} °C)",
                 fontsize=11)
    fig.tight_layout()
    return fig


def plot_current_vs_frequency(results):
    """Applied current vs steady (last-ISI) rate, with the window mean rate for context."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.5, 4.8))
    xs = [r.current_ua_cm2 for r in results]
    defined = [r for r in results if r.steady_rate_hz is not None]
    ax.plot([r.current_ua_cm2 for r in defined], [r.steady_rate_hz for r in defined],
            "o", ms=9, color="tab:red", label="steady rate (1 / last ISI)")
    for r in defined:
        ax.annotate(f"{r.steady_rate_hz:.1f}", (r.current_ua_cm2, r.steady_rate_hz),
                    textcoords="offset points", xytext=(8, 6), fontsize=9, color="tab:red")
    ax.plot(xs, [r.mean_rate_window_hz for r in results], "s", ms=7, mfc="none",
            color="tab:blue", label=f"mean rate, window {MEASUREMENT_WINDOW_MS[0]:g}"
            f"-{MEASUREMENT_WINDOW_MS[1]:g} ms")
    for r in results:
        if r.steady_rate_hz is None:
            ax.annotate("steady rate undefined\n(<2 spikes)", (r.current_ua_cm2, 0),
                        textcoords="offset points", xytext=(0, 14), ha="center", fontsize=8)
    ax.set_xticks(xs)
    ax.set_xlabel("sustained applied current (µA/cm²)")
    ax.set_ylabel("firing rate (Hz)")
    ax.set_title("Simulated firing rate vs applied current\n(simulation output, 3 simulated "
                 "currents only)", fontsize=10)
    top = max([r.mean_rate_window_hz for r in results] +
              [r.steady_rate_hz for r in defined] + [1.0])
    ax.set_ylim(0, 1.25 * top)
    ax.margins(x=0.15)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------- main
def main(argv=None, out_dir: Path = OUT_DIR) -> list:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--show", action="store_true", help="display figures interactively")
    args = parser.parse_args(argv)

    import matplotlib
    if not args.show:
        matplotlib.use("Agg")

    neuron, y0, runs = run_experiment()
    results = [res for _, res in runs]
    print(f"Resting initial state (all conditions): V={y0[0]:.4f} mV  m={y0[1]:.4f}  "
          f"h={y0[2]:.4f}  n={y0[3]:.4f}  at {neuron.temperature_c:g} degC\n")
    print(build_report(results))

    write_tables(results, neuron, y0, out_dir)
    plot_voltage_traces(runs).savefig(out_dir / "voltage_traces.png", dpi=150)
    plot_current_vs_frequency(results).savefig(out_dir / "current_vs_frequency.png", dpi=150)
    print(f"\nOutputs written to {out_dir}")

    if args.show:
        import matplotlib.pyplot as plt
        plt.show()
    return results


if __name__ == "__main__":
    main()
