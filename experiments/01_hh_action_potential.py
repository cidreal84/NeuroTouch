"""Experiment 01 - Hodgkin-Huxley action potentials (milestone 1 demonstration).

Produces, in experiments/output/:
    01_gating_functions.png   steady states and time constants vs voltage
    01_single_spike.png       one action potential from a 1 ms pulse
    01_all_or_none.png        graded subthreshold vs all-or-none suprathreshold
    01_repetitive_firing.png  tonic firing under sustained current
    01_phase_portrait.png     V-n trajectory during repetitive firing

Run from the project root:   python experiments/01_hh_action_potential.py
Add --show to open interactive windows instead of writing headless.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--show", action="store_true", help="display figures interactively")
args = parser.parse_args()
if not args.show:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from neurons.hodgkin_huxley import HodgkinHuxleyNeuron  # noqa: E402
from simulation.analysis import detect_spikes, first_spike_features, steady_rate_hz  # noqa: E402
from simulation.runner import simulate  # noqa: E402
from simulation.stimulus import PulseCurrent  # noqa: E402
from visualization import plots  # noqa: E402

OUT = ROOT / "experiments" / "output"
OUT.mkdir(parents=True, exist_ok=True)

neuron = HodgkinHuxleyNeuron()
rest = neuron.resting_state()
print(f"Resting state: V={rest[0]:.4f} mV  m={rest[1]:.4f}  h={rest[2]:.4f}  n={rest[3]:.4f}")

plots.plot_gating_functions().savefig(OUT / "01_gating_functions.png", dpi=150)

# 1) single action potential: 1 ms, 10 uA/cm^2
single = simulate(neuron, PulseCurrent(10.0, 5.0, 1.0), 30.0, dt=0.01)
plots.plot_overview(single, "Single action potential (1 ms, 10 µA/cm² pulse)").savefig(
    OUT / "01_single_spike.png", dpi=150)
f = first_spike_features(single.t, single.v)
print("Single spike: peak {peak_v:.1f} mV, amplitude {amplitude:.1f} mV, "
      "half-width {half_width:.2f} ms, AHP trough {trough_v:.1f} mV".format(**f))

# 2) all-or-none
amps = [4.0, 6.0, 8.0, 10.0, 20.0, 50.0]
runs = [simulate(neuron, PulseCurrent(a, 5.0, 1.0), 25.0, dt=0.01) for a in amps]
plots.plot_all_or_none(runs, [f"{a:g} µA/cm²" for a in amps]).savefig(OUT / "01_all_or_none.png", dpi=150)
for a, r in zip(amps, runs):
    print(f"  1 ms pulse {a:5.1f} µA/cm²: peak {r.v.max():6.1f} mV, spikes {len(detect_spikes(r.t, r.v))}")

# 3) repetitive firing
tonic = simulate(neuron, PulseCurrent(10.0, 10.0, 190.0), 200.0, dt=0.01)
plots.plot_overview(tonic, "Repetitive firing (10 µA/cm² sustained)").savefig(
    OUT / "01_repetitive_firing.png", dpi=150)
sp = detect_spikes(tonic.t, tonic.v)
print(f"Sustained 10 µA/cm²: {sp.size} spikes, steady rate {steady_rate_hz(sp):.1f} Hz")
plots.plot_phase_portrait(tonic).savefig(OUT / "01_phase_portrait.png", dpi=150)

if args.show:
    plt.show()
else:
    print(f"Figures written to {OUT}")
