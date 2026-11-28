"""Sweep synapse type, connection strength, and propagation delay."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt

from neurons.hodgkin_huxley import HodgkinHuxleyNeuron
from simulation.network import ExponentialSynapse, simulate_pair
from simulation.stimulus import PulseCurrent


DELAYS_MS = (0.0, 1.0, 2.0, 5.0, 10.0)
STRENGTHS = (0.1, 0.2, 0.4)
SYNAPSE_PRESETS = ("excitatory", "inhibitory")


def run_sweep() -> list[dict[str, float | int | str]]:
    rows: list[dict[str, float | int | str]] = []
    for kind in SYNAPSE_PRESETS:
        for weight in STRENGTHS:
            for delay_ms in DELAYS_MS:
                preset = getattr(ExponentialSynapse, kind)
                result = simulate_pair(
                    HodgkinHuxleyNeuron(),
                    HodgkinHuxleyNeuron(),
                    t_stop=50.0,
                    dt=0.01,
                    stimulus_pre=PulseCurrent(amplitude=20.0, t_on=5.0, duration=1.0),
                    synapse=preset(
                        weight=weight,
                        rise_tau_ms=0.5,
                        tau_ms=3.0,
                        delay_ms=delay_ms,
                    ),
                )
                rows.append({
                    "synapse_type": kind,
                    "weight_mS_cm2": weight,
                    "delay_ms": delay_ms,
                    "pre_spike_count": int(result.pre_spikes.size),
                    "post_spike_count": int(result.post_spikes.size),
                    "peak_post_voltage_mV": float(result.post_v.max()),
                    "minimum_post_voltage_mV": float(result.post_v.min()),
                    "peak_conductance_mS_cm2": float(result.g_syn.max()),
                })
    return rows


def main() -> None:
    rows = run_sweep()
    output_dir = Path(__file__).parent / "output" / "04_synaptic_delay"
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "delay_sweep.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True)
    for kind, linestyle in (("excitatory", "-"), ("inhibitory", "--")):
        for weight in STRENGTHS:
            subset = [r for r in rows if r["synapse_type"] == kind and r["weight_mS_cm2"] == weight]
            axes[0].plot(
                [r["delay_ms"] for r in subset],
                [r["peak_post_voltage_mV"] for r in subset],
                marker="o", linestyle=linestyle,
                label=f"{kind}, g_peak={weight} mS/cm²",
            )
            axes[1].plot(
                [r["delay_ms"] for r in subset],
                [r["post_spike_count"] for r in subset],
                marker="o", linestyle=linestyle,
                label=f"{kind}, g_peak={weight} mS/cm²",
            )
    axes[0].set_ylabel("Peak postsynaptic voltage (mV)")
    axes[1].set_ylabel("Postsynaptic spike count")
    for ax in axes:
        ax.set_xlabel("Synaptic delay (ms)")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8)
    fig.suptitle("Excitatory and inhibitory synapse delay sweep")
    fig.tight_layout()
    fig.savefig(output_dir / "delay_sweep.png", dpi=160)
    plt.close(fig)
    print(f"Saved {len(rows)} conditions to {output_dir}")


if __name__ == "__main__":
    main()
