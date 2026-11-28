"""One HH neuron drives a second through a spike-triggered conductance synapse."""
from pathlib import Path

import matplotlib.pyplot as plt

from neurons.hodgkin_huxley import HodgkinHuxleyNeuron
from simulation.network import ExponentialSynapse, simulate_pair
from simulation.stimulus import PulseCurrent


def run_experiment():
    """Return the documented one-edge pair simulation for regression checks."""
    return simulate_pair(
        HodgkinHuxleyNeuron(),
        HodgkinHuxleyNeuron(),
        t_stop=50.0,
        dt=0.01,
        stimulus_pre=PulseCurrent(amplitude=20.0, t_on=5.0, duration=1.0),
        synapse=ExponentialSynapse(weight=0.2, tau_ms=2.0, e_syn_mv=0.0),
    )


def main() -> None:
    result = run_experiment()

    output_dir = Path(__file__).parent / "output" / "03_coupled_neurons"
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, (ax_v, ax_g) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    ax_v.plot(result.t, result.pre_v, label="Presynaptic HH neuron")
    ax_v.plot(result.t, result.post_v, label="Postsynaptic HH neuron")
    ax_v.axhline(0.0, color="black", linewidth=0.7, alpha=0.5)
    ax_v.set_ylabel("Membrane voltage (mV)")
    ax_v.legend()
    ax_v.grid(True, alpha=0.25)
    ax_g.plot(result.t, result.g_syn, color="tab:green", label="Synaptic conductance")
    ax_g.set_ylabel("g_syn (mS/cm²)")
    ax_g.set_xlabel("Time (ms)")
    ax_g.grid(True, alpha=0.25)
    ax_g.legend()
    fig.suptitle("One-way exponential chemical synapse (illustrative parameters)")
    fig.tight_layout()
    fig.savefig(output_dir / "coupled_neurons.png", dpi=160)
    plt.close(fig)

    with (output_dir / "coupled_neurons.csv").open("w", encoding="utf-8") as f:
        f.write("# Model: two squid-axon HH neurons, one-way exponential conductance synapse\n")
        f.write("# Synapse weight=0.2 mS/cm^2, tau=2 ms, E_syn=0 mV; illustrative values\n")
        f.write("# RK4 event conductance is applied at the end of the crossing step (<= dt timing offset)\n")
        f.write("t_ms,V_pre_mV,V_post_mV,g_syn_mS_cm2,I_syn_out_uA_cm2\n")
        for row in zip(result.t, result.pre_v, result.post_v, result.g_syn, result.i_syn_out):
            f.write(",".join(f"{float(value):.10g}" for value in row) + "\n")

    print(f"Presynaptic spikes: {result.pre_spikes.size}")
    print(f"Postsynaptic spikes: {result.post_spikes.size}")
    print(f"Results: {output_dir}")


if __name__ == "__main__":
    main()
