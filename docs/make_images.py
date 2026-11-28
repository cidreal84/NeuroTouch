"""Generate README figures for NeuroTouch.

Uses the classic Hodgkin-Huxley (1952) squid-axon equations in the
conventional resting-potential-at--65 mV convention. These are textbook
reference figures for documentation, not outputs of the research code.
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch

OUT = Path(__file__).parent / "docs" / "images"
OUT.mkdir(parents=True, exist_ok=True)

GNA, GK, GL = 120.0, 36.0, 0.3
ENA, EK, EL = 50.0, -77.0, -54.387
CM = 1.0


def _rates(v):
    with np.errstate(divide="ignore", invalid="ignore"):
        am = np.where(np.abs(v + 40) < 1e-7, 1.0,
                      0.1 * (v + 40) / (1 - np.exp(-(v + 40) / 10)))
        an = np.where(np.abs(v + 55) < 1e-7, 0.1,
                      0.01 * (v + 55) / (1 - np.exp(-(v + 55) / 10)))
    bm = 4.0 * np.exp(-(v + 65) / 18)
    ah = 0.07 * np.exp(-(v + 65) / 20)
    bh = 1.0 / (1 + np.exp(-(v + 35) / 10))
    bn = 0.125 * np.exp(-(v + 65) / 80)
    return am, bm, ah, bh, an, bn


def stimulus(t):
    return 20.0 if 5.0 <= t < 6.0 else 0.0


def simulate(t_stop=25.0, dt=0.01):
    n_steps = int(round(t_stop / dt))
    t = np.arange(n_steps + 1) * dt
    v = np.empty_like(t); m = np.empty_like(t); h = np.empty_like(t); n = np.empty_like(t)
    v[0] = -65.0
    am, bm, ah, bh, an, bn = _rates(v[0])
    m[0], h[0], n[0] = am / (am + bm), ah / (ah + bh), an / (an + bn)
    for i in range(n_steps):
        am, bm, ah, bh, an, bn = _rates(v[i])
        m[i + 1] = m[i] + dt * (am * (1 - m[i]) - bm * m[i])
        h[i + 1] = h[i] + dt * (ah * (1 - h[i]) - bh * h[i])
        n[i + 1] = n[i] + dt * (an * (1 - n[i]) - bn * n[i])
        ina = GNA * m[i] ** 3 * h[i] * (v[i] - ENA)
        ik = GK * n[i] ** 4 * (v[i] - EK)
        il = GL * (v[i] - EL)
        v[i + 1] = v[i] + dt * (stimulus(t[i]) - ina - ik - il) / CM
    return t, v, m, h, n


def plot_action_potential(t, v):
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.axvspan(5, 6, color="goldenrod", alpha=0.25, label="20 µA/cm² pulse (1 ms)")
    ax.plot(t, v, color="tab:blue", lw=2)
    ax.axhline(-65, color="gray", ls=":", lw=1)
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Membrane potential (mV)")
    ax.set_title("Single Hodgkin-Huxley action potential")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT / "action_potential.png", dpi=160)
    plt.close(fig)


def plot_gating(t, m, h, n):
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.plot(t, m, label="m (Na activation)")
    ax.plot(t, h, label="h (Na inactivation)")
    ax.plot(t, n, label="n (K activation)")
    ax.axvspan(5, 6, color="goldenrod", alpha=0.2)
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Gating variable (0-1)")
    ax.set_title("Gating variables during the spike")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT / "gating_variables.png", dpi=160)
    plt.close(fig)


def plot_schematic():
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.set_xlim(0, 10); ax.set_ylim(0, 5); ax.axis("off")
    cells = {"A": (2.5, 3.5), "B": (2.5, 1.5), "C": (7.5, 2.5)}
    for name, (x, y) in cells.items():
        ax.add_patch(Circle((x, y), 0.6, fc="#dbeafe", ec="tab:blue", lw=2))
        ax.text(x, y, name, ha="center", va="center", fontsize=14, weight="bold")
    def arrow(p, q, label, color):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=18,
                                     lw=2, color=color, shrinkA=22, shrinkB=22))
    arrow(cells["A"], cells["C"], "excitatory", "tab:green")
    arrow(cells["B"], cells["C"], "inhibitory", "tab:red")
    ax.text(5.0, 3.9, "excitatory synapse", color="tab:green", ha="center", fontsize=10)
    ax.text(5.0, 1.1, "inhibitory synapse", color="tab:red", ha="center", fontsize=10)
    ax.text(2.5, 4.7, "input", ha="center", fontsize=10)
    ax.annotate("", xy=(2.5, 4.1), xytext=(2.5, 4.6),
                arrowprops=dict(arrowstyle="-|>", lw=2, color="gray"))
    ax.set_title("Directed two-neuron network (Milestone 2 topology)")
    fig.tight_layout()
    fig.savefig(OUT / "network_schematic.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    t, v, m, h, n = simulate()
    plot_action_potential(t, v)
    plot_gating(t, m, h, n)
    plot_schematic()
    print("Wrote figures to", OUT)
