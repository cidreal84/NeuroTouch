# Hodgkin-Huxley equations and their biology

Source: Hodgkin & Huxley (1952), J. Physiol. 117:500-544 (squid giant axon, 6.3 degC),
in the modern absolute-voltage convention. Units: ms, mV, uF/cm^2, mS/cm^2, uA/cm^2.

## Membrane equation

    C_m dV/dt = I_ext - I_Na - I_K - I_L

The lipid bilayer is an insulator (a capacitor, C_m = 1 uF/cm^2); ion channels are
parallel conductances. Net current charges or discharges the membrane.

Sign conventions: V = inside - outside; ionic currents are outward-positive
(I = g (V - E)), so I_Na is negative (inward) during a spike; I_ext is
depolarising-positive.

## Currents

    I_Na = g_Na m^3 h (V - E_Na)    g_Na = 120 mS/cm^2, E_Na = +50 mV
    I_K  = g_K  n^4   (V - E_K)     g_K  =  36 mS/cm^2, E_K  = -77 mV
    I_L  = g_L        (V - E_L)     g_L  = 0.3 mS/cm^2, E_L  = -54.387 mV

* **Sodium**: opens fast with depolarisation (m), then inactivates more slowly (h). The
  inward current produces the regenerative upstroke.
* **Potassium** (delayed rectifier): opens slowly (n); the outward current repolarises the
  membrane and causes the afterhyperpolarisation.
* **Leak**: voltage-independent conductance that, with the others, sets rest.
  E_L was chosen by HH so net current is zero at rest; it is not an independent measurement.
* The exponents (3 and 4) and the gate structure are an *empirical* fit to voltage-clamp
  data, interpreted as independent gating particles. They are not a proven molecular
  mechanism (later channel structures show more complex gating).

## Gating kinetics

For x in {m, h, n}:

    dx/dt = phi (alpha_x (1 - x) - beta_x x) = (x_inf - x) / tau_x
    x_inf = alpha / (alpha + beta),    tau_x = 1 / (phi (alpha + beta))

x is the probability a gating particle is in its permissive state. Rate functions (1/ms, V in mV):

    alpha_n = 0.01 (V+55) / (1 - exp(-(V+55)/10))      beta_n = 0.125 exp(-(V+65)/80)
    alpha_m = 0.1  (V+40) / (1 - exp(-(V+40)/10))      beta_m = 4 exp(-(V+65)/18)
    alpha_h = 0.07 exp(-(V+65)/20)                     beta_h = 1 / (1 + exp(-(V+35)/10))

alpha_n and alpha_m are 0/0 at V = -55 and V = -40; the code uses the analytic limits
(0.1 and 1.0 /ms) via a series expansion near the singularity.

**Voltage convention conversion.** The 1952 paper used V as displacement from rest with
*depolarisation negative* (E_Na = -115, E_K = +12, E_L = -10.613 mV). With V_abs = -65 - V_paper
the paper's expressions become exactly the forms above. The -65 mV offset is a convention.

## Temperature

    phi = Q10 ^ ((T - 6.3) / 10),   Q10 = 3

HH proposed scaling rate constants by phi. Here it is applied to gating rates only.

## Numerical method

State y = [V, m, h, n]. Fixed-step classical RK4 (4th-order); adaptive DOP853 at
rtol 1e-10 as the reference. Default dt = 0.01 ms (the fastest time constant at rest is
tau_m ~ 0.2 ms; peak dV/dt is ~ 300 mV/ms).

## Documented simplifications

1. Single isopotential compartment: no spatial propagation, no axon geometry.
2. Only Na+, K+ and lumped leak; no Ca2+, no Na/K pump, no ion concentration changes.
   Reversal potentials are constants.
3. Deterministic gating: infinite channel population, no channel noise.
4. Q10 scaling on gating rates only; conductances and capacitance are temperature-independent.
5. Squid giant axon parameters at 6.3 degC. Mammalian somatosensory neurons differ in channel types,
   kinetics and morphology; this model is a validated starting point, not a touch-neuron model.
6. Resting potential is -64.996 mV rather than exactly -65, because E_L = -54.387 is rounded
   (see validation.md).

## Milestone 2: spike-triggered exponential chemical conductance

For each presynaptic spike at time `t_k`, an event arrives at `t_k + d`, where
`d` is the configurable propagation delay. With instantaneous rise
(`tau_rise = 0`), conductance jumps by peak strength `w` and decays:

    g_syn(t_k+) = g_syn(t_k-) + w
    d g_syn / dt = -g_syn / tau_syn

An optional finite rise time uses two decaying traces. Each event increments
both traces by `w / A`, where `A` normalizes the isolated event's peak to `w`:

    g_syn(t) = (w / A) [exp(-t/tau_decay) - exp(-t/tau_rise)]

with `A` the maximum of the bracketed expression. Require
`0 < tau_rise < tau_decay`. Multiple events add linearly. Excitatory and
inhibitory behavior is set by `E_syn` relative to the postsynaptic voltage;
the provided presets use 0 mV and -80 mV, respectively. Strength, delay, rise,
decay, and reversal potential are configurable per connection.

The synaptic outward-positive current is:

    I_syn,out = g_syn (V_post - E_syn)

The postsynaptic membrane equation becomes:

    C_m dV_post/dt = I_ext,post - I_Na - I_K - I_L - I_syn,out

For a cell `j` with multiple incoming connections `e`, the total outward-positive
synaptic current is the sum across those edges:

    I_syn,total[j] = sum_e g_syn[e] * (V[j] - E_syn[e])

The network runner subtracts this total once in the membrane equation for cell
`j`; each connection retains its own reversal potential and conductance state.

At rest near -65 mV, an illustrative E_syn of 0 mV produces inward current;
an E_syn below rest produces outward current. The sign and effect follow from
the reversal potential, not from a claimed transmitter identity.

This is an event-triggered conductance approximation. It does not model
presynaptic terminal calcium, vesicle release, transmitter diffusion, receptor
binding, receptor-state saturation, or stochastic release. The demo's w,
tau_syn and E_syn are illustrative, not measurements of a squid-axon synapse.
RK4 applies an event at the first sample boundary at or after arrival, with at
most one timestep of onset quantization. See
`experiments/04_synaptic_delay.py` for a delay and strength sweep.
