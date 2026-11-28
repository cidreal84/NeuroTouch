"""Reference parameter sets for conductance-based neuron models.

UNITS (used everywhere in NeuroTouch unless stated otherwise)
-------------------------------------------------------------
    time                    ms
    membrane potential      mV
    capacitance density     uF/cm^2
    conductance density     mS/cm^2
    current density         uA/cm^2
    temperature             degrees Celsius

These are self-consistent: 1 mS/cm^2 * 1 mV = 1 uA/cm^2, and
1 uA/cm^2 / 1 uF/cm^2 = 1 mV/ms. So C dV/dt = I needs no unit conversion.

SIGN CONVENTIONS
----------------
* V is the *absolute* membrane potential (inside minus outside), so rest is
  about -65 mV and depolarisation means V becomes less negative.
* Ionic currents are *outward-positive*: I_ion = g * (V - E_ion).
  Sodium current is therefore negative (inward) when V < E_Na.
* The applied current I_ext is *depolarising-positive* (injected positive
  charge raises V).
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class HodgkinHuxleyParameters:
    """Parameters of a single-compartment Hodgkin-Huxley membrane patch."""

    name: str
    source: str
    c_m: float            # uF/cm^2   membrane capacitance density
    g_na_max: float       # mS/cm^2   maximal sodium conductance density
    g_k_max: float        # mS/cm^2   maximal potassium conductance density
    g_leak: float         # mS/cm^2   leak conductance density
    e_na: float           # mV        sodium reversal potential
    e_k: float            # mV        potassium reversal potential
    e_leak: float         # mV        leak reversal potential
    reference_temperature_c: float  # degC temperature at which rates are specified
    q10: float            # -         temperature coefficient of gating rate constants


#: Squid giant axon, Hodgkin & Huxley (1952), J. Physiol. 117:500-544.
#:
#: Conductances, capacitance and the rate-constant functions are those of the
#: original paper (measured at 6.3 degC).  The paper expressed voltage as a
#: displacement from rest with *depolarisation negative* (E_Na = -115 mV,
#: E_K = +12 mV, E_leak = -10.613 mV).  Here that is converted to the modern
#: absolute convention by assuming a resting potential of -65 mV, giving
#: E_Na = +50, E_K = -77, E_leak = -54.387 mV.  The -65 mV offset is a
#: convention (the paper only reports displacements from each axon's own rest).
#: E_leak is not an independent measurement: HH chose it so that the net
#: membrane current is exactly zero at rest.
SQUID_AXON_HH1952 = HodgkinHuxleyParameters(
    name="Squid giant axon (HH 1952)",
    source="Hodgkin & Huxley 1952, J Physiol 117:500-544; modern absolute-voltage convention",
    c_m=1.0,
    g_na_max=120.0,
    g_k_max=36.0,
    g_leak=0.3,
    e_na=50.0,
    e_k=-77.0,
    e_leak=-54.387,
    reference_temperature_c=6.3,
    q10=3.0,
)
