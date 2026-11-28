"""Summary statistics and CSV export of a run (Qt-free)."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from interface.session import RunOutcome
from simulation.analysis import detect_spikes

SPIKE_THRESHOLD_MV = 0.0   # upward crossings of 0 mV, as in simulation.analysis / Experiments 01-02

CSV_COLUMNS = ("t_ms", "V_mV", "m", "h", "n", "I_ext_uA_cm2", "I_Na_uA_cm2", "I_K_uA_cm2", "I_L_uA_cm2")


@dataclass(frozen=True)
class ResultsSummary:
    resting_voltage_mv: float      # zero-current fixed point of the parameters used (NaN if none found)
    max_voltage_mv: float
    min_voltage_mv: float
    spike_count: int
    simulated_duration_ms: float   # actually simulated (shorter than requested if stopped)
    requested_duration_ms: float
    completed: bool


def summarize(outcome: RunOutcome, threshold: float = SPIKE_THRESHOLD_MV) -> ResultsSummary:
    r = outcome.result
    return ResultsSummary(
        resting_voltage_mv=outcome.rest_voltage,
        max_voltage_mv=float(np.max(r.v)),
        min_voltage_mv=float(np.min(r.v)),
        spike_count=int(detect_spikes(r.t, r.v, threshold).size),
        simulated_duration_ms=float(r.t[-1] - r.t[0]),
        requested_duration_ms=outcome.settings.duration_ms,
        completed=outcome.completed,
    )


def _metadata_lines(settings, result) -> list[str]:
    from dataclasses import asdict

    from interface.settings import PARAMETER_SPECS, SPEC_BY_KEY, parameters_from_settings
    p = parameters_from_settings(settings)
    lines = ["# NeuroTouch Neuron Laboratory export",
             "# solver: rk4 (fixed step), constant applied current from t = 0, gates start at steady state at v_init"]
    for spec in PARAMETER_SPECS:
        lines.append(f"# {spec.key} = {getattr(settings, spec.key)!r} {spec.unit}")
    lines.append(f"# parameter_set = {p.name}")
    lines.append(f"# e_na = {p.e_na!r} mV, e_k = {p.e_k!r} mV, e_leak = {p.e_leak!r} mV")
    lines.append(f"# temperature_c = {result.temperature_c!r}, q10 = {p.q10!r}")
    return lines


def export_csv(result, path, settings=None) -> Path:
    """Write the full time series (one row per sample, units in the column header).

    If `settings` (interface.settings.SimulationSettings) is given, the file starts with `# ` comment
    lines recording every setting and the model constants, so the run can be reproduced from the file.
    Read it with pandas.read_csv(path, comment="#"), or with numpy.genfromtxt(path, delimiter=",",
    names=True, skip_header=<number of "# " lines>) (names=True would otherwise take the column
    names from the first comment line).
    Without `settings` the file is a plain CSV exactly as before.
    """
    path = Path(path)
    cols = (result.t, result.v, result.m, result.h, result.n,
            result.i_ext, result.i_na, result.i_k, result.i_leak)
    with path.open("w", newline="", encoding="utf-8") as fh:
        if settings is not None:
            fh.write("\n".join(_metadata_lines(settings, result)) + "\n")
        w = csv.writer(fh)
        w.writerow(CSV_COLUMNS)
        for row in zip(*cols):
            w.writerow([f"{x:.10g}" for x in row])
    return path
