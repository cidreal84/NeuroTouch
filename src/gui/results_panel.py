"""Numerical summary of the latest run."""
from __future__ import annotations

import math

from PySide6.QtWidgets import QFormLayout, QGroupBox, QLabel

from interface.results import ResultsSummary

_ROWS = (
    ("resting", "Resting voltage"),
    ("max", "Maximum voltage"),
    ("min", "Minimum voltage"),
    ("spikes", "Detected spikes"),
    ("duration", "Simulation duration"),
)


class ResultsPanel(QGroupBox):
    def __init__(self, parent=None) -> None:
        super().__init__("Results", parent)
        form = QFormLayout(self)
        self._labels: dict[str, QLabel] = {}
        for key, text in _ROWS:
            label = QLabel("-")
            self._labels[key] = label
            form.addRow(text, label)
        self._note = QLabel("")
        self._note.setWordWrap(True)
        form.addRow(self._note)

    def clear(self) -> None:
        for label in self._labels.values():
            label.setText("-")
        self._note.setText("")

    def show_summary(self, s: ResultsSummary) -> None:
        rest = "none found" if math.isnan(s.resting_voltage_mv) else f"{s.resting_voltage_mv:.4f} mV"
        self._labels["resting"].setText(rest)
        self._labels["max"].setText(f"{s.max_voltage_mv:.3f} mV")
        self._labels["min"].setText(f"{s.min_voltage_mv:.3f} mV")
        self._labels["spikes"].setText(str(s.spike_count))
        self._labels["duration"].setText(f"{s.simulated_duration_ms:g} ms")
        self._note.setText(
            "" if s.completed else
            f"Stopped early: {s.simulated_duration_ms:g} of {s.requested_duration_ms:g} ms simulated.")
