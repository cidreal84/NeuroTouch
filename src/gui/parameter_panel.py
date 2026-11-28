"""Parameter controls. Ranges, units and defaults come from interface.settings (one source of truth)."""
from __future__ import annotations

from PySide6.QtWidgets import QDoubleSpinBox, QFormLayout, QGroupBox

from interface.settings import (
    PARAMETER_SPECS, SimulationSettings, default_settings, settings_from_mapping,
)


class ParameterPanel(QGroupBox):
    def __init__(self, parent=None) -> None:
        super().__init__("Parameters", parent)
        form = QFormLayout(self)
        self._boxes: dict[str, QDoubleSpinBox] = {}
        for spec in PARAMETER_SPECS:
            box = QDoubleSpinBox()
            box.setDecimals(spec.decimals)
            box.setRange(spec.minimum, spec.maximum)
            box.setSingleStep(spec.step)
            box.setSuffix(f" {spec.unit}")
            box.setKeyboardTracking(False)
            box.setValue(spec.default)
            self._boxes[spec.key] = box
            form.addRow(spec.label, box)

    def settings(self) -> SimulationSettings:
        """Current values as validated settings (raises interface.settings.ValidationError)."""
        return settings_from_mapping({k: b.value() for k, b in self._boxes.items()})

    def set_settings(self, s: SimulationSettings) -> None:
        for key, box in self._boxes.items():
            box.setValue(getattr(s, key))

    def restore_defaults(self) -> None:
        self.set_settings(default_settings())

    def set_inputs_enabled(self, enabled: bool) -> None:
        for box in self._boxes.values():
            box.setEnabled(enabled)
