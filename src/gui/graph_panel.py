"""Embedded matplotlib canvas showing voltage, ionic currents and gating variables."""
from __future__ import annotations

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PySide6.QtWidgets import QVBoxLayout, QWidget

from visualization.lab_plots import draw_lab_figure


class GraphPanel(QWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.figure = Figure(figsize=(7, 8))
        self.canvas = FigureCanvasQTAgg(self.figure)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(NavigationToolbar2QT(self.canvas, self))
        layout.addWidget(self.canvas)
        self.clear()

    def show_result(self, result) -> None:
        draw_lab_figure(self.figure, result)
        self.canvas.draw_idle()

    def clear(self) -> None:
        self.figure.clear()
        self.figure.text(0.5, 0.5, "No results yet - press Run", ha="center", va="center", color="gray")
        self.canvas.draw_idle()
