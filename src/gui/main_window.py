"""Neuron Laboratory main window: parameters | graphs | results, with run controls."""
from __future__ import annotations

from PySide6.QtWidgets import (
    QFileDialog, QHBoxLayout, QMainWindow, QMessageBox, QProgressBar, QPushButton,
    QVBoxLayout, QWidget,
)

from gui.graph_panel import GraphPanel
from gui.parameter_panel import ParameterPanel
from gui.results_panel import ResultsPanel
from gui.worker import SimulationWorker
from interface.results import export_csv, summarize
from interface.session import RunOutcome, SimulationSession
from interface.settings import ValidationError


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("NeuroTouch - Neuron Laboratory (Hodgkin-Huxley)")
        self.resize(1200, 800)
        self._outcome: RunOutcome | None = None
        self._worker: SimulationWorker | None = None

        self.parameters = ParameterPanel()
        self.results = ResultsPanel()
        self.graphs = GraphPanel()

        self.run_button = QPushButton("Run")
        self.stop_button = QPushButton("Stop")
        self.reset_button = QPushButton("Reset")
        self.defaults_button = QPushButton("Restore defaults")
        self.export_button = QPushButton("Export CSV…")
        self.reset_button.setToolTip("Clear graphs and results (parameters are kept)")
        self.defaults_button.setToolTip("Put every parameter back to its default value")

        left = QVBoxLayout()
        left.addWidget(self.parameters)
        for b in (self.run_button, self.stop_button, self.reset_button,
                  self.defaults_button, self.export_button):
            left.addWidget(b)
        left.addWidget(self.results)
        left.addStretch(1)
        left_widget = QWidget()
        left_widget.setLayout(left)
        left_widget.setFixedWidth(340)

        root = QHBoxLayout()
        root.addWidget(left_widget)
        root.addWidget(self.graphs, 1)
        central = QWidget()
        central.setLayout(root)
        self.setCentralWidget(central)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setMaximumWidth(220)
        self.statusBar().addPermanentWidget(self.progress)
        self.statusBar().showMessage("Ready")

        self.run_button.clicked.connect(self.start_run)
        self.stop_button.clicked.connect(self.stop_run)
        self.reset_button.clicked.connect(self.reset_results)
        self.defaults_button.clicked.connect(self.parameters.restore_defaults)
        self.export_button.clicked.connect(self.export_results)
        self._update_buttons()

    # ------------------------------------------------------------ state
    @property
    def running(self) -> bool:
        return self._worker is not None

    def _update_buttons(self) -> None:
        running = self.running
        self.run_button.setEnabled(not running)
        self.stop_button.setEnabled(running)
        self.reset_button.setEnabled(not running)
        self.defaults_button.setEnabled(not running)
        self.export_button.setEnabled(not running and self._outcome is not None
                                      and self._outcome.result.t.size > 1)
        self.parameters.set_inputs_enabled(not running)

    # ---------------------------------------------------------- actions
    def start_run(self) -> None:
        if self.running:
            return
        try:
            session = SimulationSession(self.parameters.settings())
        except ValidationError as exc:
            QMessageBox.warning(self, "Invalid parameters", "\n".join(exc.errors))
            return
        self._worker = SimulationWorker(session, self)
        self._worker.progress.connect(self.progress.setValue)
        self._worker.completed.connect(self._on_completed)
        self._worker.failed.connect(self._on_failed)
        self._worker.finished.connect(self._on_thread_finished)
        self.progress.setValue(0)
        self.statusBar().showMessage("Running…")
        self._update_buttons()
        self._worker.start()

    def stop_run(self) -> None:
        if self._worker is not None:
            self._worker.request_stop()
            self.stop_button.setEnabled(False)
            self.statusBar().showMessage("Stopping…")

    def reset_results(self) -> None:
        if self.running:
            return
        self._outcome = None
        self.graphs.clear()
        self.results.clear()
        self.progress.setValue(0)
        self.statusBar().showMessage("Results cleared")
        self._update_buttons()

    def export_results(self) -> None:
        if self._outcome is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export CSV", "neuron_run.csv", "CSV files (*.csv)")
        if not path:
            return
        try:
            export_csv(self._outcome.result, path, self._outcome.settings)
        except OSError as exc:
            QMessageBox.critical(self, "Export failed", str(exc))
            return
        self.statusBar().showMessage(f"Exported {self._outcome.result.t.size} samples to {path}")

    # ------------------------------------------------- worker callbacks
    def _on_completed(self, outcome: RunOutcome) -> None:
        self._outcome = outcome
        self.graphs.show_result(outcome.result)
        self.results.show_summary(summarize(outcome))
        self.statusBar().showMessage("Done" if outcome.completed else "Stopped")

    def _on_failed(self, message: str) -> None:
        QMessageBox.critical(self, "Simulation failed", message)
        self.statusBar().showMessage("Simulation failed")

    def _on_thread_finished(self) -> None:
        worker, self._worker = self._worker, None
        if worker is not None:
            worker.deleteLater()
        self._update_buttons()

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        if self._worker is not None:
            self._worker.request_stop()
            self._worker.wait(5000)
        super().closeEvent(event)
