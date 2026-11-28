"""Background thread that runs a SimulationSession so the window stays responsive."""
from __future__ import annotations

from PySide6.QtCore import QThread, Signal

from interface.session import SimulationSession


class SimulationWorker(QThread):
    progress = Signal(int)       # percent, 0-100
    completed = Signal(object)   # RunOutcome (completed=False if the run was stopped)
    failed = Signal(str)         # error message

    def __init__(self, session: SimulationSession, parent=None) -> None:
        super().__init__(parent)
        self._session = session

    def request_stop(self) -> None:
        self._session.cancel()

    def run(self) -> None:   # executes in the worker thread; never touches widgets
        try:
            outcome = self._session.run(progress=lambda f: self.progress.emit(int(round(f * 100))))
        except Exception as exc:  # noqa: BLE001 - report any failure to the GUI thread
            self.failed.emit(str(exc))
            return
        self.completed.emit(outcome)
