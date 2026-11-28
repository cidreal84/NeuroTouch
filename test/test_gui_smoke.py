"""Offscreen smoke test of the PySide6 window. Skipped automatically if PySide6 is not installed.

Run with real pytest on a machine that has PySide6:  pytest tests/test_gui_smoke.py
"""
import os

import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_API", "pyside6")

from PySide6.QtCore import QEventLoop, QTimer  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from gui.main_window import MainWindow  # noqa: E402
from interface.settings import PARAMETER_SPECS, default_settings  # noqa: E402


def _wait_until_idle(win, timeout_ms=60000):
    loop = QEventLoop()
    timer = QTimer()
    timer.setInterval(20)
    timer.timeout.connect(lambda: loop.quit() if not win.running else None)
    timer.start()
    QTimer.singleShot(timeout_ms, loop.quit)
    loop.exec()
    timer.stop()
    assert not win.running, "worker did not finish"


def test_window_runs_displays_results_and_resets():
    app = QApplication.instance() or QApplication([])
    win = MainWindow()
    assert win.parameters.settings() == default_settings()
    assert len(PARAMETER_SPECS) == 8 and not win.stop_button.isEnabled() and not win.export_button.isEnabled()

    win.start_run()
    _wait_until_idle(win)
    assert win._outcome is not None and win._outcome.completed
    assert len(win.graphs.figure.axes) == 3
    assert int(win.results._labels["spikes"].text()) >= 1
    assert win.export_button.isEnabled() and win.run_button.isEnabled()

    win.reset_results()
    assert win._outcome is None and win.results._labels["spikes"].text() == "-"

    win.parameters._boxes["g_na"].setValue(50.0)
    win.parameters.restore_defaults()
    assert win.parameters.settings() == default_settings()
    win.close()
    del app
