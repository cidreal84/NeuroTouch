"""Entry point:  python -m gui   (or the `neurotouch-lab` script after `pip install -e ".[gui]"`)."""
from __future__ import annotations

import os
import sys

os.environ.setdefault("QT_API", "pyside6")   # make matplotlib's Qt backend use PySide6


def main() -> int:
    from PySide6.QtWidgets import QApplication

    from gui.main_window import MainWindow

    app = QApplication.instance() or QApplication(sys.argv)
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
