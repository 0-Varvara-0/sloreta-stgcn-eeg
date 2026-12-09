from __future__ import annotations

import os
import sys

os.environ["QT_API"] = "pyside6"

from PySide6.QtWidgets import QApplication

from src.viz.main_window import BrainViewerApp
from src.viz.themes import LIGHT_STYLE, LIGHT_THEME, configure_pyqtgraph


def main() -> int:
    configure_pyqtgraph(LIGHT_THEME)
    app = QApplication(sys.argv)
    app.setApplicationName("NeuroViz Desktop")
    app.setStyleSheet(LIGHT_STYLE)

    window = BrainViewerApp()
    app.aboutToQuit.connect(window.brain_view.cleanup)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
