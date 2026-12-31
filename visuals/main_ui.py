from multiprocessing import freeze_support
from pathlib import Path
import sys

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QMainWindow

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from visuals.group_analysis.ui import CohortAnalysisPanel


class CohortWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("HR vs LR Cohort Analysis")
        self.resize(1200, 800)
        self.panel = CohortAnalysisPanel()
        self.setCentralWidget(self.panel)
        self.panel.analysis_finished.connect(self._finish_close)

    def closeEvent(self, event):
        self.panel.prepare_close()
        if self.panel.worker is None:
            event.accept()
        else:
            self.setEnabled(False)
            self.statusBar().showMessage("Finishing cohort analysis before closing…")
            event.ignore()

    def _finish_close(self):
        if self.panel.closing:
            QTimer.singleShot(0, self.close)


def main():
    app = QApplication.instance() or QApplication(sys.argv)
    window = CohortWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    freeze_support()
    raise SystemExit(main())
