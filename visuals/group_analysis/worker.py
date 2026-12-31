from pathlib import Path

from PySide6.QtCore import QThread, Signal

from visuals.analysis.uncertainty import analyze_cohort, whole_recording_analysis


class CohortAnalysisWorker(QThread):
    """Run the parallel HR vs LR batch analysis from the cohort script off the GUI thread."""

    progress = Signal(int, int, str)
    completed = Signal(object, object, object, object, object, object)
    failed = Signal(str)

    def __init__(self, data_root, max_workers=None, parent=None):
        super().__init__(parent)
        self.data_root = Path(data_root)
        self.max_workers = max_workers

    def run(self):
        try:
            results = analyze_cohort(
                self.data_root,
                self.max_workers,
                progress=self.progress.emit,
                is_cancelled=self.isInterruptionRequested,
            )
            if results is not None and not self.isInterruptionRequested():
                whole_recording = whole_recording_analysis(results[0])
                if not self.isInterruptionRequested():
                    self.completed.emit(*results, whole_recording)
        except Exception as error:
            if not self.isInterruptionRequested():
                self.failed.emit(str(error))
