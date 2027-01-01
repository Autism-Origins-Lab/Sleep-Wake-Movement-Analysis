import os
from pathlib import Path
from typing import SupportsFloat, SupportsInt, cast

from matplotlib.figure import Figure

import numpy as np
import pandas as pd
from PySide6.QtCore import Qt, Signal, Slot
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from visuals.analysis.uncertainty import (
    DATA_ROOT,
    GROUPS,
    WHOLE_RECORDING_COLUMNS,
)

from .plot import (
    COHORT_METRICS,
    COHORT_NAMES,
    NavigationToolbar2QT,
    PlotCanvas,
    plot_correlations,
    plot_group_means,
    plot_within_group,
)
from .worker import CohortAnalysisWorker


COHORT_PLOT_MEANS = "means"
COHORT_PLOT_CORR = "correlations"

RESULT_COLUMN_LABELS = {
    "patient_id": "Patient ID",
    "group": "Cohort",
    "metric": "Measure",
    "metric_state": "Measure and state",
    "n": "Patients",
    "n_patients": "Patients",
    "n_hr": "HR patients",
    "n_lr": "LR patients",
    "n_pairs": "Pairs",
    "n_wake_only": "Wake only",
    "n_sleep_only": "Sleep only",
    "mean": "Mean",
    "sem": "SEM",
    "wake_mean": "Wake mean",
    "wake_sem": "Wake SEM",
    "sleep_mean": "Sleep mean",
    "sleep_sem": "Sleep SEM",
    "difference_hr_minus_lr": "Mean difference (HR − LR)",
    "mean_diff_awake_minus_sleep": "Mean difference (Wake − Sleep)",
    "sem_diff": "Difference SEM",
    "ci_lower": "95% CI lower",
    "ci_upper": "95% CI upper",
    "comparison": "Comparison",
    "t_welch": "Welch t",
    "t_paired": "Paired t",
    "df": "df",
    "p_value": "p-value",
    "bf10_pooled": "BF10",
    "bf10_paired": "BF10",
    "spearman_rho": "Spearman ρ",
    "status": "Status",
    "test_status": "Status",
    **{
        f"{metric}_{state}": f"{measure} ({label})"
        for metric, measure in COHORT_METRICS
        for state, label in (("awake", "Wake"), ("sleep", "Sleep"))
    },
    **{
        f"{metric}_overall": f"{measure} (whole recording)"
        for metric, measure in COHORT_METRICS
        if f"{metric}_overall" in WHOLE_RECORDING_COLUMNS
    },
}


class CohortAnalysisPanel(QWidget):
    """Runs and plots the between-cohort and within-cohort batch statistics."""

    analysis_finished = Signal()

    def __init__(self, data_root=DATA_ROOT, parent=None):
        super().__init__(parent)
        self.data_root = Path(data_root)
        self.worker: CohortAnalysisWorker | None = None
        self.closing = False
        self.results_df: pd.DataFrame | None = None
        self.summaries: pd.DataFrame | None = None
        self.comparisons: pd.DataFrame | None = None
        self.within_group: pd.DataFrame | None = None
        self.correlations: pd.DataFrame | None = None
        self.whole_recording: pd.DataFrame | None = None

        layout = QVBoxLayout(self)

        controls = QHBoxLayout()
        self.run_button = QPushButton("Run Cohort Analysis")
        self.run_button.clicked.connect(self._start_analysis)
        controls.addWidget(self.run_button)

        self.export_button = QPushButton("Export results.txt")
        self.export_button.setEnabled(False)
        self.export_button.clicked.connect(self._export_report)

        self.results_button = QPushButton("View Results")
        self.results_button.setEnabled(False)
        self.results_button.clicked.connect(self._show_results)
        controls.addWidget(self.results_button)
        controls.addWidget(self.export_button)

        controls.addWidget(QLabel("Workers"))
        self.workers_box = QSpinBox()
        cpu_count = os.cpu_count() or 1
        self.workers_box.setRange(1, cpu_count)
        self.workers_box.setValue(min(cpu_count, 8))
        controls.addWidget(self.workers_box)

        controls.addWidget(QLabel("Plot"))
        self.plot_mode_box = QComboBox()
        self.plot_mode_box.addItem("HR vs LR Group Means (± SEM)", COHORT_PLOT_MEANS)
        self.plot_mode_box.addItem("Awake vs Sleep Correlations (Spearman)", COHORT_PLOT_CORR)
        self.plot_mode_box.currentIndexChanged.connect(self._redraw_plot)
        controls.addWidget(self.plot_mode_box)
        controls.addStretch()
        layout.addLayout(controls)

        self.progress = QProgressBar()
        self.progress.setFixedHeight(10)
        self.progress.hide()
        layout.addWidget(self.progress)

        self.status = QLabel(
            f"Ready to analyze patient recordings under {self.data_root}."
        )
        self.status.setWordWrap(True)
        layout.addWidget(self.status)

        plot_container = QWidget()
        plot_layout = QVBoxLayout(plot_container)
        plot_layout.setContentsMargins(0, 0, 0, 0)
        self.figure = Figure(figsize=(12, 6), dpi=100)
        axis = self.figure.add_subplot(111)
        axis.set_axis_off()
        axis.text(
            0.5,
            0.5,
            "Click ‘Run Cohort Analysis’ to compute and plot cohort statistics",
            ha="center",
            transform=axis.transAxes,
            fontsize=11,
        )
        self.canvas = PlotCanvas(self.figure)
        self.canvas.setMinimumHeight(340)
        plot_layout.addWidget(self.canvas, stretch=1)
        plot_layout.addWidget(NavigationToolbar2QT(self.canvas, self))
        self.plot_tabs = QTabWidget()
        self.plot_tabs.addTab(plot_container, "Between Cohorts (HR vs LR)")

        within_container = QWidget()
        within_layout = QVBoxLayout(within_container)
        description = QLabel(
            "Each plot includes participants with both Wake and Sleep measurements for that measure. "
            "Large markers show means and error bars show SEM."
        )
        description.setWordWrap(True)
        within_layout.addWidget(description)
        cohort_tabs = QTabWidget()
        self.within_figures = {}
        self.within_canvases = {}
        for group in GROUPS:
            container = QWidget()
            cohort_layout = QVBoxLayout(container)
            cohort_layout.setContentsMargins(0, 0, 0, 0)
            figure = Figure(figsize=(12, 6), dpi=100)
            axis = figure.add_subplot(111)
            axis.set_axis_off()
            axis.text(
                0.5, 0.5, "Run Cohort Analysis to compare Wake and Sleep",
                ha="center", transform=axis.transAxes,
            )
            canvas = PlotCanvas(figure)
            canvas.setMinimumHeight(340)
            cohort_layout.addWidget(canvas, stretch=1)
            cohort_layout.addWidget(NavigationToolbar2QT(canvas, self))
            cohort_tabs.addTab(container, COHORT_NAMES[group])
            self.within_figures[group] = figure
            self.within_canvases[group] = canvas
        within_layout.addWidget(cohort_tabs, stretch=1)
        self.plot_tabs.addTab(within_container, "Within Cohorts (Wake vs Sleep)")

        whole_recording_container = QWidget()
        whole_recording_layout = QVBoxLayout(whole_recording_container)
        description = QLabel(
            "Sleep + Awake combined: mean of valid 30-second epoch metrics per sensor, "
            "then equal averages across sensors and patients. Artifacts are excluded. "
            "Dots show patients; error bars show group mean and SEM."
        )
        description.setWordWrap(True)
        whole_recording_layout.addWidget(description)
        self.whole_recording_figure = Figure(figsize=(12, 5), dpi=100)
        whole_axis = self.whole_recording_figure.add_subplot(111)
        whole_axis.set_axis_off()
        whole_axis.text(
            0.5, 0.5, "Run Cohort Analysis to calculate whole-recording CoV and skew",
            ha="center", transform=whole_axis.transAxes,
        )
        self.whole_recording_canvas = PlotCanvas(self.whole_recording_figure)
        self.whole_recording_canvas.setMinimumHeight(300)
        whole_recording_layout.addWidget(self.whole_recording_canvas, stretch=1)
        whole_recording_layout.addWidget(
            NavigationToolbar2QT(self.whole_recording_canvas, self)
        )
        self.plot_tabs.addTab(whole_recording_container, "Whole Recording (Sleep + Awake)")

        self.plot_tabs.currentChanged.connect(
            lambda index: self.plot_mode_box.setEnabled(index == 0)
        )
        layout.addWidget(self.plot_tabs, stretch=1)

        self.results_dialog = QDialog(self)
        self.results_dialog.setWindowTitle("Cohort Analysis Results")
        self.results_dialog.resize(1120, 520)
        results_layout = QVBoxLayout(self.results_dialog)
        self.table_tabs = QTabWidget()
        self.tables = {
            "summaries": self._make_table(),
            "comparisons": self._make_table(),
            "within_group": self._make_table(),
            "correlations": self._make_table(),
            "patients": self._make_table(),
            "whole_recording": self._make_table(),
        }
        self.table_tabs.addTab(self.tables["comparisons"], "Between Cohorts (HR vs LR)")
        self.table_tabs.addTab(
            self.tables["within_group"], "Within Cohorts (Wake vs Sleep)"
        )
        self.table_tabs.addTab(self.tables["summaries"], "Group Summaries")
        self.table_tabs.addTab(
            self.tables["correlations"], "Awake vs Sleep Correlations"
        )
        self.table_tabs.addTab(self.tables["patients"], "Patient Results")
        self.table_tabs.addTab(
            self.tables["whole_recording"], "Whole Recording (Sleep + Awake)"
        )
        results_layout.addWidget(self.table_tabs)

    @staticmethod
    def _make_table():
        table = QTableWidget()
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.setAlternatingRowColors(True)
        table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.ResizeToContents
        )
        table.horizontalHeader().setStretchLastSection(True)
        return table

    @staticmethod
    def _populate_table(table, df):
        table.setSortingEnabled(False)
        table.clear()
        table.setRowCount(len(df))
        table.setColumnCount(len(df.columns))
        table.setHorizontalHeaderLabels([
            RESULT_COLUMN_LABELS.get(column, str(column)) for column in df.columns
        ])

        for row_idx, row in enumerate(df.itertuples(index=False, name=None)):
            for col_idx, value in enumerate(row):
                if isinstance(value, (float, np.floating)):
                    text = f"{value:.6g}" if np.isfinite(value) else "undefined"
                elif pd.isna(value):
                    text = "undefined"
                else:
                    text = str(value)
                item = QTableWidgetItem(text)
                if isinstance(value, (int, float, np.number)) and np.isfinite(value):
                    item.setTextAlignment(
                        Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                    )
                table.setItem(row_idx, col_idx, item)
        table.setSortingEnabled(True)

    @Slot()
    def _start_analysis(self):
        if self.worker is not None:
            return
        self.run_button.setEnabled(False)
        self.export_button.setEnabled(False)
        self.workers_box.setEnabled(False)
        self.progress.setRange(0, 0)
        self.progress.show()
        self.status.setText("Discovering patient datasets…")

        self.worker = CohortAnalysisWorker(
            self.data_root, max_workers=self.workers_box.value(), parent=self
        )
        self.worker.progress.connect(self._on_progress)
        self.worker.completed.connect(self._on_completed)
        self.worker.failed.connect(self._on_failed)
        self.worker.finished.connect(self._on_worker_finished)
        self.worker.start()

    @Slot(int, int, str)
    def _on_progress(self, done, total, message):
        if self.closing:
            return
        if total > 0:
            self.progress.setRange(0, total)
            self.progress.setValue(done)
        self.status.setText(message)

    @Slot(object, object, object, object, object, object)
    def _on_completed(
        self, results_df, summaries, comparisons, within_group, correlations, whole_recording
    ):
        if self.closing:
            return
        self.results_df = results_df
        self.summaries = summaries
        self.comparisons = comparisons
        self.within_group = within_group
        self.correlations = correlations
        self.whole_recording = whole_recording

        self._populate_table(self.tables["comparisons"], comparisons)
        self._populate_table(self.tables["within_group"], self._within_group_table(within_group))
        self._populate_table(self.tables["summaries"], summaries)
        self._populate_table(self.tables["correlations"], correlations)
        self._populate_table(self.tables["whole_recording"], whole_recording)
        self._populate_table(
            self.tables["patients"], results_df.reset_index(names="patient_id")
        )

        counts = results_df.groupby("group").size().reindex(GROUPS, fill_value=0)
        self.status.setText(
            f"Completed cohort analysis: HR = {counts['HR']} patients, LR = {counts['LR']} patients."
        )
        self.export_button.setEnabled(True)
        self.results_button.setEnabled(True)
        self._redraw_plot()
        self._redraw_whole_recording_plot()
        plot_within_group(self.within_figures, results_df, within_group)
        for canvas in self.within_canvases.values():
            canvas.draw_idle()

    @Slot(str)
    def _on_failed(self, message):
        if not self.closing:
            self.status.setText(f"Cohort analysis failed: {message}")

    @Slot()
    def _on_worker_finished(self):
        worker, self.worker = self.worker, None
        if worker is not None:
            worker.deleteLater()
        self.progress.hide()
        self.run_button.setEnabled(not self.closing)
        self.workers_box.setEnabled(not self.closing)
        self.analysis_finished.emit()

    @Slot()
    def _show_results(self):
        between_table = (
            "comparisons"
            if self.plot_mode_box.currentData() == COHORT_PLOT_MEANS
            else "correlations"
        )
        table = (between_table, "within_group", "whole_recording")[self.plot_tabs.currentIndex()]
        self.table_tabs.setCurrentWidget(self.tables[table])
        self.results_dialog.show()
        self.results_dialog.raise_()
        self.results_dialog.activateWindow()

    @staticmethod
    def _within_group_table(within_group):
        table = within_group.copy()
        table["group"] = table["group"].replace(COHORT_NAMES)
        table["metric"] = table["metric"].replace(dict(COHORT_METRICS))
        table["status"] = table["status"].replace({
            "ok": "OK",
            "insufficient_patients": "Fewer than 2 pairs",
            "zero_variance_differences": "Constant differences",
        })
        columns = [
            "group", "metric", "n_pairs", "p_value", "bf10_paired", "status",
            "wake_mean", "wake_sem", "sleep_mean", "sleep_sem",
            "mean_diff_awake_minus_sleep", "sem_diff", "t_paired", "df",
            "ci_lower", "ci_upper", "n_wake_only", "n_sleep_only",
        ]
        return table[columns]

    @Slot()
    def _export_report(self):
        results_df = self.results_df
        summaries = self.summaries
        comparisons = self.comparisons
        within_group = self.within_group
        correlations = self.correlations
        whole_recording = self.whole_recording
        if (
            results_df is None
            or summaries is None
            or comparisons is None
            or within_group is None
            or correlations is None
            or whole_recording is None
        ):
            return
        default_path = str(self.data_root.parent / "results.txt")
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Cohort Analysis Report", default_path, "Text Files (*.txt)"
        )
        if not path:
            return
        try:
            tables = (
                ("Patient Results", results_df.reset_index(names="patient_id")),
                ("Group Summaries", summaries),
                ("HR vs LR Comparisons", comparisons),
                ("Within-Group Awake vs Sleep", within_group),
                ("Awake vs Sleep Correlations", correlations),
                ("Whole Recording CoV and Skew (Sleep + Awake)", whole_recording),
            )
            report = "\n\n".join(
                f"=== {title} ===\n{table.to_string(index=False)}"
                for title, table in tables
            )
            Path(path).write_text(report + "\n", encoding="utf-8")
            self.status.setText(f"Report saved to {Path(path).resolve()}")
        except Exception as error:
            self.status.setText(f"Failed to save report: {error}")

    @Slot()
    def _redraw_plot(self):
        if self.results_df is None or self.closing:
            return

        self.figure.clear()
        mode = self.plot_mode_box.currentData()

        if mode == COHORT_PLOT_MEANS:
            plot_group_means(self.figure, self.results_df, self.summaries, self.comparisons)
        else:
            plot_correlations(self.figure, self.results_df, self.correlations)

        self.figure.tight_layout()
        self.canvas.draw_idle()

    def _redraw_whole_recording_plot(self):
        results = self.results_df
        summary = self.whole_recording
        if results is None or summary is None or self.closing:
            return
        figure = self.whole_recording_figure
        figure.clear()
        axes = figure.subplots(1, 2)
        colors = {"HR": "#d95f02", "LR": "#1b9e77"}
        lookup = summary.set_index(["group", "metric"], verify_integrity=True)
        for axis, metric, column, title in zip(
            axes,
            ("cov", "skew"),
            WHOLE_RECORDING_COLUMNS,
            ("Robust CoV (IQR / median)", "Bowley-Galton Skewness"),
        ):
            labels = []
            for position, group in enumerate(GROUPS):
                values = results.loc[results["group"].eq(group), column].to_numpy(dtype=float)
                values = values[np.isfinite(values)]
                key = (group, metric)
                n_patients = int(cast(SupportsInt, lookup.at[key, "n_patients"]))
                labels.append(f"{group}\n(n={n_patients})")
                if not len(values):
                    axis.text(
                        position, 0.5, "No valid patients", ha="center",
                        transform=axis.get_xaxis_transform(), fontsize=9,
                    )
                    continue
                jitter = np.linspace(-0.06, 0.06, len(values)) if len(values) > 1 else np.zeros(1)
                axis.scatter(
                    position + jitter, values, color=colors[group], alpha=0.5,
                    s=32, zorder=2,
                )
                mean = float(cast(SupportsFloat, lookup.at[key, "mean"]))
                sem = float(cast(SupportsFloat, lookup.at[key, "sem"]))
                axis.errorbar(
                    position, mean,
                    yerr=sem if np.isfinite(sem) else None,
                    fmt="D", color=colors[group], markersize=7, capsize=5,
                    linewidth=1.8, zorder=3,
                )
            axis.set_title(title, fontsize=11)
            axis.set_xticks(range(len(GROUPS)), labels)
            axis.set_xlim(-0.5, len(GROUPS) - 0.5)
            axis.set_ylabel("Mean epoch metric (Sleep + Awake)")
            axis.grid(axis="y", linestyle=":", alpha=0.4)
            axis.margins(y=0.15)
        figure.tight_layout()
        self.whole_recording_canvas.draw_idle()

    def prepare_close(self):
        self.closing = True
        self.results_dialog.close()
        if self.worker is not None:
            self.worker.requestInterruption()
