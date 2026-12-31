import os
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.patches import Ellipse

import numpy as np
import pandas as pd
from PySide6.QtCore import Qt, Signal, Slot
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from visuals.analysis.uncertainty import (
    DATA_ROOT,
    GROUPS,
    STATES,
    WHOLE_RECORDING_COLUMNS,
    mean_confidence_ellipse,
    mean_confidence_interval,
)

from .plot import (
    COHORT_METRICS,
    NavigationToolbar2QT,
    PlotCanvas,
    plot_correlations,
    plot_group_means,
)
from .worker import CohortAnalysisWorker


COHORT_PLOT_MEANS = "means"
COHORT_PLOT_CORR = "correlations"


class CohortAnalysisPanel(QWidget):
    """Runs and plots the HR vs LR cohort statistics from the batch script."""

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
        self.run_button = QPushButton("Run HR vs LR Analysis")
        self.run_button.clicked.connect(self._start_analysis)
        controls.addWidget(self.run_button)

        self.export_button = QPushButton("Export results.txt")
        self.export_button.setEnabled(False)
        self.export_button.clicked.connect(self._export_report)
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

        splitter = QSplitter(Qt.Orientation.Vertical)

        plot_container = QWidget()
        plot_layout = QVBoxLayout(plot_container)
        plot_layout.setContentsMargins(0, 0, 0, 0)
        self.figure = Figure(figsize=(12, 6), dpi=100)
        axis = self.figure.add_subplot(111)
        axis.set_axis_off()
        axis.text(
            0.5,
            0.5,
            "Click 'Run HR vs LR Analysis' to compute and plot cohort statistics",
            ha="center",
            transform=axis.transAxes,
            fontsize=11,
        )
        self.canvas = PlotCanvas(self.figure)
        self.canvas.setMinimumHeight(340)
        plot_layout.addWidget(self.canvas, stretch=1)
        plot_layout.addWidget(NavigationToolbar2QT(self.canvas, self))
        self.plot_tabs = QTabWidget()
        self.plot_tabs.addTab(plot_container, "State Comparisons")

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
            0.5, 0.5, "Run HR vs LR Analysis to calculate whole-recording CoV and skew",
            ha="center", transform=whole_axis.transAxes,
        )
        self.whole_recording_canvas = PlotCanvas(self.whole_recording_figure)
        self.whole_recording_canvas.setMinimumHeight(300)
        whole_recording_layout.addWidget(self.whole_recording_canvas, stretch=1)
        whole_recording_layout.addWidget(
            NavigationToolbar2QT(self.whole_recording_canvas, self)
        )
        self.plot_tabs.addTab(whole_recording_container, "Whole Recording (Sleep + Awake)")

        ellipse_container = QWidget()
        ellipse_layout = QVBoxLayout(ellipse_container)
        ellipse_description = QLabel(
            "Awake (x) vs Sleep (y), separately for HR (blue) and LR (purple). "
            "Ellipse centers show group means; crosshairs show marginal 95% confidence "
            "intervals. Ellipse outlines are joint 95% confidence "
            "regions for the means (Hotelling T-squared, assuming bivariate normality). "
            "Paired p-values and BF10 test the mean "
            "Awake - Sleep difference. Ellipses need at least 3 pairs and "
            "non-collinear measurements."
        )
        ellipse_description.setWordWrap(True)
        ellipse_layout.addWidget(ellipse_description)
        self.ellipse_figure = Figure(figsize=(12, 8), dpi=100)
        ellipse_axis = self.ellipse_figure.add_subplot(111)
        ellipse_axis.set_axis_off()
        ellipse_axis.text(
            0.5, 0.5, "Run HR vs LR Analysis to plot Awake vs Sleep confidence ellipses",
            ha="center", transform=ellipse_axis.transAxes,
        )
        self.ellipse_canvas = PlotCanvas(self.ellipse_figure)
        self.ellipse_canvas.setMinimumHeight(500)
        ellipse_layout.addWidget(self.ellipse_canvas, stretch=1)
        ellipse_layout.addWidget(NavigationToolbar2QT(self.ellipse_canvas, self))
        self.plot_tabs.addTab(ellipse_container, "Awake vs Sleep Confidence Ellipses")
        self.plot_tabs.currentChanged.connect(
            lambda index: self.plot_mode_box.setEnabled(index == 0)
        )
        splitter.addWidget(self.plot_tabs)

        self.table_tabs = QTabWidget()
        self.tables = {
            "summaries": self._make_table(),
            "comparisons": self._make_table(),
            "within_group": self._make_table(),
            "correlations": self._make_table(),
            "patients": self._make_table(),
            "whole_recording": self._make_table(),
        }
        self.table_tabs.addTab(self.tables["comparisons"], "HR vs LR Comparisons")
        self.table_tabs.addTab(
            self.tables["within_group"], "Within-Group Awake vs Sleep"
        )
        self.table_tabs.addTab(self.tables["summaries"], "Group Summaries")
        self.table_tabs.addTab(
            self.tables["correlations"], "Awake vs Sleep Correlations"
        )
        self.table_tabs.addTab(self.tables["patients"], "Patient Results")
        self.table_tabs.addTab(
            self.tables["whole_recording"], "Whole Recording (Sleep + Awake)"
        )
        splitter.addWidget(self.table_tabs)

        splitter.setSizes([560, 320])
        layout.addWidget(splitter, stretch=1)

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
        table.setHorizontalHeaderLabels([str(col) for col in df.columns])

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
        self._populate_table(self.tables["within_group"], within_group)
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
        self._redraw_plot()
        self._redraw_whole_recording_plot()
        self._redraw_ellipse_plot()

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
            self, "Save HR vs LR Report", default_path, "Text Files (*.txt)"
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
        lookup = summary.set_index(["group", "metric"])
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
                row = lookup.loc[(group, metric)]
                labels.append(f"{group}\n(n={int(row['n_patients'])})")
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
                axis.errorbar(
                    position, row["mean"],
                    yerr=float(row["sem"]) if np.isfinite(row["sem"]) else None,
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

    def _redraw_ellipse_plot(self):
        if self.results_df is None or self.within_group is None or self.closing:
            return
        figure = self.ellipse_figure
        figure.clear()
        axes = figure.subplots(2, 2)
        colors = {"HR": "#327fbd", "LR": "#8a4c98"}
        lookup = self.within_group.set_index(["group", "metric"])
        for letter, axis, (metric, title) in zip("ABCD", axes.flat, COHORT_METRICS):
            notes = []
            group_labels = []
            for group in GROUPS:
                columns = [f"{metric}_awake", f"{metric}_sleep"]
                pairs = self.results_df.loc[
                    self.results_df["group"].eq(group), columns
                ].to_numpy(dtype=float)
                pairs = pairs[np.isfinite(pairs).all(axis=1)]
                n = len(pairs)
                color = colors[group]
                row = lookup.loc[(group, metric)]
                if row["status"] == "ok":
                    bf = row["bf10_paired"]
                    bf_text = f"{bf:.2g}" if np.isfinite(bf) else "n/a"
                    notes.append(f"{group}: paired p={row['p_value']:.3g} (BF10={bf_text})")
                elif row["status"] == "zero_variance_differences":
                    notes.append(f"{group}: paired test undefined (constant differences)")
                else:
                    notes.append(f"{group}: paired test unavailable (need 2 pairs)")

                if n:
                    center, margins = mean_confidence_interval(pairs)
                    if n >= 2:
                        axis.errorbar(
                            *center, xerr=margins[0], yerr=margins[1], fmt="none",
                            ecolor=color, elinewidth=1.2, capsize=0, alpha=0.85,
                        )
                    else:
                        axis.plot(*center, marker="+", color=color, markersize=10)
                    label_anchor = center.copy()
                geometry = mean_confidence_ellipse(pairs)
                if geometry is not None:
                    center, lengths, angle = geometry
                    axis.add_patch(Ellipse(
                        xy=center, width=lengths[0], height=lengths[1], angle=angle,
                        facecolor="none", edgecolor=color, linewidth=1.8,
                    ))
                    # Position direct labels at the top/bottom of the ellipse.
                    theta = np.radians(angle)
                    half_height = np.hypot(lengths[0] * np.sin(theta),
                                           lengths[1] * np.cos(theta)) / 2
                    label_anchor[1] += half_height * (-1 if group == "HR" else 1)
                else:
                    reason = "need 3 pairs" if n < 3 else "singular covariance"
                    group_labels.append((None, f"{group}: ellipse unavailable ({reason})", group))
                if n:
                    group_labels.append((label_anchor, f"{group} (n={n})", group))

            axis.autoscale_view()
            axis.margins(x=0.3, y=0.3)
            missing = []
            for anchor, label, group in group_labels:
                if anchor is None:
                    missing.append(label)
                else:
                    axis.annotate(
                        label, xy=anchor, xytext=(6, -7 if group == "HR" else 7),
                        textcoords="offset points", ha="left",
                        va="top" if group == "HR" else "bottom", fontsize=9,
                        color=colors[group],
                    )
            if missing:
                axis.text(0.02, 0.02, "\n".join(missing), transform=axis.transAxes,
                          fontsize=7, va="bottom", color="#555555")

            axis.spines[["top", "right"]].set_visible(False)
            axis.spines[["left", "bottom"]].set_color("#777777")
            axis.tick_params(direction="in", length=4, colors="#444444", labelsize=9)
            axis.set_xlabel("Awake")
            axis.set_ylabel("Sleep")
            axis.text(
                -0.14, 1.35, letter, transform=axis.transAxes,
                fontsize=13, fontweight="bold", va="top",
            )
            axis.text(0, 1.35, title, transform=axis.transAxes,
                      fontsize=10, fontweight="bold", va="top")
            axis.text(0.2, 1.21, "\n".join(notes), transform=axis.transAxes,
                      fontsize=9, va="top", linespacing=1.4)
        figure.subplots_adjust(left=0.09, right=0.97, bottom=0.09, top=0.84,
                               hspace=0.9, wspace=0.35)
        self.ellipse_canvas.draw_idle()


    def prepare_close(self):
        self.closing = True
        if self.worker is not None:
            self.worker.requestInterruption()
