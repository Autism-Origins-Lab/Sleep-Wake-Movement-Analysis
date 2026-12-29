from dataclasses import dataclass
from datetime import timezone
from multiprocessing import freeze_support
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from PySide6.QtCore import (
    QObject,
    QRunnable,
    QSignalBlocker,
    QThread,
    QThreadPool,
    QTimer,
    Qt,
    Signal,
    Slot,
)
from PySide6.QtGui import QKeySequence, QShortcut
from shiboken6 import isValid
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)
import matplotlib.dates as mdates
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.backends.backend_qt import NavigationToolbar2QT
from matplotlib.figure import Figure
from matplotlib.patches import Ellipse
from matplotlib.ticker import FuncFormatter

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from visuals.analysis.sleep_vs_awake import (
    ComparisonData,
    DatasetFiles,
    EPOCH_SECONDS,
    cached_available_sensors,
    cached_load_comparison,
    discover_datasets,
)
from visuals.analysis.uncertainty import (
    DATA_ROOT,
    GROUPS,
    WHOLE_RECORDING_COLUMNS,
    STATES,
    analyze_cohort,
    mean_confidence_ellipse,
    mean_confidence_interval,
    whole_recording_analysis,
)


VIEW_ENTIRE = "entire"
VIEW_EPOCH = "epoch"
VIEW_LABELS = {VIEW_ENTIRE: "Entire recording", VIEW_EPOCH: "30-second epochs"}

METRIC_RAW = "raw"
METRIC_COV = "cov"
METRIC_SKEW = "skew"
METRIC_MAGNITUDE = "magnitude"
METRIC_VELOCITY = "velocity"
METRIC_LABELS = {
    METRIC_RAW: "Raw Data",
    METRIC_MAGNITUDE: "Acceleration Magnitude",
    METRIC_VELOCITY: "Estimated Velocity (30-second means)",
    METRIC_COV: "Robust CoV (IQR / median)",
    METRIC_SKEW: "Bowley-Galton Skewness",
}
METRIC_DESCRIPTIONS = {
    METRIC_RAW: "Original X, Y, and Z acceleration samples.",
    METRIC_MAGNITUDE: "Square root of X squared + Y squared + Z squared at each original sample.",
    METRIC_VELOCITY: "30-second mean X/Y/Z velocity from cumulative acceleration integration; no gravity or drift correction.",
    METRIC_COV: "(Q3 - Q1) / median of acceleration magnitude in each 30-second epoch.",
    METRIC_SKEW: "(Q1 + Q3 - 2 * median) / (Q3 - Q1) of acceleration magnitude in each 30-second epoch.",
}

COHORT_PLOT_MEANS = "means"
COHORT_PLOT_CORR = "correlations"
COHORT_METRICS = (
    ("cov", "Robust CoV (IQR / median)"),
    ("skew", "Bowley-Galton Skewness"),
    ("mag", "Acceleration Magnitude"),
    ("vel", "Estimated Velocity"),
)


# Increasing depth runs DOWN the hypnogram. NREM remains a distinct broad
# label; it is never silently assigned to N2 or N3.
STAGE_LEVELS = {
    "wake": 0, "awake": 0,
    "rem": 1,
    "transitional": 2, "n1": 2,
    "n2": 3,
    "nrem": 4, "sleep": 4,
    "n3": 5,
    "movement": -1,
    "a": -2, "artifact": -2,
}
UNKNOWN_STAGE_LEVEL = -3

STAGE_LABELS = {
    -3: "Unrecognized", -2: "Artifact", -1: "Movement · Awake",
    0: "Wake", 1: "REM · Sleep", 2: "N1 / Transitional · Sleep",
    3: "N2 · Sleep", 4: "NREM · Sleep", 5: "N3 · Sleep",
}


def format_clock(value, position=None):
    """Display a Matplotlib date as a 12-hour time with milliseconds."""
    clock = mdates.num2date(value)
    return clock.strftime("%I:%M:%S:") + f"{clock.microsecond // 1000:03d}" + clock.strftime("\n%p")


def window_bounds(data, window_start=None, window_seconds=None):
    if window_seconds is not None and (not np.isfinite(window_seconds) or window_seconds <= 0):
        raise ValueError("The plot window must be positive and finite.")
    start = max(np.datetime64(data.recording_start, "us"), np.datetime64(
        data.recording_start if window_start is None else window_start, "us"
    ))
    end = data.end if window_seconds is None else min(
        start + np.timedelta64(int(window_seconds * 1e6), "us"), data.end,
    )
    
    if np.isnat(start) or start >= end:
        raise ValueError("The plot window is outside the sleep recording.")
    return start, end


def stage_ticks(stages):
    normalized = [stage.strip().casefold() for stage in stages]
    levels = [STAGE_LEVELS.get(stage, UNKNOWN_STAGE_LEVEL) for stage in normalized]
    legacy = any(stage in ("nrem", "transitional") for stage in normalized)
    ticks = sorted(set(levels) | ({0, 1, 2, 4} if legacy else {0, 1, 2, 3, 5}))
    labels = dict(STAGE_LABELS)
    if "transitional" not in normalized:
        labels[2] = "N1 · Sleep"
    elif "n1" not in normalized:
        labels[2] = "Transitional · Sleep"
    return levels, ticks, [labels[level] for level in ticks]


def configure_time_axis(axis, start, end):
    """Keep a small number of readable time labels as the visible range changes."""
    axis.xaxis.set_major_locator(mdates.AutoDateLocator(
        minticks=3, maxticks=7, interval_multiples=True,
    ))
    seconds = float((np.datetime64(end, "us") - np.datetime64(start, "us"))
                    / np.timedelta64(1, "s"))
    crosses_midnight = np.datetime64(start, "D") != np.datetime64(end, "D")
    if seconds <= 120:
        formatter = FuncFormatter(format_clock)
    elif crosses_midnight:
        formatter = mdates.DateFormatter("%m/%d\n%I:%M %p")
    else:
        formatter = mdates.DateFormatter("%I:%M\n%p")
    axis.xaxis.set_major_formatter(formatter)
    axis.tick_params(axis="x", labelsize=8, labelrotation=0)


def update_raw_comparison_window(data, figure, window_start=None, window_seconds=None):
    """Refresh raw samples in an existing figure without replacing its axes.

    The full, small hypnogram remains in memory. Only raw XYZ samples within
    this window are drawn; no averaging or resampling is applied.
    """
    start, end = window_bounds(data, window_start, window_seconds)
    stage_axis, movement_axis = figure.axes
    first, last = np.searchsorted(data.movement_times, [start, end])
    times = mdates.date2num(data.movement_times[first:last])
    for index, line in enumerate(movement_axis.lines[:3]):
        line.set_data(times, data.acceleration[first:last, index])
    movement_axis.relim()
    movement_axis.autoscale_view(scalex=False, scaley=True)
    movement_axis.set_xlim(mdates.date2num(start), mdates.date2num(end))
    ticks = stage_axis.get_yticks()
    stage_axis.set_ylim(max(ticks) + 0.5, min(ticks) - 0.5)
    configure_time_axis(movement_axis, start, end)
    movement_axis.texts[0].set_visible(first == last)
    return start, end


def update_cov_comparison_window(data, figure, window_start=None, window_seconds=None):
    """Refresh the CoV trace using its aligned 30-second epoch timestamps."""
    return _update_epoch_comparison_window(
        data, data.cov, figure, window_start, window_seconds,
    )


def update_skew_comparison_window(data, figure, window_start=None, window_seconds=None):
    """Refresh the Bowley-Galton skew trace using its aligned epoch timestamps."""
    return _update_epoch_comparison_window(
        data, data.skew, figure, window_start, window_seconds,
    )


def update_magnitude_comparison_window(data, figure, window_start=None, window_seconds=None):
    """Refresh acceleration magnitude at the original sample timestamps."""
    return _update_epoch_comparison_window(
        data, data.magnitude, figure, window_start, window_seconds,
        sample_times=data.movement_times,
    )


def update_velocity_comparison_window(data, figure, window_start=None, window_seconds=None):
    """Refresh the mean X/Y/Z velocity estimates for each 30-second epoch."""
    return _update_epoch_comparison_window(
        data, data.velocity, figure, window_start, window_seconds,
    )


def _update_epoch_comparison_window(data, values, figure, window_start, window_seconds, *, sample_times=None):
    """Apply a sample or epoch window and shared formatting without replacing axes."""
    start, end = window_bounds(data, window_start, window_seconds)
    stage_axis, metric_axis = figure.axes
    sample_times = data.epoch_times if sample_times is None else sample_times
    first, last = np.searchsorted(sample_times, [start, end])
    times = mdates.date2num(sample_times[first:last])
    visible_values = values[first:last]
    series = visible_values[:, None] if visible_values.ndim == 1 else visible_values
    for index, line in enumerate(metric_axis.lines):
        line.set_data(times, series[:, index])
    metric_axis.relim()
    metric_axis.autoscale_view(scalex=False, scaley=True)
    metric_axis.set_xlim(mdates.date2num(start), mdates.date2num(end))
    ticks = stage_axis.get_yticks()
    stage_axis.set_ylim(max(ticks) + 0.5, min(ticks) - 0.5)
    configure_time_axis(metric_axis, start, end)
    metric_axis.texts[0].set_visible(not np.any(np.isfinite(visible_values)))
    
    return start, end


def create_raw_comparison_figure(data, window_start=None, window_seconds=None, figure=None):
    """Overlay foreground XYZ traces on a muted background hypnogram.

    Wake is above sleep stages; deeper stages run downwards. Artifacts and
    unknown labels have separate lanes, and missing epochs break the trace.
    Acceleration uses the left scale and sleep stages use the right scale.
    With no explicit window, the entire recording is displayed.
    An existing Figure can be reused by an embedded Qt canvas.
    """
    figure = Figure(figsize=(8, 6), dpi=100) if figure is None else figure
    figure.clear()
    stage_axis = figure.add_subplot(111)
    movement_axis = stage_axis.twinx()
    
    # Paint the complete movement axes after the hypnogram axes, with a
    # transparent patch so the background trace and shading remain visible.
    
    stage_axis.set_zorder(0)
    movement_axis.set_zorder(1)
    movement_axis.patch.set_visible(False)
    stage_axis.xaxis.set_visible(False)
    movement_axis.xaxis.set_visible(True)
    stage_axis.yaxis.tick_right()
    stage_axis.yaxis.set_label_position("right")
    movement_axis.yaxis.tick_left()
    movement_axis.yaxis.set_label_position("left")
    stage_axis.spines["left"].set_visible(False)
    movement_axis.spines["right"].set_visible(False)
    figure.subplots_adjust(left=0.11, right=0.75, bottom=0.23, top=0.88)
    figure.suptitle(f"{data.recording_start:%m/%d/%Y} · Sensor {data.sensor_id}", fontsize=10)
    levels, ticks, labels = stage_ticks(data.sleep_stages)
    step_times, step_levels = [], []
    previous_end = None
    
    for timestamp, level in zip(data.sleep_times, levels):
        epoch_end = timestamp + np.timedelta64(EPOCH_SECONDS, "s")
        if previous_end is not None and timestamp > previous_end:
            step_times.append(np.nan)
            step_levels.append(np.nan)
        step_times.extend([mdates.date2num(timestamp), mdates.date2num(epoch_end)])
        step_levels.extend([level, level])
        previous_end = epoch_end
    
    stage_line, = stage_axis.step(
        step_times, step_levels, where="post", color="#6e7e91",
        linewidth=2, alpha=0.5, label="Sleep stage",
    )
    
    stage_axis.fill_between(
        step_times, step_levels, max(ticks) + 0.5, step="post",
        color="#7f91a5", alpha=0.12,
    )
    
    stage_axis.set_yticks(ticks, labels, fontsize=8)
    stage_axis.set_ylabel("Sleep stage", fontsize=9, color="#6e7e91")
    stage_axis.tick_params(axis="y", colors="#6e7e91")
    stage_axis.format_xdata = lambda x: format_clock(x).replace("\n", " ")
    stage_axis.format_ydata = lambda y: STAGE_LABELS.get(round(y), "")

    for name, color in zip("XYZ", ("#2975c8", "#dc823a", "#329573")):
        movement_axis.plot([], [], label=name, color=color, linewidth=0.7)
    movement_axis.set_title("Raw XYZ movement and sleep hypnogram", fontsize=11)
    movement_axis.set_ylabel("Acceleration (m/s²)", fontsize=9)
    movement_axis.set_xlabel("Local time", fontsize=9)
    movement_axis.legend(handles=[stage_line, *movement_axis.lines],
                         loc="upper right", ncols=4, fontsize=8)
    movement_axis.grid(alpha=0.15)
    movement_axis.text(
        0.5, 0.5, "No movement samples in this window", ha="center",
        transform=movement_axis.transAxes, visible=False,
    )
    movement_axis.tick_params(axis="y", labelsize=8)
    movement_axis.format_xdata = stage_axis.format_xdata
    update_raw_comparison_window(data, figure, window_start, window_seconds)
    return figure


def create_comparison_figure(data, metric, window_start=None, window_seconds=None, figure=None):
    """Overlay foreground metric traces on a muted background hypnogram.

    Wake is above sleep stages; deeper stages run downwards. Artifacts and
    unknown labels have separate lanes, and missing epochs break the trace.
    Current metric uses the left scale and sleep stages use the right scale.
    With no explicit window, the entire recording is displayed.
    An existing Figure can be reused by an embedded Qt canvas.
    """
    if metric not in ("cov", "skew", "magnitude", "velocity"):
        raise ValueError("Select 'cov', 'skew', 'magnitude', or 'velocity' for the metric plot.")
    figure = Figure(figsize=(8, 6), dpi=100) if figure is None else figure
    figure.clear()
    stage_axis = figure.add_subplot(111)
    metric_axis = stage_axis.twinx()
    # Paint the complete movement axes after the hypnogram axes, with a
    # transparent patch so the background trace and shading remain visible.
    stage_axis.set_zorder(0)
    metric_axis.set_zorder(1)
    metric_axis.patch.set_visible(False)
    stage_axis.xaxis.set_visible(False)
    metric_axis.xaxis.set_visible(True)
    stage_axis.yaxis.tick_right()
    stage_axis.yaxis.set_label_position("right")
    metric_axis.yaxis.tick_left()
    metric_axis.yaxis.set_label_position("left")
    stage_axis.spines["left"].set_visible(False)
    metric_axis.spines["right"].set_visible(False)
    figure.subplots_adjust(left=0.11, right=0.75, bottom=0.23, top=0.88)
    figure.suptitle(f"{data.recording_start:%m/%d/%Y} · Sensor {data.sensor_id}", fontsize=10)
    levels, ticks, labels = stage_ticks(data.sleep_stages)
    step_times, step_levels = [], []
    previous_end = None
    
    for timestamp, level in zip(data.sleep_times, levels):
        epoch_end = timestamp + np.timedelta64(EPOCH_SECONDS, "s")
        if previous_end is not None and timestamp > previous_end:
            step_times.append(np.nan)
            step_levels.append(np.nan)
        step_times.extend([mdates.date2num(timestamp), mdates.date2num(epoch_end)])
        step_levels.extend([level, level])
        previous_end = epoch_end
    stage_line, = stage_axis.step(
        step_times, step_levels, where="post", color="#6e7e91",
        linewidth=2, alpha=0.5, label="Sleep stage",
    )
    stage_axis.fill_between(
        step_times, step_levels, max(ticks) + 0.5, step="post",
        color="#7f91a5", alpha=0.12,
    )
    stage_axis.set_yticks(ticks, labels, fontsize=8)
    stage_axis.set_ylabel("Sleep stage", fontsize=9, color="#6e7e91")
    stage_axis.tick_params(axis="y", colors="#6e7e91")
    stage_axis.format_xdata = lambda x: format_clock(x).replace("\n", " ")
    stage_axis.format_ydata = lambda y: STAGE_LABELS.get(round(y), "")

    if metric == "cov":
        metric_axis.plot([], [], label="CoV", color="#da2c38", linewidth=0.7,
                         marker=".", markersize=3)
        metric_axis.set_title("Coefficient of variance and sleep hypnogram", fontsize=11)
        metric_axis.set_ylabel("Coefficient of variance", fontsize=9)
    elif metric == "skew":
        metric_axis.plot([], [], label="Skew", color="#da2c38", linewidth=0.7,
                         marker=".", markersize=3)
        metric_axis.set_title("Bowley-Galton skew and sleep hypnogram", fontsize=11)
        metric_axis.set_ylabel("Bowley-Galton skewness", fontsize=9)
    elif metric == "magnitude":
        metric_axis.plot([], [], label="Magnitude", color="#da2c38", linewidth=0.7)
        metric_axis.set_title("Acceleration magnitude and sleep hypnogram", fontsize=11)
        metric_axis.set_ylabel("Acceleration magnitude (m/s²)", fontsize=9)
    elif metric == "velocity":
        for name, color in zip(("Vx", "Vy", "Vz"), ("#2975c8", "#dc823a", "#329573")):
            metric_axis.plot([], [], label=name, color=color, linewidth=0.7,
                             marker=".", markersize=3)
        metric_axis.set_title("Estimated velocity (30-second means) and sleep hypnogram", fontsize=11)
        metric_axis.set_ylabel("Estimated velocity (m/s)", fontsize=9)
    metric_axis.set_xlabel("Local time", fontsize=9)
    metric_axis.legend(handles=[stage_line, *metric_axis.lines],
                         loc="upper right", ncols=4, fontsize=8)
    metric_axis.grid(alpha=0.15)
    metric_axis.text(
        0.5, 0.5, "No valid metric values in this window", ha="center",
        transform=metric_axis.transAxes, visible=False,
    )
    metric_axis.tick_params(axis="y", labelsize=8)
    metric_axis.format_xdata = stage_axis.format_xdata
    updater = {
        "cov": update_cov_comparison_window,
        "skew": update_skew_comparison_window,
        "magnitude": update_magnitude_comparison_window,
        "velocity": update_velocity_comparison_window,
    }[metric]
    updater(data, figure, window_start, window_seconds)
    return figure


_WINDOW_UPDATERS = {
    METRIC_RAW: update_raw_comparison_window,
    METRIC_COV: update_cov_comparison_window,
    METRIC_MAGNITUDE: update_magnitude_comparison_window,
    METRIC_VELOCITY: update_velocity_comparison_window,
    METRIC_SKEW: update_skew_comparison_window,
}

def _to_py_datetime(value):
    if isinstance(value, np.datetime64):
        return value.astype("datetime64[us]").astype(object)
    if isinstance(value, pd.Timestamp):
        return value.to_pydatetime()
    return value


def _to_dt64_us(value):
    return np.datetime64(_to_py_datetime(value), "us")


def _num_to_datetime(num, reference):
    """Convert Matplotlib date numbers without timezone drift."""
    ref_dt = _to_py_datetime(reference)
    ref_tz = getattr(ref_dt, "tzinfo", None)
    if ref_tz is None:
        return mdates.num2date(num, tz=timezone.utc).replace(tzinfo=None)
    return mdates.num2date(num, tz=ref_tz)


def _format_window_range(start, end):
    start_dt = _to_py_datetime(start)
    end_dt = _to_py_datetime(end)
    include_date = start_dt.date() != end_dt.date()

    def fmt(dt):
        ms = dt.microsecond // 1000
        if include_date:
            return f"{dt:%Y-%m-%d %I:%M:%S}.{ms:03d} {dt:%p}"
        return f"{dt:%I:%M:%S}.{ms:03d} {dt:%p}"

    return f"Showing {fmt(start_dt)} — {fmt(end_dt)}"


def _update_comparison_window(metric, data, figure, start, seconds):
    updater = _WINDOW_UPDATERS.get(metric, update_skew_comparison_window)
    return updater(data, figure, start, seconds)


class PlotCanvas(FigureCanvasQTAgg):
    def _draw_idle(self):
        # Matplotlib's queued redraw can outlive a window deleted by Qt.
        if isValid(self):
            super()._draw_idle()


def navigation_state(data, minutes, epoch=1, direction=0):
    """Clamp an epoch window to the full sleep timeline, including gaps."""
    window_epochs = max(1, int(np.ceil(float(minutes) * 60 / EPOCH_SECONDS)))
    start = _to_dt64_us(data.recording_start)
    end = _to_dt64_us(data.end)
    total_epochs = max(
        1,
        int(np.ceil((end - start) / np.timedelta64(EPOCH_SECONDS, "s"))),
    )
    maximum = max(1, total_epochs - window_epochs + 1)
    try:
        epoch = int(epoch)
    except (ValueError, TypeError):
        epoch = 1
    epoch = min(maximum, max(1, epoch + direction * window_epochs))
    return epoch, maximum, epoch == 1, epoch == maximum


def selected_time_window(data, mode, epoch=1):
    """Resolve a dropdown selection to (start_dt64, duration_seconds)."""
    start = _to_dt64_us(data.recording_start)
    end = _to_dt64_us(data.end)
    if mode == VIEW_ENTIRE:
        return start, float((end - start) / np.timedelta64(1, "s"))
    if mode == VIEW_EPOCH:
        epoch = navigation_state(data, 0.5, epoch)[0]
        return start + np.timedelta64((epoch - 1) * EPOCH_SECONDS, "s"), float(
            EPOCH_SECONDS
        )
    raise ValueError("Select Entire recording or 30-second epochs.")


@dataclass(frozen=True)
class PlotSelection:
    title: str
    name: str
    data: ComparisonData
    mode: str
    epoch: int
    start: np.datetime64
    seconds: float
    metric: str = METRIC_RAW


class SensorProbeSignals(QObject):
    ready = Signal(int, object, object)
    failed = Signal(int, str)


class SensorProbeTask(QRunnable):
    """Read sensor names from an H5 file off the GUI thread."""

    def __init__(self, request_id, movement_file):
        super().__init__()
        self.request_id = request_id
        self.movement_file = movement_file
        self.signals = SensorProbeSignals()

    def run(self):
        try:
            sensors = cached_available_sensors(self.movement_file)
            self.signals.ready.emit(self.request_id, self.movement_file, sensors)
        except Exception as error:
            self.signals.failed.emit(self.request_id, str(error))


class RecordingLoader(QThread):
    """Load and align a recording off the GUI thread, using an LRU cache."""

    loaded = Signal(object, str)
    failed = Signal(str)

    def __init__(self, movement_file, sleep_file, sensor, dataset_name, parent=None):
        super().__init__(parent)
        self.files = (movement_file, sleep_file, sensor)
        self.dataset_name = dataset_name

    def run(self):
        try:
            movement_file, sleep_file, sensor = self.files
            data = cached_load_comparison(
                movement_file, sleep_file, sensor,
                is_cancelled=self.isInterruptionRequested,
            )

            if not self.isInterruptionRequested():
                self.loaded.emit(data, self.dataset_name)
        except Exception as error:
            if not self.isInterruptionRequested():
                self.failed.emit(str(error))


class CohortAnalysisWorker(QThread):
    """Run the parallel HR vs LR batch analysis from the cohort script off the GUI thread."""

    progress = Signal(int, int, str)
    completed = Signal(object, object, object, object, object)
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
                self.completed.emit(*results)
        except Exception as error:
            if not self.isInterruptionRequested():
                self.failed.emit(str(error))


class ComparisonPanel(QGroupBox):
    loading_finished = Signal()

    def __init__(self, group, data_root=DATA_ROOT, parent=None):
        super().__init__("HR · High Risk" if group == "HR" else "LR · Low Risk", parent)
        self.datasets = discover_datasets(data_root, group)
        self.dataset: DatasetFiles | None = None
        self.data: ComparisonData | None = None
        self.loaded_name = ""
        self.current_metric: str | None = None
        self.worker: RecordingLoader | None = None
        self.closing = False
        self._updating_plot = False
        self._pending_limits = None
        self._sensor_request_id = 0
        self._sensor_probes = {}
        self.view_start = None
        self.view_seconds = None

        layout = QVBoxLayout(self)

        self.selectors = QWidget()
        form = QFormLayout(self.selectors)
        form.setContentsMargins(0, 0, 0, 0)
        self.patient_box = self._selector(form, "Dataset")
        self.movement_box = self._selector(form, "Movement H5")
        self.sleep_box = self._selector(form, "Sleep profile")
        self.sensor_box = self._selector(form, "Sensor")
        self.metric_box = self._selector(form, "Metric")
        self.load_button = QPushButton("Load recording")
        form.addRow(self.load_button)
        layout.addWidget(self.selectors)

        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setFixedHeight(5)
        self.progress.hide()
        layout.addWidget(self.progress)

        self.navigation = QWidget()
        navigation = QHBoxLayout(self.navigation)
        navigation.setContentsMargins(0, 0, 0, 0)
        self.previous_button = QPushButton("Previous")
        self.next_button = QPushButton("Next")
        navigation.addWidget(self.previous_button)
        navigation.addWidget(self.next_button)
        navigation.addWidget(QLabel("Start epoch"))
        self.epoch_box = QSpinBox()
        self.epoch_box.setRange(1, 1)
        self.epoch_box.setKeyboardTracking(False)
        navigation.addWidget(self.epoch_box)
        navigation.addWidget(QLabel("View"))
        self.window_box = QComboBox()
        for mode, label in VIEW_LABELS.items():
            self.window_box.addItem(label, mode)
        navigation.addWidget(self.window_box)
        navigation.addStretch()
        self.navigation.setEnabled(False)
        layout.addWidget(self.navigation)

        self.figure = Figure(figsize=(8, 6), dpi=100)
        axis = self.figure.add_subplot(111)
        axis.set_axis_off()
        axis.text(
            0.5,
            0.5,
            "Select a recording to display its hypnogram and movement metrics",
            ha="center",
            transform=axis.transAxes,
            fontsize=10,
        )
        self.canvas = PlotCanvas(self.figure)
        self.canvas.setMinimumHeight(350)
        layout.addWidget(self.canvas, stretch=1)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        layout.addWidget(self.toolbar)
        self.window_label = QLabel()
        layout.addWidget(self.window_label)
        self.caption = QLabel()
        self.caption.setWordWrap(True)
        layout.addWidget(self.caption)
        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)

        self.view_timer = QTimer(self)
        self.view_timer.setSingleShot(True)
        self.view_timer.setInterval(50)
        self.view_timer.timeout.connect(self._refresh_view)
        self.canvas.mpl_connect("scroll_event", self._zoom)

        self.patient_box.currentIndexChanged.connect(self._select_dataset)
        self.movement_box.currentIndexChanged.connect(self._select_movement)
        self.sleep_box.currentIndexChanged.connect(self._select_sleep)
        self.sensor_box.currentIndexChanged.connect(self._enable_load)
        self.load_button.clicked.connect(self._load)
        self.previous_button.clicked.connect(lambda: self._navigate(-1))
        self.next_button.clicked.connect(lambda: self._navigate(1))
        self.epoch_box.valueChanged.connect(self._render)
        self.window_box.currentIndexChanged.connect(self._render)

        for mode, label in METRIC_LABELS.items():
            self.metric_box.addItem(label, mode)
            self.metric_box.setItemData(
                self.metric_box.count() - 1,
                METRIC_DESCRIPTIONS[mode],
                Qt.ItemDataRole.ToolTipRole,
            )
        self.metric_box.currentIndexChanged.connect(self._render)

        self.patient_box.addItems([dataset.name for dataset in self.datasets])
        if not self.datasets:
            self.load_button.setEnabled(False)
            self.status.setText(f"No datasets found under {Path(data_root) / group}.")

    @staticmethod
    def _selector(form, label):
        selector = QComboBox()
        selector.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        selector.setMinimumContentsLength(12)
        selector.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        form.addRow(label, selector)
        return selector

    @Slot()
    def _select_dataset(self):
        index = self.patient_box.currentIndex()
        dataset = self.datasets[index] if index >= 0 else None
        self.dataset = dataset
        for selector, files in (
            (self.movement_box, dataset.movement_files if dataset else ()),
            (self.sleep_box, dataset.sleep_files if dataset else ()),
        ):
            with QSignalBlocker(selector):
                selector.clear()
                if dataset is not None:
                    for path in files:
                        selector.addItem(str(path.relative_to(dataset.root)), path)
        self._select_movement()

    @Slot()
    def _select_sleep(self):
        if self.sleep_box.currentData() is None:
            self.status.setText("This dataset has no sleep profile file.")
        elif (
            self.movement_box.currentData() is not None and self.sensor_box.count() == 0
        ):
            self._select_movement()
            return
        self._enable_load()

    @Slot()
    def _select_movement(self):
        self._sensor_request_id += 1
        request_id = self._sensor_request_id
        self.load_button.setEnabled(False)
        with QSignalBlocker(self.sensor_box):
            self.sensor_box.clear()

        movement = self.movement_box.currentData()
        if movement is None or self.sleep_box.currentData() is None:
            missing = "movement H5" if movement is None else "sleep profile"
            self.status.setText(f"This dataset has no {missing} file.")
            self._enable_load()
            return

        self.status.setText("Reading available sensors from H5…")
        task = SensorProbeTask(request_id, movement)
        self._sensor_probes[request_id] = task
        task.signals.ready.connect(self._on_sensors_ready)
        task.signals.failed.connect(self._on_sensors_failed)
        QThreadPool.globalInstance().start(task)

    @Slot(int, object, object)
    def _on_sensors_ready(self, request_id, _movement_file, sensors):
        self._sensor_probes.pop(request_id, None)
        if self.closing or request_id != self._sensor_request_id:
            return
        self._apply_sensors(sensors)

    @Slot(int, str)
    def _on_sensors_failed(self, request_id, message):
        self._sensor_probes.pop(request_id, None)
        if self.closing or request_id != self._sensor_request_id:
            return
        self.status.setText(f"Cannot read movement file: {message}")
        self._enable_load()

    def _apply_sensors(self, sensors):
        with QSignalBlocker(self.sensor_box):
            self.sensor_box.clear()
            self.sensor_box.addItems(sensors)
        self.status.setText(
            "Choose files from the same visit, then load the recording."
            if sensors
            else "The selected H5 file has no accelerometer sensors."
        )
        self._enable_load()

    @Slot()
    def _enable_load(self):
        self.load_button.setEnabled(
            self.worker is None
            and self.movement_box.currentData() is not None
            and self.sleep_box.currentData() is not None
            and bool(self.sensor_box.currentText())
        )

    @Slot()
    def _load(self):
        dataset = self.dataset
        if dataset is None or self.worker is not None or not self.load_button.isEnabled():
            return
        self.selectors.setEnabled(False)
        self.progress.show()
        self.status.setText("Loading and aligning recordings…")
        self.worker = RecordingLoader(
            self.movement_box.currentData(),
            self.sleep_box.currentData(),
            self.sensor_box.currentText(),
            dataset.name,
            self,
        )
        self.worker.loaded.connect(self._loaded)
        self.worker.failed.connect(self._failed)
        self.worker.finished.connect(self._load_finished)
        self.worker.start()

    @Slot(object, str)
    def _loaded(self, data: ComparisonData, name: str):
        if self.closing:
            return
        self.view_timer.stop()
        self._pending_limits = None
        self.data = data
        self.loaded_name = name
        self.current_metric = (
            None  # Force fresh figure build in _render() for the new recording.
        )
        self.navigation.setEnabled(True)
        with QSignalBlocker(self.epoch_box):
            self.epoch_box.setValue(1)
        self.status.setText(
            "Entire recording: pan or scroll to zoom. Epoch view: Previous/Next or scrolling moves one epoch."
        )
        self._render()

    def _create_plot(self, target_metric: str, start, seconds):
        """Build the figure directly at the target window (avoids double rendering)."""
        data = self.data
        if data is None:
            return
        self._updating_plot = True
        self.current_metric = target_metric
        self.metric_box.setToolTip(METRIC_DESCRIPTIONS[target_metric])
        try:
            if target_metric == METRIC_RAW:
                create_raw_comparison_figure(
                    data, start, seconds, figure=self.figure
                )
            else:
                create_comparison_figure(
                    data, target_metric, start, seconds, figure=self.figure
                )
            for axis in self.figure.axes:
                axis.callbacks.connect("xlim_changed", self._limits_changed)
        finally:
            self._updating_plot = False

        rec_start = _to_dt64_us(data.recording_start)
        rec_end = _to_dt64_us(data.end)
        start_dt64 = max(rec_start, _to_dt64_us(start))
        end_dt64 = min(
            rec_end,
            start_dt64 + np.timedelta64(int(round(seconds * 1_000_000)), "us"),
        )
        self.view_start = start_dt64
        self.view_seconds = float((end_dt64 - start_dt64) / np.timedelta64(1, "s"))
        self.window_label.setText(_format_window_range(start_dt64, end_dt64))
        self._update_caption()
        self.canvas.draw_idle()

    def _update_caption(self):
        data = self.data
        if data is None:
            return
        unknown = sorted(
            {
                stage
                for stage in data.sleep_stages
                if stage.strip().casefold() not in STAGE_LEVELS
            }
        )
        if self.current_metric == METRIC_RAW:
            caption = (
                f"{self.loaded_name}\n"
                f"{len(data.acceleration):,} raw XYZ samples · {len(data.sleep_stages):,} sleep epochs."
            )
        elif self.current_metric == METRIC_COV:
            caption = (
                f"{self.loaded_name}\n"
                f"{np.count_nonzero(np.isfinite(data.cov)):,} valid robust CoV epochs · "
                f"{len(data.sleep_stages):,} sleep epochs."
            )
        elif self.current_metric == METRIC_SKEW:
            caption = (
                f"{self.loaded_name}\n"
                f"{np.count_nonzero(np.isfinite(data.skew)):,} valid skew epochs · "
                f"{len(data.sleep_stages):,} sleep epochs."
            )
        elif self.current_metric == METRIC_MAGNITUDE:
            caption = (
                f"{self.loaded_name}\n"
                f"{len(data.magnitude):,} acceleration magnitude samples · "
                f"{len(data.sleep_stages):,} sleep epochs."
            )
        else:
            valid = np.count_nonzero(np.all(np.isfinite(data.velocity), axis=1))
            caption = (
                f"{self.loaded_name}\n"
                f"{valid:,} valid velocity epochs · {len(data.sleep_stages):,} sleep epochs.\n"
                "30-second mean X/Y/Z estimates; integration includes gravity and drift."
            )
        if unknown:
            caption += " Unrecognized stages: " + ", ".join(unknown)
        self.caption.setText(caption)

    @Slot(str)
    def _failed(self, message):
        if not self.closing:
            self.status.setText(f"Cannot load recording: {message}")

    @Slot()
    def _load_finished(self):
        worker, self.worker = self.worker, None
        if worker is not None:
            worker.deleteLater()
        self.selectors.setEnabled(not self.closing)
        self.progress.hide()
        self._enable_load()
        self.loading_finished.emit()

    @Slot()
    def _render(self):
        if self.data is None or self.closing:
            return
        self.view_timer.stop()
        self._pending_limits = None

        mode = self.window_box.currentData()
        epoch_view = mode == VIEW_EPOCH
        self.epoch_box.setEnabled(epoch_view)
        self.previous_button.setEnabled(False)
        self.next_button.setEnabled(False)

        if epoch_view:
            epoch, maximum, first, last = navigation_state(
                self.data, 0.5, self.epoch_box.value()
            )
            with QSignalBlocker(self.epoch_box):
                self.epoch_box.setMaximum(maximum)
                self.epoch_box.setValue(epoch)
            self.previous_button.setEnabled(not first)
            self.next_button.setEnabled(not last)

        start, seconds = selected_time_window(self.data, mode, self.epoch_box.value())
        target_metric = self.metric_box.currentData()

        if self.current_metric != target_metric:
            self._create_plot(target_metric, start, seconds)
        else:
            self._draw_window(target_metric, start, seconds)

        self.toolbar.update()
        self.toolbar.push_current()

    def _draw_window(self, metric, start, seconds):
        data = self.data
        if data is None:
            return
        self._updating_plot = True
        try:
            start, end = _update_comparison_window(
                metric, data, self.figure, start, seconds
            )
            self.view_start = _to_dt64_us(start)
            end_dt64 = _to_dt64_us(end)
            self.view_seconds = float(
                (end_dt64 - self.view_start) / np.timedelta64(1, "s")
            )
        finally:
            self._updating_plot = False

        self.window_label.setText(_format_window_range(self.view_start, end_dt64))
        self.canvas.draw_idle()

    def _navigate(self, direction):
        if (
            self.data is None
            or self.view_start is None
            or self.window_box.currentData() != VIEW_EPOCH
        ):
            return
        epoch = 1 + int(
            round(
                (self.view_start - _to_dt64_us(self.data.recording_start))
                / np.timedelta64(EPOCH_SECONDS, "s")
            )
        )
        epoch = navigation_state(self.data, 0.5, epoch, direction)[0]
        with QSignalBlocker(self.epoch_box):
            self.epoch_box.setValue(epoch)
        self._render()

    def _limits_changed(self, axis):
        if self.data is not None and not self._updating_plot and not self.closing:
            self._pending_limits = sorted(axis.get_xlim())
            self.view_timer.start()

    @Slot()
    def _refresh_view(self):
        data = self.data
        if data is None or self._pending_limits is None or self.closing:
            return
        low, high = self._pending_limits
        self._pending_limits = None
        if not np.all(np.isfinite([low, high])):
            return

        first = mdates.date2num(_to_py_datetime(data.recording_start))
        last = mdates.date2num(_to_py_datetime(data.end))

        if self.window_box.currentData() == VIEW_EPOCH:
            epoch = 1 + int(round((low - first) * 86400 / EPOCH_SECONDS))
            with QSignalBlocker(self.epoch_box):
                self.epoch_box.setValue(epoch)
            self._render()
            return

        width = min(max(high - low, 0.001 / 86400), last - first)
        if not np.isfinite(width) or width <= 0:
            return
        low = min(max(low, first), last - width)
        start = _to_dt64_us(_num_to_datetime(low, data.recording_start))
        target_metric = self.metric_box.currentData()
        if self.current_metric != target_metric:
            self._create_plot(target_metric, start, round(width * 86400, 6))
        else:
            self._draw_window(target_metric, start, round(width * 86400, 6))

    def _zoom(self, event):
        if self.data is None or event.inaxes not in self.figure.axes or self.closing:
            return
        if self.window_box.currentData() == VIEW_EPOCH:
            self._navigate(-1 if event.button == "up" else 1)
            return
        low, high = self.figure.axes[1].get_xlim()
        center = event.xdata if event.xdata is not None else (low + high) / 2
        factor = 0.8 if event.button == "up" else 1.25
        self.figure.axes[1].set_xlim(
            center + (low - center) * factor,
            center + (high - center) * factor,
        )

    def plot_selection(self):
        if self.data is None:
            raise ValueError("Load a recording before opening its presentation graph.")
        if self.view_timer.isActive():
            self.view_timer.stop()
            self._refresh_view()
        mode = self.window_box.currentData()
        epoch = self.epoch_box.value()
        if mode == VIEW_ENTIRE and self.view_start is not None and self.view_seconds:
            start, seconds = self.view_start, self.view_seconds
        else:
            start, seconds = selected_time_window(self.data, mode, epoch)
        return PlotSelection(
            self.title(),
            self.loaded_name,
            self.data,
            mode,
            epoch,
            start,
            seconds,
            self.metric_box.currentData(),
        )

    def prepare_close(self):
        self.closing = True
        self._sensor_request_id += 1
        self.view_timer.stop()
        if self.worker is not None:
            self.worker.requestInterruption()


class PresentationGraph(QGroupBox):
    """Independent presentation figure with full-resolution pan/zoom updates."""

    def __init__(self, selection, parent=None):
        super().__init__(selection.title, parent)
        self.selection = selection
        self._updating = False
        self._pending_limits = None

        layout = QVBoxLayout(self)
        mode = VIEW_LABELS[selection.mode]
        if selection.mode == VIEW_EPOCH:
            mode += f" · Epoch {selection.epoch}"
        label = QLabel(f"{selection.name}\n{METRIC_LABELS[selection.metric]} · {mode}")
        label.setWordWrap(True)
        layout.addWidget(label)

        if selection.metric == METRIC_RAW:
            self.figure = create_raw_comparison_figure(
                selection.data, selection.start, selection.seconds
            )
        else:
            self.figure = create_comparison_figure(
                selection.data, selection.metric, selection.start, selection.seconds
            )
        self.canvas = PlotCanvas(self.figure)
        layout.addWidget(self.canvas, stretch=1)
        layout.addWidget(NavigationToolbar2QT(self.canvas, self))

        self._initial_limits = self.figure.axes[1].get_xlim()
        self._recording_limits = (
            mdates.date2num(_to_py_datetime(selection.data.recording_start)),
            mdates.date2num(_to_py_datetime(selection.data.end)),
        )
        self._stage_limits = self.figure.axes[0].get_ylim()

        self._view_timer = QTimer(self)
        self._view_timer.setSingleShot(True)
        self._view_timer.setInterval(50)
        self._view_timer.timeout.connect(self._refresh_window)

        self.canvas.mpl_connect("scroll_event", self._zoom)
        for axis in self.figure.axes:
            axis.callbacks.connect("xlim_changed", self._limits_changed)

    def _limits_changed(self, axis):
        if not self._updating:
            self._pending_limits = sorted(axis.get_xlim())
            self._view_timer.start()

    @Slot()
    def _refresh_window(self):
        if self._pending_limits is None:
            return
        low, high = self._pending_limits
        self._pending_limits = None
        if not np.all(np.isfinite([low, high])):
            return

        if self.selection.mode == VIEW_EPOCH:
            low, high = self._initial_limits
            self._updating = True
            try:
                self.figure.axes[1].set_xlim(low, high)
                self.figure.axes[0].set_ylim(self._stage_limits)
                configure_time_axis(
                    self.figure.axes[1],
                    _num_to_datetime(low, self.selection.data.recording_start),
                    _num_to_datetime(high, self.selection.data.recording_start),
                )
            finally:
                self._updating = False
            self.canvas.draw_idle()
            return

        first, last = self._recording_limits
        width = min(max(high - low, 0.001 / 86400), last - first)
        if not np.isfinite(width) or width <= 0:
            return
        low = min(max(low, first), last - width)
        start = _to_dt64_us(_num_to_datetime(low, self.selection.data.recording_start))

        self._updating = True
        try:
            _update_comparison_window(
                self.selection.metric,
                self.selection.data,
                self.figure,
                start,
                round(width * 86400, 6),
            )
            self.figure.axes[0].set_ylim(self._stage_limits)
        finally:
            self._updating = False
        self.canvas.draw_idle()

    def _zoom(self, event):
        if self.selection.mode == VIEW_EPOCH or event.inaxes not in self.figure.axes:
            return
        low, high = self.figure.axes[1].get_xlim()
        center = event.xdata if event.xdata is not None else (low + high) / 2
        factor = 0.8 if event.button == "up" else 1.25
        self.figure.axes[1].set_xlim(
            center + (low - center) * factor,
            center + (high - center) * factor,
        )


class PresentationWindow(QMainWindow):
    """Two large graphs without file selectors, suitable for showing results."""

    def __init__(self, selections, parent=None):
        super().__init__(parent, Qt.WindowType.Window)
        self.setWindowTitle("HR vs LR — Presentation")
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.resize(1700, 1000)
        self.setMinimumSize(1120, 650)

        content = QWidget()
        layout = QVBoxLayout(content)
        heading = QHBoxLayout()
        heading.addWidget(
            QLabel("HR / LR results · Selections captured when this window opened")
        )
        heading.addStretch()
        self.full_screen_button = QPushButton("Full screen")
        self.full_screen_button.setCheckable(True)
        self.full_screen_button.toggled.connect(self._set_full_screen)
        heading.addWidget(self.full_screen_button)
        layout.addLayout(heading)

        split = QSplitter(Qt.Orientation.Horizontal)
        self.graphs = [PresentationGraph(selection) for selection in selections]
        for graph in self.graphs:
            split.addWidget(graph)
        split.setSizes([850, 850])
        layout.addWidget(split, stretch=1)
        self.setCentralWidget(content)

        self.exit_full_screen = QShortcut(QKeySequence("Esc"), self)
        self.exit_full_screen.activated.connect(
            lambda: self.full_screen_button.setChecked(False)
        )

    @Slot(bool)
    def _set_full_screen(self, enabled):
        if enabled:
            self.showFullScreen()
        else:
            self.showMaximized()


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

    @Slot(object, object, object, object, object)
    def _on_completed(
        self, results_df, summaries, comparisons, within_group, correlations
    ):
        if self.closing:
            return
        self.results_df = results_df
        self.summaries = summaries
        self.comparisons = comparisons
        self.within_group = within_group
        self.correlations = correlations
        whole_recording = whole_recording_analysis(results_df)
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
            self._plot_group_means()
        else:
            self._plot_correlations()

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

    def _plot_group_means(self):
        if self.results_df is None or self.summaries is None or self.comparisons is None:
            return
        colors = {"HR": "#d95f02", "LR": "#1b9e77"}
        offsets = {"HR": -0.15, "LR": 0.15}
        rng = np.random.default_rng(0)

        summary_lookup = self.summaries.set_index(["metric_state", "group"])
        comp_lookup = self.comparisons.set_index("metric_state")

        axes = self.figure.subplots(2, 2)
        for ax, (prefix, title) in zip(axes.flat, COHORT_METRICS):
            for state_idx, state in enumerate(STATES):
                col = f"{prefix}_{state.lower()}"
                for group in GROUPS:
                    x_pos = state_idx + offsets[group]
                    vals = (
                        self.results_df.loc[self.results_df["group"].eq(group), col]
                        .dropna()
                        .to_numpy()
                    )
                    if len(vals):
                        jitter = rng.uniform(-0.04, 0.04, size=len(vals))
                        ax.scatter(
                            x_pos + jitter,
                            vals,
                            color=colors[group],
                            alpha=0.45,
                            s=24,
                            zorder=2,
                        )

                    row = summary_lookup.loc[(col, group)]
                    mean = row["mean"]
                    if np.isfinite(mean):
                        yerr = row["sem"] if np.isfinite(row["sem"]) else 0.0
                        ax.errorbar(
                            x_pos,
                            mean,
                            yerr=yerr,
                            fmt="o",
                            color=colors[group],
                            markersize=7,
                            capsize=4,
                            linewidth=1.8,
                            label=group if state_idx == 0 else None,
                            zorder=3,
                        )

                comp = comp_lookup.loc[col]
                if comp["status"] == "ok":
                    p_txt = f"p={comp['p_value']:.3g}"
                    bf_txt = (
                        f"BF10={comp['bf10_pooled']:.2g}"
                        if np.isfinite(comp["bf10_pooled"])
                        else "BF10=n/a"
                    )
                    ax.text(
                        state_idx,
                        0.97,
                        f"{p_txt}\n{bf_txt}",
                        transform=ax.get_xaxis_transform(),
                        ha="center",
                        va="top",
                        fontsize=8,
                        bbox={
                            "boxstyle": "round,pad=0.2",
                            "fc": "white",
                            "alpha": 0.75,
                        },
                    )

            ax.set_title(title, fontsize=10)
            ax.set_xticks(range(len(STATES)))
            ax.set_xticklabels(STATES)
            ax.set_xlim(-0.5, len(STATES) - 0.5)
            ax.grid(axis="y", linestyle=":", alpha=0.5)
            ax.margins(y=0.22)

        handles, labels = axes.flat[0].get_legend_handles_labels()
        if handles:
            self.figure.legend(handles, labels, loc="upper right", frameon=True)

    def _plot_within_group(self):
        if self.results_df is None or self.within_group is None:
            return
        colors = {"HR": "#d95f02", "LR": "#1b9e77"}
        lookup = self.within_group.set_index(["group", "metric"])
        axes = self.figure.subplots(2, 2)

        for ax, (prefix, title) in zip(axes.flat, COHORT_METRICS):
            columns = [f"{prefix}_{state.lower()}" for state in STATES]

            for group_idx, group in enumerate(GROUPS):
                # Match the complete patient pairs used by the paired test.
                paired = self.results_df.loc[
                    self.results_df["group"].eq(group), columns
                ].dropna()

                positions = np.array([0, 1]) + group_idx * 3
                color = colors[group]

                # Connect each patient's Awake and Sleep measurements.
                for values in paired.to_numpy():
                    ax.plot(
                        positions,
                        values,
                        color=color,
                        alpha=0.18,
                        linewidth=0.8,
                    )

                centers, margins = mean_confidence_interval(paired.to_numpy(dtype=float))
                for state_idx, column in enumerate(columns):
                    values = paired[column]
                    if values.empty:
                        continue

                    x_pos = positions[state_idx]
                    ax.scatter(
                        np.full(len(values), x_pos),
                        values,
                        color=color,
                        alpha=0.45,
                        s=24,
                        zorder=2,
                    )

                    margin = float(margins[state_idx]) if len(values) >= 2 else None

                    ax.errorbar(
                        x_pos,
                        centers[state_idx],
                        yerr=margin,
                        fmt="o",
                        color=color,
                        markersize=7,
                        capsize=4,
                        linewidth=1.8,
                        zorder=3,
                    )

                row = lookup.loc[(group, prefix)]

                if row["status"] == "ok":
                    bf = row["bf10_paired"]
                    bf_text = f"BF10={bf:.2g}" if np.isfinite(bf) else "BF10=n/a"
                    stats_text = f"paired p={row['p_value']:.3g}\n{bf_text}"
                elif row["status"] == "zero_variance_differences":
                    stats_text = "constant differences\npaired test undefined"
                else:
                    stats_text = "insufficient pairs"

                ax.text(
                    positions.mean(),
                    0.97,
                    f"{group} (n={int(row['n_pairs'])})\n{stats_text}",
                    transform=ax.get_xaxis_transform(),
                    ha="center",
                    va="top",
                    fontsize=8,
                    bbox={
                        "boxstyle": "round,pad=0.2",
                        "fc": "white",
                        "alpha": 0.8,
                    },
                )

            ax.set_title(title, fontsize=10)
            ax.set_xticks([0, 1, 3, 4])
            ax.set_xticklabels(
                [f"{group}\n{state}" for group in GROUPS for state in STATES]
            )
            ax.set_xlim(-0.5, 4.5)
            ax.grid(axis="y", linestyle=":", alpha=0.5)
            ax.margins(y=0.3)

    def _plot_correlations(self):
        if self.results_df is None or self.correlations is None:
            return
        colors = {"HR": "#d95f02", "LR": "#1b9e77"}
        corr_lookup = self.correlations.set_index(["group", "metric"])

        axes = self.figure.subplots(2, 2)
        for ax, (prefix, title) in zip(axes.flat, COHORT_METRICS):
            awake_col = f"{prefix}_awake"
            sleep_col = f"{prefix}_sleep"
            for group in GROUPS:
                paired = self.results_df.loc[
                    self.results_df["group"].eq(group), [awake_col, sleep_col]
                ].dropna()
                c_row = corr_lookup.loc[(group, prefix)]
                rho = c_row["spearman_rho"]
                p_val = c_row["p_value"]
                stat_txt = (
                    f"ρ={rho:.2f}, p={p_val:.3g}"
                    if np.isfinite(rho)
                    else "insufficient pairs"
                )
                label = f"{group} (n={int(c_row['n_pairs'])}, {stat_txt})"
                ax.scatter(
                    paired[awake_col],
                    paired[sleep_col],
                    color=colors[group],
                    alpha=0.8,
                    s=36,
                    label=label,
                )

            ax.set_title(title, fontsize=10)
            ax.set_xlabel("Awake")
            ax.set_ylabel("Sleep")
            ax.grid(True, linestyle=":", alpha=0.5)
            ax.legend(fontsize=8, loc="best")

    def prepare_close(self):
        self.closing = True
        if self.worker is not None:
            self.worker.requestInterruption()


class ComparisonWindow(QMainWindow):
    def __init__(self, data_root=DATA_ROOT):
        super().__init__()
        self.setWindowTitle("HR vs LR — Sleep and Movement Analysis")
        self.resize(1600, 1000)
        self.setMinimumSize(1120, 750)
        self.closing = False
        self.presentation_windows = []

        self.tabs = QTabWidget()
        self.setCentralWidget(self.tabs)

        # Tab 1: Side-by-side recording comparison
        recording_tab = QWidget()
        layout = QVBoxLayout(recording_tab)
        heading = QLabel("Sleep & movement")
        font = heading.font()
        font.setPointSize(20)
        font.setBold(True)
        heading.setFont(font)

        heading_row = QHBoxLayout()
        heading_row.addWidget(heading)
        heading_row.addStretch()
        self.presentation_button = QPushButton("Open presentation window")
        self.presentation_button.setEnabled(False)
        self.presentation_button.clicked.connect(self._open_presentation)
        heading_row.addWidget(self.presentation_button)
        layout.addLayout(heading_row)
        layout.addWidget(
            QLabel("Compare sleep stages and movement metrics on a shared timeline.")
        )

        split = QSplitter(Qt.Orientation.Horizontal)
        self.panels = [ComparisonPanel(group, data_root) for group in GROUPS]
        for panel in self.panels:
            split.addWidget(panel)
            panel.loading_finished.connect(self._finish_close)
            panel.loading_finished.connect(self._update_presentation_button)
            panel.load_button.clicked.connect(self._update_presentation_button)
        split.setSizes([800, 800])
        layout.addWidget(split, stretch=1)

        footer = QLabel(
            "Times use the recording's local timeline. Each sleep timestamp starts a 30-second epoch."
        )
        footer.setWordWrap(True)
        layout.addWidget(footer)
        self.tabs.addTab(recording_tab, "Recording Comparison")

        # Tab 2: Batch cohort analysis & plots
        self.cohort_panel = CohortAnalysisPanel(data_root)
        self.cohort_panel.analysis_finished.connect(self._finish_close)
        self.tabs.addTab(self.cohort_panel, "Cohort Analysis (HR vs LR)")

    def _has_active_workers(self):
        return (
            any(panel.worker is not None for panel in self.panels)
            or self.cohort_panel.worker is not None
        )

    @Slot()
    def _update_presentation_button(self):
        self.presentation_button.setEnabled(
            not self.closing
            and all(
                panel.data is not None and panel.worker is None for panel in self.panels
            )
        )

    @Slot()
    def _open_presentation(self):
        if self.closing or any(
            panel.data is None or panel.worker is not None for panel in self.panels
        ):
            self.statusBar().showMessage(
                "Load both HR and LR recordings before opening the presentation."
            )
            return
        window = PresentationWindow(
            [panel.plot_selection() for panel in self.panels], self
        )
        self.presentation_windows.append(window)
        window.destroyed.connect(
            lambda _=None, view=window: self.presentation_windows.remove(view)
        )
        window.showMaximized()

    def closeEvent(self, event):
        self.closing = True
        for window in tuple(self.presentation_windows):
            window.close()
        for panel in self.panels:
            panel.prepare_close()
        self.cohort_panel.prepare_close()

        if self._has_active_workers():
            self.setEnabled(False)
            self.statusBar().showMessage(
                "Finishing active background tasks before closing…"
            )
            event.ignore()
        else:
            event.accept()

    @Slot()
    def _finish_close(self):
        if self.closing and not self._has_active_workers():
            QTimer.singleShot(0, self.close)


def main(data_root=DATA_ROOT):
    application = QApplication.instance() or QApplication(sys.argv)
    window = ComparisonWindow(data_root)
    window.show()
    return application.exec()


if __name__ == "__main__":
    freeze_support()
    raise SystemExit(main())
