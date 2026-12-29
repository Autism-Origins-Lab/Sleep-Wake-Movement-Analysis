from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from threading import Lock

import h5py
import numpy as np

from movement_data_parse.h5_parser import load_acceleration_data
from movement_metrics.acceleration_magnitude import compute_acceleration_magnitude
from movement_metrics.bowley_skew import calculate_bowley_skew_df
from movement_metrics.cov import calculate_cov_df
from movement_metrics.velocity import calculate_velocity_stats_df
from sleep_data_parse.txt_parser import parse_sleep_profile


EPOCH_SECONDS = 30


@dataclass
class ComparisonData:
    acceleration: np.ndarray
    cov: np.ndarray
    skew: np.ndarray
    movement_times: np.ndarray
    epoch_times: np.ndarray
    sleep_times: np.ndarray
    sleep_stages: np.ndarray
    recording_start: datetime
    sensor_id: str
    magnitude: np.ndarray
    velocity: np.ndarray

    @property
    def end(self):
        return self.sleep_times[-1] + np.timedelta64(EPOCH_SECONDS, "s")


def available_sensors(movement_file):
    """List only sensors with both XYZ acceleration and timestamps."""
    with h5py.File(movement_file, "r") as recording:
        if "Sensors" not in recording:
            raise ValueError("The movement file has no Sensors group.")
        sensors = recording["Sensors"]
        if not isinstance(sensors, h5py.Group):
            raise ValueError("The movement file's Sensors object must be a group.")
        return sorted(
            sensor_id for sensor_id, sensor in sensors.items()
            if isinstance(sensor, h5py.Group)
            and "Accelerometer" in sensor and "Time" in sensor
        )


def date_sleep_times(timestamps, recording_start):
    """Attach the header date to time-only rows, advancing across midnight.

    Rows which already contain a date retain it. Header and movement datetimes
    are naive local times, matching the existing H5 parser's fromtimestamp().
    """
    result = []
    current_date = recording_start.date()
    previous = recording_start
    for timestamp in np.asarray(timestamps, dtype="datetime64[us]"):
        if np.isnat(timestamp):
            raise ValueError("Sleep timestamps contain a missing time.")
        parsed = timestamp.astype(datetime)
        if parsed.year == 1900:
            parsed = datetime.combine(current_date, parsed.time())
            if parsed < previous:
                # A decreasing clock near midnight means the next calendar day.
                # Small backwards jumps are invalid, not a new overnight epoch.
                if previous - parsed < timedelta(hours=12):
                    raise ValueError("Sleep timestamps are out of order.")
                parsed += timedelta(days=1)
        if parsed < recording_start or (result and parsed <= previous):
            raise ValueError("Sleep timestamps must increase from the header start time.")
        result.append(parsed)
        previous = parsed
        current_date = parsed.date()
    return np.asarray(result, dtype="datetime64[us]")


def load_comparison(movement_file, sleep_file, sensor_id=None):
    """Load the parsers' arrays and retain movement within the sleep timeline.

    No clock shift, resampling, or averaging is applied to the XYZ samples.
    Each sleep row labels the 30-second interval starting at its timestamp.
    """
    if sensor_id is None:
        sensors = available_sensors(movement_file)
        if not sensors:
            raise ValueError("No accelerometer sensors found in the movement file.")
        if len(sensors) != 1:
            raise ValueError("Select a sensor when the movement file has multiple sensors.")
        sensor_id = sensors[0]

    sleep_times, sleep_stages, recording_start = parse_sleep_profile(sleep_file)
    sleep_times = date_sleep_times(sleep_times, recording_start)
    
    if len(sleep_times) != len(sleep_stages):
        raise ValueError("Each sleep timestamp must have one stage label.")
    if np.any(np.diff(sleep_times) < np.timedelta64(EPOCH_SECONDS, "s")):
        raise ValueError("Sleep epochs overlap; expected a 30-second sleep profile.")

    acceleration, _, movement_times = load_acceleration_data(movement_file, sensor_id)
    
    movement_times = np.asarray(movement_times, dtype="datetime64[us]")
    
    if acceleration.shape != (len(movement_times), 3):
        raise ValueError("Expected one XYZ acceleration row per movement timestamp.")
    if not len(movement_times) or np.any(np.isnat(movement_times)):
        raise ValueError("Movement timestamps are empty or contain missing times.")
    if np.any(np.diff(movement_times) < np.timedelta64(0, "us")):
        raise ValueError("Movement timestamps must be in chronological order.")

    cov_df = calculate_cov_df(acceleration, movement_times, keep_empty_epochs=True)
    skew_df = calculate_bowley_skew_df(acceleration, movement_times, keep_empty_epochs=True)
    # Match metric rows by timestamp; NaN preserves missing epochs in the plot.
    cov_df, skew_df = cov_df.align(skew_df, join="outer", axis=0)
    cov_df = cov_df.asfreq("30s")
    skew_df = skew_df.reindex(cov_df.index)
    cov = cov_df["cov"].to_numpy()
    skew = skew_df["bowley_skew"].to_numpy()
    epoch_times = cov_df.index.to_numpy()

    start = np.datetime64(recording_start, "us")
    end = sleep_times[-1] + np.timedelta64(EPOCH_SECONDS, "s")
    first, last = np.searchsorted(movement_times, [start, end])
    
    if first == last:
        raise ValueError(
            "These files have no overlapping timestamps. Check the recording date, "
            "file selections, and computer's local timezone."
        )
    
    magnitude = compute_acceleration_magnitude(
        acceleration[first:last], movement_times[first:last],
    )["acc_magnitude"].to_numpy()
    # Integrate once from the recording's beginning, never from the visible window.
    velocity = np.full((len(epoch_times), 3), np.nan)
    if len(movement_times) >= 2:
        velocity_df = calculate_velocity_stats_df(
            acceleration, movement_times.astype(datetime), keep_empty_epochs=True,
        )
        velocity = velocity_df.reindex(epoch_times)[["vx_mean", "vy_mean", "vz_mean"]].to_numpy()

    return ComparisonData(
        acceleration[first:last].copy(), cov.copy(), skew.copy(),
        movement_times[first:last].copy(), epoch_times.copy(),
        sleep_times, sleep_stages, recording_start, str(sensor_id),
        magnitude.copy(), velocity.copy(),
    )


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


@dataclass(frozen=True)
class DatasetFiles:
    name: str
    root: Path
    movement_files: tuple
    sleep_files: tuple


def discover_datasets(data_root, group):
    """Find patient folders in a single pass, keeping incomplete datasets visible."""
    group_root = Path(data_root) / group
    if not group_root.is_dir():
        return []
    datasets = []
    for patient in sorted(p for p in group_root.iterdir() if p.is_dir()):
        movement = []
        sleep = []
        for path in patient.rglob("*"):
            if not path.is_file():
                continue
            if path.suffix.casefold() == ".h5":
                movement.append(path)
            elif path.name.casefold() == "sleep profile.txt":
                sleep.append(path)
        datasets.append(
            DatasetFiles(
                patient.name,
                patient,
                tuple(sorted(movement)),
                tuple(sorted(sleep)),
            )
        )
    return datasets


# Bounded caches to avoid redundant HDF5 I/O without unbounded memory growth.
_SENSOR_CACHE: dict[tuple[Path, int], tuple[str, ...]] = {}
_SENSOR_CACHE_LOCK = Lock()
_COMPARISON_CACHE: OrderedDict[tuple, ComparisonData] = OrderedDict()
_COMPARISON_CACHE_LOCK = Lock()
_COMPARISON_CACHE_MAX = 4


def _file_signature(path):
    resolved = Path(path).resolve()
    return resolved, resolved.stat().st_mtime_ns


def cached_available_sensors(movement_file):
    """Read sensor names once per file version."""
    key = _file_signature(movement_file)
    with _SENSOR_CACHE_LOCK:
        cached = _SENSOR_CACHE.get(key)
    if cached is None:
        cached = tuple(available_sensors(movement_file))
        with _SENSOR_CACHE_LOCK:
            _SENSOR_CACHE[key] = cached
    return cached


def cached_load_comparison(movement_file, sleep_file, sensor, *, is_cancelled=None):
    """Load aligned data with a bounded cache invalidated by file changes."""
    cache_key = (*_file_signature(movement_file), *_file_signature(sleep_file), sensor)
    with _COMPARISON_CACHE_LOCK:
        data = _COMPARISON_CACHE.get(cache_key)
        if data is not None:
            _COMPARISON_CACHE.move_to_end(cache_key)
    if data is None:
        data = load_comparison(movement_file, sleep_file, sensor)
        if is_cancelled is None or not is_cancelled():
            with _COMPARISON_CACHE_LOCK:
                _COMPARISON_CACHE[cache_key] = data
                _COMPARISON_CACHE.move_to_end(cache_key)
                while len(_COMPARISON_CACHE) > _COMPARISON_CACHE_MAX:
                    _COMPARISON_CACHE.popitem(last=False)
    return data
