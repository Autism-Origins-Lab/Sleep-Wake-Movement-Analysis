# Movement data parsing

[`h5_parser.py`](h5_parser.py) provides `load_acceleration_data(filename, targetID)` for reading accelerometer samples and timestamps for one sensor from an HDF5 file. It depends on h5py and NumPy.

## Expected HDF5 layout

The table shows the datasets the loader reads for sensor ID `12345`.

| Dataset | Contents |
| --- | --- |
| `/Sensors/12345/Accelerometer` | Acceleration samples, with one row per sample and one column per axis |
| `/Sensors/12345/Time` | One Unix timestamp in microseconds per sample |

The current implementation checks for the sensor ID at the HDF5 root before reading under `/Sensors`. A file with the sensor only at `/Sensors/12345` therefore raises `KeyError`, even when both datasets exist. The loader also raises `KeyError` if either required dataset is missing.

## Return values

| Value | Description |
| --- | --- |
| `raw_acc_data` | Raw acceleration samples as a NumPy `float64` array, in the source units. The loader computes a mean-centered array internally and returns the raw samples. |
| `raw_time_data` | Raw Unix timestamps as a NumPy `float64` array, in microseconds. |
| `time_dt` | NumPy array of timezone-naive Python `datetime` objects in the system's local timezone. |

## Usage

Install h5py and NumPy, then run this example from the repository root with an HDF5 file that meets the layout and root sensor-ID check above.

```python
from movement_data_parse.h5_parser import load_acceleration_data

raw_acc_data, raw_time_data, time_dt = load_acceleration_data(
    "data/recording.h5", "12345"
)
```

Pass `raw_acc_data` and `time_dt` to the [movement metrics](../movement_metrics/README.md) module to calculate Bowley skewness by epoch.
