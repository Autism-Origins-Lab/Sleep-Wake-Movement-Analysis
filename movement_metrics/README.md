# Movement metrics

This directory contains functions for calculating movement metrics from acceleration samples. [`bowley_skew.py`](bowley_skew.py) implements Bowley skewness. `acceleration_magnitude.py`, `cov.py`, and `velocity.py` are empty placeholders.

## Bowley skewness

`bowley_skew(x)` calculates quartile-based skewness for a one-dimensional sequence using the following formula.

```text
(Q3 + Q1 - 2 × Q2) / (Q3 - Q1)
```

`Q1`, `Q2`, and `Q3` are the 25th, 50th, and 75th percentiles. The function returns `None` if there are fewer than four samples or the interquartile range is zero.

`calculate_bowley_skew_df(acc_data, time_dt)` takes a two-dimensional array with one acceleration sample per row and one axis per column, plus one datetime per sample. It computes the Euclidean magnitude of each row, groups the magnitudes into 30-second epochs, and returns a pandas DataFrame indexed by epoch start with one column, `bowley_skew`. Epochs with too few samples or a zero interquartile range have missing values. The function raises `ValueError` if the resampled DataFrame is empty. The optional `keep_empty_epochs` parameter currently has no effect.

## Usage

Install NumPy and pandas, then run this example from the repository root.

```python
import numpy as np
import pandas as pd

from movement_metrics.bowley_skew import calculate_bowley_skew_df

acc_data = np.array([[1, 0, 0], [2, 0, 0], [3, 0, 0], [6, 0, 0]])
time_dt = pd.date_range("2026-01-01", periods=len(acc_data), freq="1s")
epochs = calculate_bowley_skew_df(acc_data, time_dt)
print(epochs)
```

For acceleration samples and timestamps from an HDF5 file, see the [movement data parser](../movement_data_parse/README.md).
