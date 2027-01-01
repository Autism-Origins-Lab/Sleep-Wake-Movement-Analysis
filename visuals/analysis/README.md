# Recording and cohort analysis

These modules prepare movement and sleep data for the [desktop app](../README.md). They can also be imported from Python without starting a Qt application.

## Recording comparison

[`sleep_vs_awake.py`](sleep_vs_awake.py) prepares a single recording for display.

- `available_sensors(movement_file)` lists sensor groups under `/Sensors` with both `Accelerometer` and `Time` entries.
- `load_comparison(movement_file, sleep_file, sensor_id=None)` returns a `ComparisonData` object with raw XYZ samples, acceleration magnitude, sleep stages, and 30-second CoV, skewness, and mean XYZ velocity. Supply a sensor ID when the recording contains multiple eligible sensors.
- `date_sleep_times(timestamps, recording_start)` attaches the header date to time-only sleep rows and handles overnight recordings that cross midnight.

Each sleep row labels the 30-second interval beginning at its timestamp. The recording view clips the raw movement samples to the sleep timeline and keeps their original sampling times. The HDF5 loader converts Unix timestamps to local time, so the sleep profile needs to use the same local clock.

## Cohort analysis

[`uncertainty.py`](uncertainty.py) discovers patient recordings under `data/HR/` and `data/LR/`. See the [folder layout](../README.md#organize-local-recordings) for file and directory requirements.

For each sensor, the analysis matches 30-second movement epochs to sleep stages by equal timestamps. Wake and movement labels count as Awake. REM, NREM, transitional, and other recognized sleep stages count as Sleep. Artifact epochs are excluded. The analysis averages each metric by state for each sensor, then gives each sensor equal weight in the patient average. Whole-recording CoV and skewness average the eligible Awake and Sleep epochs together for each sensor before averaging across sensors.

Call `analyze_cohort(data_root, max_workers=None)` from the repository root. It returns five pandas DataFrames in this order.

| DataFrame | Contents |
| --- | --- |
| `results_df` | One row per patient with Awake and Sleep metrics and whole-recording CoV and skewness. |
| `summaries` | Cohort counts, means, standard errors, and 95% confidence intervals by metric and state. |
| `comparisons` | HR minus LR differences, Welch's t-tests, and pooled-variance Bayes factors. |
| `within_group` | Paired Wake minus Sleep comparisons, state means and SEM, and counts of paired and single-state participants within each cohort. |
| `correlations` | Spearman correlations between paired Awake and Sleep values within each cohort. |

`whole_recording_analysis(results_df)` summarizes whole-recording CoV and skewness across cohorts. `mean_confidence_ellipse(pairs)` provides confidence ellipse parameters for paired Awake and Sleep means.

Within-cohort comparisons use complete, finite Wake and Sleep measurements matched by participant ID for each measure. They report two-sided paired t-tests and Pingouin's paired JZS BF10 with its default prior. The p-values are unadjusted. P-values and BF10 are undefined with fewer than two pairs or constant paired differences. State SEM uses the sample standard deviation divided by the square root of the number of complete pairs.

Once the [text sleep-profile parser](../../sleep_data_parse/README.md#current-status) supports the input files, run the analysis in a Python session from the repository root.

```python
from visuals.analysis.uncertainty import analyze_cohort

results, summaries, comparisons, within_group, correlations = analyze_cohort(
    "data", max_workers=1
)
print(summaries)
```
