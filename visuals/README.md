# Sleep and movement visualization

[`main_ui.py`](main_ui.py) is a PySide6 desktop app for comparing accelerometer recordings and sleep stages between the high-risk (HR) and low-risk (LR) cohorts. It uses Matplotlib for plotting and the [analysis modules](analysis/README.md) to prepare the data.

## Launch

From the repository root, with your Python environment active, install the dependencies and launch the app.

```bash
python -m pip install -r requirements.txt
python -m visuals.main_ui
```

## Organize local recordings

The app looks under the repository's `data/` directory. Put each patient in a folder under `HR/` or `LR/`. For cohort analysis, patient folders use the `DATASET - <group> - <patient ID> - <date>` naming pattern and must each contain exactly one `.h5` movement file and one `Sleep profile.txt`. Files can be nested inside the patient folder.

```text
data/
├── HR/
│   └── DATASET - HR - 000001 - 1-15-2026/
│       ├── recording.h5
│       └── Sleep profile.txt
└── LR/
    └── DATASET - LR - 000002 - 1-15-2026/
        ├── recording.h5
        └── Sleep profile.txt
```

Keep recordings and derived reports local. See the [local data guidelines](../data/README.md).

## Use the app

- **Recording Comparison** shows one HR recording and one LR recording side by side. Select the dataset, movement file, sleep profile, and sensor for each panel, then click **Load recording**. Each panel plots a hypnogram alongside the selected movement metric. Choose raw XYZ acceleration, acceleration magnitude, estimated velocity, robust coefficient of variation (CoV), or Bowley–Galton skewness. View the entire recording or step through 30-second epochs.
- **Cohort Analysis (HR vs LR)** runs the analysis across patient folders. Set **Workers**, then click **Run HR vs LR Analysis**. Review the state comparisons, whole-recording CoV and skewness, and Awake/Sleep confidence ellipses in the plot tabs. Click **Export results.txt** to save the result tables as a local text report.

## Current limitation

The app can launch, but loading recordings and running cohort analysis currently depend on a text sleep-profile parser that cannot yet parse timestamp rows. See the [sleep parser status](../sleep_data_parse/README.md#current-status).
