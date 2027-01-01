# Cohort Analysis

This PySide6 desktop app compares accelerometer-derived movement metrics between the high-risk (HR) and low-risk (LR) cohorts and compares Wake with Sleep within each cohort.

## Run the app

From the repository root, with your Python environment active:

```bash
python -m pip install -r requirements.txt
python -m visuals.main_ui
```

In VS Code, you can also open `visuals/main_ui.py` and click **Run Python File** with the project environment selected.

## Organize recordings

Put each patient under `data/HR/` or `data/LR/`. Name each patient folder `DATASET - <group> - <patient ID> - <date>` and include exactly one `.h5` movement file and one `Sleep profile.txt`. Those files may be nested inside the patient folder. See the [local data guidelines](../../data/README.md) and the [sleep profile parser status](../../sleep_data_parse/README.md#current-status).

## Review and export results

1. Set **Workers** to choose how many processes the analysis can use.
2. Click **Run Cohort Analysis** and wait for the results.
3. Use **Between Cohorts (HR vs LR)** to view group means or Spearman correlations. Use **Within Cohorts (Wake vs Sleep)** to see the four measures for High Risk and Low Risk in separate figures. The dots, means, and SEM in each subplot use the participants with measurements in both states for that measure. Use **Whole Recording (Sleep + Awake)** for whole-recording CoV and skewness.
4. Click **View Results** to open the numerical tables in a separate window or **Export results.txt** to save them locally.

## Code layout

| File | Responsibility |
| --- | --- |
| [`../main_ui.py`](../main_ui.py) | Launches the app and coordinates shutdown. |
| [`ui.py`](ui.py) | Defines the cohort panel, controls, tables, and export. |
| [`plot.py`](plot.py) | Provides the Matplotlib canvas and cohort plot renderers. |
| [`worker.py`](worker.py) | Runs cohort analysis off the GUI thread and reports progress, results, or errors. |

Recording processing and cohort statistics live in [`visuals/analysis/`](../analysis/README.md).
