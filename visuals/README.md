# Sleep and movement visualization

The PySide6 desktop app compares accelerometer-derived movement metrics between the high-risk (HR) and low-risk (LR) cohorts during awake and sleep periods. It displays group comparisons, whole-recording statistics, and confidence ellipses, and can export result tables as a text report.

## Launch

From the repository root, with your Python environment active:

```bash
python -m pip install -r requirements.txt
python -m visuals.main_ui
```

See the [cohort app guide](group_analysis/README.md) for the expected recording layout, VS Code launch instructions, and how to review and export results. The [analysis documentation](analysis/README.md) describes the underlying data processing and statistics.
