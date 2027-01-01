from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from pingouin import bayesfactor_ttest
from scipy.stats import f, sem, spearmanr, t, ttest_ind, ttest_rel

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from movement_data_parse.h5_parser import load_acceleration_data
from movement_metrics.acceleration_magnitude import (
    compute_acceleration_magnitude,
    compute_epoch_features,
)
from movement_metrics.bowley_skew import calculate_bowley_skew_df
from movement_metrics.cov import calculate_cov_df
from movement_metrics.velocity import calculate_velocity_stats_df
from sleep_data_parse.txt_parser import parse_sleep_profile
from visuals.analysis.sleep_vs_awake import available_sensors, date_sleep_times

DATA_ROOT = Path(__file__).resolve().parents[2] / "data"
GROUPS = ("HR", "LR")
STATES = ("Awake", "Sleep")
METRICS = ("cov", "skew", "mag", "vel")
METRIC_COLUMNS = [f"{metric}_{state.lower()}" for metric in METRICS for state in STATES]


WHOLE_RECORDING_COLUMNS = ["cov_overall", "skew_overall"]
SLEEP_LABELS = {"sleep", "nrem", "rem", "transitional", "n1", "n2", "n3"}
AWAKE_LABELS = {"awake", "wake", "movement"}
EXCLUDED_LABELS = {"a", "artifact"}


@dataclass
class PatientFiles:
    patient_id: str
    group: str
    movement_file: Path
    sleep_file: Path


@dataclass
class PatientResults:
    patient_id: str
    group: str
    cov_awake: float
    cov_sleep: float
    skew_awake: float
    skew_sleep: float
    mag_awake: float
    mag_sleep: float
    vel_awake: float
    vel_sleep: float
    cov_overall: float = np.nan
    skew_overall: float = np.nan


def umbrella_stage(label):
    value = str(label).strip().casefold()
    if value in SLEEP_LABELS:
        return "Sleep"
    if value in AWAKE_LABELS:
        return "Awake"
    if value in EXCLUDED_LABELS:
        return "Excluded"
    raise ValueError(f"Label not found: {value}")


def extract_patient_id(folder_name, group):
    parts = folder_name.split(" - ")
    if len(parts) != 2 or parts[0] != "DATASET" or not parts[1].strip():
        raise ValueError(f"Unrecognized patient folder name: {folder_name}")
    return group + parts[1].strip()


def discover_patients(data_root):
    """Find patient recordings directly, reporting missing or ambiguous files."""
    patients = []
    for group in GROUPS:
        group_root = Path(data_root) / group
        if not group_root.is_dir():
            raise ValueError(f"Missing group directory: {group_root}")
        for patient in sorted(path for path in group_root.iterdir() if path.is_dir()):
            files = sorted(
                path.resolve() for path in patient.rglob("*") if path.is_file()
            )
            movement = [path for path in files if path.suffix.casefold() == ".h5"]
            
            sleep = [
                path for path in files
                if path.stem.casefold().replace("_", " ").startswith("sleep profile")
                and path.suffix.casefold() == ".txt"
            ]
            
            if len(movement) != 1 or len(sleep) != 1:
                raise ValueError(
                    f"{patient}: expected exactly one H5 file and one Sleep profile.txt; "
                    f"found {len(movement)} H5 files and {len(sleep)} sleep profiles."
                )
            patient_id = extract_patient_id(patient.name, group)
            patients.append(PatientFiles(patient_id, group, movement[0], sleep[0]))
    return patients


def stage_sleep(patient):
    times, stages, start = parse_sleep_profile(patient.sleep_file)
    states = [umbrella_stage(stage) for stage in stages]
    stamps = date_sleep_times(times, start)
    return stamps, states


def calculate_whole_recording_metrics(aligned: pd.DataFrame) -> pd.Series:
    """Mean 30-second CoV/skew across Sleep and Awake epochs for one sensor.

    Pool the eligible epochs before averaging, so unequal state durations are
    respected. Artifacts, unaligned epochs and nonfinite metric values do not
    contribute. These are means of epoch metrics, not metrics recomputed from
    a concatenated raw signal.
    """
    eligible = aligned.loc[
        aligned["states"].isin(STATES), ["cov", "bowley_skew"]
    ].replace([np.inf, -np.inf], np.nan)
    return eligible.mean().rename(
        index={"cov": "cov_overall", "bowley_skew": "skew_overall"}
    )


def analyze_patient(patient):
    timestamps, sleep_states = stage_sleep(patient)
    sleep_df = pd.DataFrame({"states": sleep_states}, index=timestamps)
    sensors = available_sensors(patient.movement_file)

    sensor_summaries = []
    whole_recording_summaries = []
    for sensor in sensors:
        acc_data, _, time_dt = load_acceleration_data(patient.movement_file, sensor)
        cov_df = calculate_cov_df(acc_data, time_dt, keep_empty_epochs=True)
        skew_df = calculate_bowley_skew_df(acc_data, time_dt, keep_empty_epochs=True)
        mag_df = compute_epoch_features(
            compute_acceleration_magnitude(acc_data, time_dt)
        )
        vel_df = calculate_velocity_stats_df(acc_data, time_dt, keep_empty_epochs=True)
        metrics = pd.concat([cov_df, skew_df, mag_df, vel_df], axis=1)
        aligned = metrics.join(sleep_df, how="inner")
        if aligned.empty:
            raise ValueError(
                f"{patient.patient_id}, sensor {sensor}: no matching sleep and movement timestamps."
            )
        sensor_means = aligned.groupby("states")[
            ["cov", "bowley_skew", "mean", "vel_mag_mean"]
        ].mean()
        sensor_summaries.append(sensor_means.reindex(STATES))
        whole_recording_summaries.append(calculate_whole_recording_metrics(aligned))

    patient_means = pd.concat(sensor_summaries).groupby(level=0).mean()
    # Match the existing cohort analysis: sensors have equal weight per patient.
    whole_recording_means = pd.DataFrame(whole_recording_summaries).mean()

    return PatientResults(
        patient_id=patient.patient_id,
        group=patient.group,
        cov_awake=patient_means.loc["Awake", "cov"],
        cov_sleep=patient_means.loc["Sleep", "cov"],
        skew_awake=patient_means.loc["Awake", "bowley_skew"],
        skew_sleep=patient_means.loc["Sleep", "bowley_skew"],
        mag_awake=patient_means.loc["Awake", "mean"],
        mag_sleep=patient_means.loc["Sleep", "mean"],
        vel_awake=patient_means.loc["Awake", "vel_mag_mean"],
        vel_sleep=patient_means.loc["Sleep", "vel_mag_mean"],
        cov_overall=float(whole_recording_means["cov_overall"]),
        skew_overall=float(whole_recording_means["skew_overall"]),
    )


def whole_recording_analysis(results, group: str | None = None) -> pd.DataFrame:
    """Summarize combined Sleep/Awake CoV and skew for HR, LR, or both.

    Each patient's whole-recording value has equal weight within its group.
    SEM and 95% t confidence intervals describe variation between patients;
    they are undefined when fewer than two valid patients are available.
    Each metric also has a two-sided HR-versus-LR Welch t-test using the
    patient values. Its statistic is signed HR minus LR and repeated on both
    group rows. The group argument filters the summary rows only; the test
    uses both groups in results. At least two valid patients per group are
    required, and tests with zero variance in both groups are undefined.
    """
    if group is not None and group not in GROUPS:
        raise ValueError(f"Unknown group: {group}. Select HR or LR.")
    frame = (
        results.copy() if isinstance(results, pd.DataFrame)
        else pd.DataFrame([asdict(result) for result in results])
    )
    required = ["group", *WHOLE_RECORDING_COLUMNS]
    if frame.empty:
        frame = frame.reindex(columns=required)
    elif any(column not in frame for column in required):
        raise ValueError("Whole-recording metrics are missing. Rerun patient analysis.")

    samples = {}
    tests = {}
    for column in WHOLE_RECORDING_COLUMNS:
        samples[column] = {}
        for selected_group in GROUPS:
            values = frame.loc[frame["group"].eq(selected_group), column].to_numpy(dtype=float)
            samples[column][selected_group] = values[np.isfinite(values)]
        hr = samples[column]["HR"]
        lr = samples[column]["LR"]
        test = {
            "comparison": "HR vs LR",
            "t_welch": np.nan,
            "df": np.nan,
            "p_value": np.nan,
            "test_status": "insufficient_patients",
        }
        if len(hr) >= 2 and len(lr) >= 2:
            if np.unique(hr).size == 1 and np.unique(lr).size == 1:
                test["test_status"] = "zero_variance_both_groups"
            else:
                result = ttest_ind(hr, lr, equal_var=False)
                statistic, p_value = result

                test.update({
                    "t_welch": float(statistic),
                    "df": float(getattr(result, "df")),
                    "p_value": float(p_value),
                    "test_status": "ok",
                })
        tests[column] = test

    rows = []
    for selected_group in (GROUPS if group is None else (group,)):
        for metric, column in zip(("cov", "skew"), WHOLE_RECORDING_COLUMNS):
            values = samples[column][selected_group]
            n = len(values)
            mean = float(values.mean()) if n else np.nan
            se = float(sem(values, ddof=1)) if n >= 2 else np.nan
            margin = float(t.ppf(0.975, df=n - 1) * se) if n >= 2 else np.nan
            rows.append({
                "group": selected_group,
                "metric": metric,
                "n_patients": n,
                "mean": mean,
                "sem": se,
                "ci_lower": mean - margin,
                "ci_upper": mean + margin,
                **tests[column],
            })
    return pd.DataFrame(rows)


def participant_state_values(results, group, metric):
    """Return finite Wake and Sleep values aligned by patient ID within a cohort.

    Batch results use the patient ID as the index. DataFrames with an explicit
    patient_id column are also supported. For repeated IDs, merge complementary
    values and treat conflicting values in the same state as missing.
    """
    columns = [f"{metric}_{state.lower()}" for state in STATES]
    if results.empty:
        return pd.DataFrame(columns=columns, dtype=float)
    patients = results.loc[results["group"].eq(group)]
    if "patient_id" in patients:
        patients = patients.set_index("patient_id")
    values = (
        patients.loc[patients.index.notna()].reindex(columns=columns)
        .astype(float).replace([np.inf, -np.inf], np.nan)
    )
    if not values.index.is_unique:
        by_patient = values.groupby(level=0, sort=False)
        values = by_patient.first().where(by_patient.nunique() <= 1)
    return values


def uncertainty_analysis(results):
    """
    Calculate group summaries (mean, SEM, 95% CI), Welch's t-test and pooled
    Bayes factor between HR and LR groups, within-group paired Awake-Sleep
    t-tests and Bayes factors, and Awake-Sleep Spearman rank correlations.
    """
    if isinstance(results, pd.DataFrame):
        group_df = results.copy()
    else:
        group_df = pd.DataFrame([asdict(result) for result in results])

    if group_df.empty and "group" not in group_df:
        group_df["group"] = pd.Series(dtype=str)
    columns = [
        f"{metric}_{state}" for metric in METRICS for state in ("sleep", "awake")
    ]
    group_df[columns] = (
        group_df.reindex(columns=columns).astype(float).replace([np.inf, -np.inf], np.nan)
    )

    summaries = []
    comparisons = []
    correlations = []
    within_group = []

    for column in columns:
        samples = {}

        for group in GROUPS:
            values = (
                group_df.loc[group_df["group"].eq(group), column].dropna().to_numpy()
            )
            samples[group] = values

            n = len(values)
            mean = float(values.mean()) if n else np.nan
            se = float(sem(values, ddof=1)) if n >= 2 else np.nan
            margin = float(t.ppf(0.975, df=n - 1) * se) if n >= 2 else np.nan

            summaries.append(
                {
                    "metric_state": column,
                    "group": group,
                    "n": n,
                    "mean": mean,
                    "sem": se,
                    "ci_lower": mean - margin,
                    "ci_upper": mean + margin,
                }
            )

        hr = samples["HR"]
        lr = samples["LR"]

        row = {
            "metric_state": column,
            "n_hr": len(hr),
            "n_lr": len(lr),
            "difference_hr_minus_lr": (
                float(hr.mean() - lr.mean()) if len(hr) and len(lr) else np.nan
            ),
            **dict.fromkeys(
                ["t_welch", "df", "p_value", "ci_lower", "ci_upper", "bf10_pooled"],
                np.nan,
            ),
            "status": "insufficient_patients",
        }

        if len(hr) >= 2 and len(lr) >= 2:
            if np.unique(hr).size == 1 and np.unique(lr).size == 1:
                row["status"] = "zero_variance_both_groups"
            else:
                welch = ttest_ind(hr, lr, equal_var=False)
                welch_statistic, welch_pvalue = welch

                ci = welch.confidence_interval(confidence_level=0.95)

                # Separate pooled-variance model for Bayes factor.
                pooled_statistic, _ = ttest_ind(hr, lr, equal_var=True)
                bf10 = (
                    float(
                        bayesfactor_ttest(
                            float(pooled_statistic),
                            nx=len(hr),
                            ny=len(lr),
                            paired=False,
                        )
                    )
                    if np.isfinite(pooled_statistic)
                    else np.nan
                )

                row.update(
                    {
                        "t_welch": float(welch_statistic),
                        # SciPy's result exposes df dynamically; some stubs omit it.
                        "df": float(getattr(welch, "df")),
                        "p_value": float(welch_pvalue),
                        "ci_lower": float(ci.low),
                        "ci_upper": float(ci.high),
                        "bf10_pooled": bf10,
                        "status": "ok",
                    }
                )

        comparisons.append(row)

    for group in GROUPS:
        for metric in METRICS:
            awake, sleep = f"{metric}_awake", f"{metric}_sleep"
            values = participant_state_values(group_df, group, metric)
            paired = values.dropna()
            diff = paired[awake] - paired[sleep]
            n_pairs = len(paired)
            means = paired.mean()
            errors = sem(paired, axis=0, ddof=1) if n_pairs >= 2 else (np.nan, np.nan)

            row = {
                "group": group,
                "metric": metric,
                "n_pairs": n_pairs,
                "mean_diff_awake_minus_sleep": (
                    float(diff.mean()) if n_pairs else np.nan
                ),
                "sem_diff": float(sem(diff, ddof=1)) if n_pairs >= 2 else np.nan,
                **dict.fromkeys(
                    [
                        "t_paired",
                        "df",
                        "p_value",
                        "ci_lower",
                        "ci_upper",
                        "bf10_paired",
                    ],
                    np.nan,
                ),
                "status": "insufficient_patients",
                "wake_mean": float(means[awake]),
                "wake_sem": float(errors[0]),
                "sleep_mean": float(means[sleep]),
                "sleep_sem": float(errors[1]),
                "n_wake_only": int(values[awake].count()) - n_pairs,
                "n_sleep_only": int(values[sleep].count()) - n_pairs,
            }

            if n_pairs >= 2:
                if np.unique(diff).size == 1:
                    row["status"] = "zero_variance_differences"
                else:
                    res = ttest_rel(paired[awake], paired[sleep])
                    paired_statistic, paired_pvalue = res
                    ci = res.confidence_interval(confidence_level=0.95)
                    bf10 = (
                        float(
                            bayesfactor_ttest(
                                float(paired_statistic),
                                nx=n_pairs,
                                paired=True,
                            )
                        )
                        if np.isfinite(paired_statistic)
                        else np.nan
                    )

                    row.update(
                        {
                            "t_paired": float(paired_statistic),
                            "df": float(getattr(res, "df")),
                            "p_value": float(paired_pvalue),
                            "ci_lower": float(ci.low),
                            "ci_upper": float(ci.high),
                            "bf10_paired": bf10,
                            "status": "ok",
                        }
                    )

            within_group.append(row)

            rho = np.nan
            p_value = np.nan
            if (
                len(paired) >= 3
                and paired[awake].nunique() > 1
                and paired[sleep].nunique() > 1
            ):
                correlation_result = spearmanr(paired[awake], paired[sleep])
                correlation, correlation_pvalue = correlation_result

                rho = float(correlation)
                p_value = float(correlation_pvalue)

            correlations.append(
                {
                    "group": group,
                    "metric": metric,
                    "n_pairs": len(paired),
                    "spearman_rho": rho,
                    "p_value": p_value,
                }
            )

    return (
        pd.DataFrame(summaries),
        pd.DataFrame(comparisons),
        pd.DataFrame(within_group),
        pd.DataFrame(correlations),
    )


def mean_confidence_ellipse(pairs, confidence=0.95):
    """Return center, full axis lengths and angle for a joint mean region.

    Uses the finite-sample Hotelling T-squared region for independent,
    bivariate-normal patient pairs: S * 2(n-1)F(2,n-2) / (n(n-2)).
    This describes uncertainty in the mean, rather than patient dispersion.
    At least three finite pairs and full-rank covariance are required.
    Reference: https://online.stat.psu.edu/stat505/Lesson07
    """
    if not 0 < confidence < 1:
        raise ValueError("Confidence must be between zero and one.")
    pairs = np.asarray(pairs, dtype=float).reshape(-1, 2)
    pairs = pairs[np.isfinite(pairs).all(axis=1)]
    n = len(pairs)
    if n < 3:
        return None
    covariance = np.cov(pairs, rowvar=False, ddof=1)
    if not np.isfinite(covariance).all() or np.linalg.matrix_rank(covariance) < 2:
        return None
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    if eigenvalues[0] <= 0:
        return None
    scale = 2 * (n - 1) * f.ppf(confidence, 2, n - 2) / (n * (n - 2))
    lengths = 2 * np.sqrt(eigenvalues[::-1] * scale)
    major_axis = eigenvectors[:, -1]
    angle = np.degrees(np.arctan2(major_axis[1], major_axis[0]))
    return pairs.mean(axis=0), lengths, float(angle)


def mean_confidence_interval(values, confidence=0.95):
    """Return column means and marginal t confidence-interval half-widths.

    Accept a 1-D sample or an (n, columns) matrix of prepared samples.
    Margins are undefined (NaN) for fewer than two observations.
    """
    if not 0 < confidence < 1:
        raise ValueError("Confidence must be between zero and one.")
    values = np.asarray(values, dtype=float)
    n = len(values)
    if not n:
        empty = np.full(values.shape[1:], np.nan)
        return empty.copy(), empty
    center = values.mean(axis=0)
    margin = (
        t.ppf((1 + confidence) / 2, n - 1) * values.std(axis=0, ddof=1) / np.sqrt(n)
        if n >= 2 else np.full(values.shape[1:], np.nan)
    )
    return center, margin


def analyze_cohort(data_root=DATA_ROOT, max_workers=None, *, progress=None, is_cancelled=None):
    """Return patient data, summaries, comparisons, paired tests and correlations.

    Optional callbacks report (done, total, message) and request cancellation.
    Returns None when cancelled. No GUI framework is needed to run analysis.
    """
    progress = progress if progress is not None else lambda *_: None
    is_cancelled = is_cancelled if is_cancelled is not None else lambda: False
    patients = discover_patients(data_root)
    total = len(patients)
    if total == 0:
        raise ValueError(f"No patients found in {data_root}")

    progress(
        0, total, f"Discovered {total} patients. Starting analysis…"
    )
    rows = {}
    worker_count = min(
        max_workers or (os.cpu_count() or 1),
        total,
    )

    if worker_count == 1:
        for done, patient in enumerate(patients, start=1):
            if is_cancelled():
                return
            result_row = asdict(analyze_patient(patient))
            pid = result_row.pop("patient_id")
            rows[pid] = result_row
            progress(
                done,
                total,
                f"Analyzed {result_row['group']}: {pid} ({done}/{total})",
            )
    else:
        pool = ProcessPoolExecutor(max_workers=worker_count)
        cancelled = False
        try:
            futures = {
                pool.submit(analyze_patient, patient): patient.patient_id
                for patient in patients
            }
            done = 0
            for future in as_completed(futures):
                if is_cancelled():
                    cancelled = True
                    return
                result_row = asdict(future.result())
                pid = result_row.pop("patient_id")
                rows[pid] = result_row
                done += 1
                progress(
                    done,
                    total,
                    f"Finished {result_row['group']}: {pid} ({done}/{total})",
                )
        finally:
            pool.shutdown(wait=not cancelled, cancel_futures=cancelled)

    if is_cancelled():
        return

    results_df = pd.DataFrame.from_dict(rows, orient="index").reindex(
        index=[patient.patient_id for patient in patients],
        columns=["group"] + METRIC_COLUMNS + WHOLE_RECORDING_COLUMNS,
    )
    summaries, comparisons, within_group, correlations = uncertainty_analysis(
        results_df
    )
    if not is_cancelled():
        return results_df, summaries, comparisons, within_group, correlations
