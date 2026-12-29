import numpy as np
import pandas as pd


def _velocity_samples(acc_data, time_dt):
    time_sec = np.array([(dt - time_dt[0]).total_seconds() for dt in time_dt], dtype=np.float64)

    delta_t = np.gradient(time_sec)

    velocity = np.cumsum(acc_data * delta_t[:, None], axis=0)

    return pd.DataFrame({
        "timestamp": time_dt,
        "vx": velocity[:, 0],
        "vy": velocity[:, 1],
        "vz": velocity[:, 2],
        "vel_mag": np.linalg.norm(velocity, axis=1)
    }).set_index("timestamp")


def calculate_velocity_df(acc_data, time_dt, *, keep_empty_epochs=False):
    df = _velocity_samples(acc_data, time_dt)
    epoch_features = df["vel_mag"].resample("30s").agg(["mean", "std", "min", "max"]).dropna()

    if epoch_features.empty:
        raise ValueError("No valid epoch features found.")

    return epoch_features


def calculate_velocity_stats_df(acc_data, time_dt, *, keep_empty_epochs=False):
    """Return 30-second means for each velocity axis and the magnitude."""
    samples = _velocity_samples(acc_data, time_dt)
    epoch_means = samples.resample("30s").mean().add_suffix("_mean")
    if not keep_empty_epochs:
        epoch_means = epoch_means.dropna(how="all")
    return epoch_means
