import numpy as np
import pandas as pd

def calculate_velocity_df(acc_data, time_dt, *, keep_empty_epochs=False):
    time_sec =  np.array([(dt - time_dt[0]).total_seconds() for dt in time_dt], dtype=np.float64)

    delta_t = np.gradient(time_sec)

    velocity = np.cumsum(acc_data*  delta_t[:, None], axis=0)

    df = pd.DataFrame({
        "timestamp": time_dt,
        "vx": velocity[:, 0],
        "vy": velocity[:, 1],
        "vz": velocity[:, 2],
        "vel_mag": np.linalg.norm(velocity, axis=1)
    }).set_index("timestamp")

    epoch_features = df["vel_mag"].resample("30s").agg(["mean", "std", "min", "max"]).dropna()

    if epoch_features.empty:
        raise ValueError("No valid epoch features found.")

    return epoch_features