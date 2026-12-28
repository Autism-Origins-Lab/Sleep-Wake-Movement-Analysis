import numpy as np
import pandas as pd

def compute_acceleration_magnitude(acc_data, time_dt):
    acc_magnitude = np.linalg.norm(acc_data, axis=1)

    df = pd.DataFrame({"timestamps": time_dt, "acc_magnitude": acc_magnitude}).set_index("timestamps")

    return df

def compute_epoch_features(df):
    epoch_features = df["acc_magnitude"].resample("30s").agg(
        mean="mean",
        std="std",
        min="min",
        max="max"
    )

    return epoch_features