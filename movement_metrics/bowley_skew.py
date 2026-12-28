import pandas as pd
import numpy as np

def bowley_skew(x):
    if len(x) < 4:
        return np.nan

    q1 = np.percentile(x, 25)
    q2 = np.percentile(x, 50)
    q3 = np.percentile(x, 75)

    denominator = q3 - q1

    if denominator == 0:
        return np.nan

    return (q3 + q1 - 2*q2) / denominator

def calculate_bowley_skew_df(acc_data, time_dt, *, keep_empty_epochs=False):

    acc_magnitude = np.linalg.norm(acc_data, axis=1)

    df = pd.DataFrame({"timestamps": time_dt, "acc_magnitude": acc_magnitude}).set_index("timestamps")

    bowley_skew_df = (df["acc_magnitude"].resample("30s").apply(bowley_skew).to_frame(name="bowley_skew"))

    if bowley_skew_df.empty:
        raise ValueError("No data available to calculate Bowley Skewness.")

    return bowley_skew_df