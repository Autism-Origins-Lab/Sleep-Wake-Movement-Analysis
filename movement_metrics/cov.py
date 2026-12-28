import pandas as pd
import numpy as np

def Cov(x):
    if len(x) < 4:
        return np.nan

    q1 = np.percentile(x, 25)
    q2 = np.percentile(x, 50)
    q3 = np.percentile(x, 75)

    denominator = q2

    if denominator == 0:
        return np.nan

    return (q3-q1) / denominator

def calculate_cov_df(acc_data, time_dt, *, keep_empty_epochs=False):

    acc_magnitude = np.linalg.norm(acc_data, axis=1)

    df = pd.DataFrame({"timestamps": time_dt, "acc_magnitude": acc_magnitude}).set_index("timestamps")

    cov_df = (df["acc_magnitude"].resample("30s").apply(Cov).to_frame(name="cov"))

    if cov_df.empty:
        raise ValueError("No data available to calculate Coeffecient of Variation.")

    return cov_df