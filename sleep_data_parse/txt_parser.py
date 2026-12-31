from datetime import datetime
import numpy as np

# Timestamp format for sleep profile rows, such as 10:42:00,000.
time_formats = (
    "%H:%M:%S,%f",
)

def parse_sleep_profile(sleep_file):
    sleep_stages = []
    timestamps = []
    recording_start = None

    with open(sleep_file, "r") as file:
        for line in file:
            line = line.strip()

            if line.startswith("Start Time:"):
                start_str = line.split(":", 1)[1].strip()

                recording_start = datetime.strptime(start_str, "%m/%d/%Y %I:%M:%S %p")
                continue

            if not line or ";" not in line:
                continue

            time_str, stage = [part.strip() for part in line.split(";")[:2]]

            for time_format in time_formats:
                try:
                    time_obj = datetime.strptime(time_str, time_format)
                    break
                except ValueError:
                    continue
            else:
                continue

            timestamps.append(time_obj)
            sleep_stages.append(stage)

        if not timestamps:
            raise ValueError("No valid timestamps found in sleep profile. ")

        if recording_start is None:
            raise ValueError(" No Start Time found in sleep profile. ")

        timestamps_dt = np.array(timestamps, dtype="datetime64[us]")
        sleep_stages_dt = np.array(sleep_stages, dtype=str)

        return timestamps_dt, sleep_stages_dt, recording_start
