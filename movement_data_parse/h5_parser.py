import h5py
import numpy as np
import datetime

def load_acceleration_data(filename, targetID):
    with h5py.File(filename, 'r') as f:
        if targetID not in f:
            raise KeyError(
                f"Sensor ID {targetID} not found in the HDF5 file."
                f"Available Sensor IDs: {list(f['Sensors'].keys())}"
            )

        base_path = f"Sensors/{targetID}"

        if 'Accelerometer' not in f[base_path]:
            raise KeyError(f"Missing Accelerometer data for Sensor {targetID}")

        if 'Time' not in f[base_path]:
                raise KeyError(f"Missing Time data for Sensor {targetID}")

        raw_acc_data = np.array(f[f'{base_path}/Accelerometer'][:], dtype=np.float64)
        acc_data = raw_acc_data - np.mean(raw_acc_data, axis = 0)
        raw_time_data = np.array(f[f'{base_path}/Time'][:], dtype=np.float64)

        time_dt = np.array([datetime.datetime.fromtimestamp(t * 1e-6) for t in raw_time_data])

        # time_12h = np.array([dt.strftime("%I:%M:%S:%f:")[:-3] + dt.strftime(" %p") for dt in time_seconds])

    return raw_acc_data, raw_time_data, time_dt


