import h5py
import numpy as np
import datetime

def load_acceleration_data(filename, targetID):
    with h5py.File(filename, 'r') as f:
        
        sensors = f["Sensors"]
        
        if not isinstance(sensors, h5py.Group):
            raise TypeError("Expected Sensors to be an HDF5 group.")

        if targetID not in sensors:
            raise KeyError(
                f"Sensor ID {targetID} not found in the HDF5 file. "
                f"Available Sensor IDs: {list(sensors.keys())}"
            )

        sensor = sensors[targetID]
        
        if not isinstance(sensor, h5py.Group):
            raise TypeError(f"Expected Sensor {targetID} to be an HDF5 group.")

        if "Accelerometer" not in sensor:
            raise KeyError(f"Missing Accelerometer data for Sensor {targetID}")

        if "Time" not in sensor:
            raise KeyError(f"Missing Time data for Sensor {targetID}")

        accelerometer = sensor["Accelerometer"]
        if not isinstance(accelerometer, h5py.Dataset):
            raise TypeError(f"Expected Accelerometer for Sensor {targetID} to be an HDF5 dataset.")

        timestamps = sensor["Time"]
        if not isinstance(timestamps, h5py.Dataset):
            raise TypeError(f"Expected Time for Sensor {targetID} to be an HDF5 dataset.")

        raw_acc_data = np.array(accelerometer[:], dtype=np.float64)
        acc_data = raw_acc_data - np.mean(raw_acc_data, axis = 0)
        raw_time_data = np.array(timestamps[:], dtype=np.float64)

        time_dt = np.array([datetime.datetime.fromtimestamp(t * 1e-6) for t in raw_time_data])

        # time_12h = np.array([dt.strftime("%I:%M:%S:%f:")[:-3] + dt.strftime(" %p") for dt in time_seconds])

    return raw_acc_data, raw_time_data, time_dt


