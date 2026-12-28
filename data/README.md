# Local recording data

**Never commit recording data to Git or upload it to GitHub, even in a private repository.** This applies to raw recordings, subsets, and exports derived from the recordings.

This folder holds local inputs for sleep and movement analysis.

- **Movement recordings (`.h5`)** contain sensor accelerometer samples and their timestamps. See the [movement data parser](../movement_data_parse/README.md) for the HDF5 layout.
- **Sleep profiles (`.csv` or `.txt`)** contain the recording start time, epoch timestamps, and sleep-stage labels. See the [sleep data parsers](../sleep_data_parse/README.md) for the expected format.

Git ignores everything in this folder except this README. Before committing, run `git diff --cached --name-only` and check that no recording data is staged.
