# Local dummy recording data

**Never commit recording data to Git or upload it to GitHub, even in a private repository.** This applies to raw recordings, subsets, and exports derived from the recordings.

This folder contains dummy inputs for sleep and movement analysis. The example recordings and sleep profiles are grouped under `HR/` and `LR/`. The cohort app looks for inputs under the repository’s `data/` directory by default.

- **Movement recordings (`.h5`)** contain sensor accelerometer samples and their timestamps. See the [movement data parser](../movement_data_parse/README.md) for the HDF5 layout.
- **Sleep profiles (`.csv` or `.txt`)** contain the recording start time, epoch timestamps, and sleep-stage labels. See the [sleep data parsers](../sleep_data_parse/README.md) for the expected format.

Git ignores the sample recording and sleep-profile files. Before committing, run `git diff --cached --name-only` and check that no recording data is staged.
