# Sleep data parsing

[`csv_parser.py`](csv_parser.py) and [`txt_parser.py`](txt_parser.py) both define `parse_sleep_profile(sleep_file)` and currently use the same line-based format. Both modules depend on NumPy.

## Expected input

- A header beginning with `Start Time:`, followed by a recording start in `MM/DD/YYYY hh:mm:ss AM/PM` format, for example `Start Time: 01/15/2026 10:30:00 PM`.
- Data rows with the timestamp and sleep-stage label in the first two semicolon-separated fields. The parser strips whitespace and ignores additional fields. Blank lines and lines without a semicolon are skipped after checking for the start header.

The intended return value is a tuple of a NumPy timestamp array with microsecond precision, a NumPy string array of sleep stages in file order, and the recording start as a Python `datetime`.

## Current status

Neither parser can return a parsed sleep profile yet. Both define an empty `time_formats` tuple, so every data row is skipped and ordinary input reaches the `No valid timestamps found in sleep profile` error. Both also use the misspelled NumPy dtype `datatime64[us]`, which would fail once valid timestamps reach array conversion. The intended dtype is `datetime64[us]`.
