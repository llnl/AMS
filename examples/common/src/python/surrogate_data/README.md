# Read recorded numerical data

AMS recordings pair numerical inputs with answers. These helpers return arrays and summarize their columns without assigning physics-specific meanings.

| File or directory | What it does |
| --- | --- |
| [__init__.py](__init__.py) | Identifies the surrogate_data package. |
| [jsondb.py](jsondb.py) | Reads JSONDB inventories and arrays, resolves their files, and fingerprints recording contents. |
| [statistics.py](statistics.py) | RunningStatistics accumulates column averages and standard deviations (spreads). |
