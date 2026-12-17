# Check the shared tools

These tests check small constructed examples of mesh geometry, recordings, statistics, and model training. They help detect implementation mistakes; they do not measure a trained model's physics accuracy.

| File or directory | What it does |
| --- | --- |
| [cpp/](cpp/README.md) | MFEM geometry, boundary mapping, and field-sampling checks. |
| [python/](python/README.md) | Meshes, campaign syntax, recordings, statistics, model training, and report checks. |
| [integration/](integration/README.md) | Checks Python-generated meshes with the independent MFEM C++ reader and graph builder. |

Run numerical mesh/model/C++ tests in a compute-node allocation. Configuration, training-setting, and report-format tests can run locally; their commands are listed in the Python directory.
