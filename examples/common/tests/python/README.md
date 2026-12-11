# Check Python data tools

These tests use small artificial arrays and temporary files. They check formats and calculations without training a physical predictor.

| File or directory | What it does |
| --- | --- |
| [test_common.py](test_common.py) | Checks mesh writing/fingerprints, array reading/path bounds, running statistics, processor validation, and export/reload of a model with different input/output sizes. |

From the repository root, with the common package installed:

```bash
python3 -m unittest discover -s examples/common/tests/python
```
