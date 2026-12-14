# Check Python data tools

These tests use small artificial arrays and temporary files. They check formats and calculations without training a physical predictor.

| File or directory | What it does |
| --- | --- |
| [test_mesh_generation.py](test_mesh_generation.py) | Checks every regular geometry, Cartesian MFEM bytes, mesh storage, invalid meshes/files, canonical identifiers, random 1D/2D/3D generation and bounded failures. |
| [test_campaign.py](test_campaign.py) | Checks legacy integers, structured grid syntax, count/seed expansion, retained file paths and rejected request syntax without generating meshes. |
| [test_common.py](test_common.py) | Checks mesh writing/fingerprints, array reading/path bounds, running statistics, processor validation, and export/reload of a model with different input/output sizes and three message-passing layers. |

From the repository root, with the common package installed:

```bash
python3 -m unittest discover -s examples/common/tests/python
```

Run the full suite in a compute-node allocation. For the configuration-only
checks that need no numerical mesh generation, use:

```bash
python3 -m unittest discover -s examples/common/tests/python -p test_campaign.py -v
```
