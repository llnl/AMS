# Check Python data tools

These tests use small artificial arrays and temporary files. They check formats and calculations without training a physical predictor.

| File or directory | What it does |
| --- | --- |
| [test_architecture.py](test_architecture.py) | Checks resolved model defaults, explicit or empty MLP widths, settings serialization, and rejection of invalid sizes without constructing a model or importing PyTorch. |
| [test_mesh_generation.py](test_mesh_generation.py) | Checks every regular geometry, Cartesian MFEM bytes, mesh storage, invalid meshes/files, canonical identifiers, random 1D/2D/3D generation and bounded failures. |
| [test_campaign.py](test_campaign.py) | Checks legacy integers, structured grid syntax, count/seed expansion, retained file paths and rejected request syntax without generating meshes. |
| [test_common.py](test_common.py) | Checks mesh writing/fingerprints, array reading/path bounds, running statistics, processor validation, unchanged default weights, and export/reload of models with different input/output sizes and MLP settings. |

From the repository root, with the common package installed:

```bash
python3 -m unittest discover -s examples/common/tests/python
```

Run the full suite in a compute-node allocation. For the configuration-only
checks that need no numerical mesh generation, use:

```bash
python3 -m unittest discover -s examples/common/tests/python -p test_campaign.py -v
python3 -m unittest discover -s examples/common/tests/python -p test_architecture.py -v
```
