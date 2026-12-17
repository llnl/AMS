# Check Python data tools

These tests use small artificial arrays, temporary files, and tiny test models. They check formats, calculations, and training mechanics; they do not measure a physical predictor's accuracy.

| File or directory | What it does |
| --- | --- |
| [test_training_settings.py](test_training_settings.py) | Checks learning rate, weight decay, training limits, periodic/final validation schedules, score targets, gradient limits, and JSON report contents without PyTorch or training. |
| [test_training_loop.py](test_training_loop.py) | Trains tiny non-heat models to check case order, weight updates, validation mode, stopping, selected snapshots, invalid scores, and use without importing the heat package. |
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
python3 -m unittest discover -s examples/common/tests/python -p test_training_settings.py -v
```

To check reusable learning mechanics, run in a compute-node allocation with
PyTorch installed:

```bash
python3 -m unittest discover -s examples/common/tests/python -p test_training_loop.py -v
```

The predictor in these tests has two arbitrary outputs and no heat or graph
inputs. Known validation scores check stopping and selected weights; a scalar
model checks a known gradient update. These are programming checks rather than
an accuracy measurement for a physical model.
