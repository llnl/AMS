# Tools shared by surrogate examples

This directory contains building blocks for examples that learn from a numerical
solver. A surrogate predicts an answer from recorded inputs. These tools help
represent meshes, read recorded arrays, train a predictor, select its processor,
and save it for C++ to run through AMS.

For a complete user walkthrough, start with the [heat
example](../heat_equation/README.md). Use this directory when reading its
implementation or adapting it to another physics problem.

| File or directory | What it provides |
| --- | --- |
| [docs/](docs/README.md) | Guides to mesh graphs and shared Python components. |
| [src/](src/README.md) | C++ mesh tools and directly importable Python packages. |
| [tests/](tests/README.md) | Small checks of the shared components. |
| [CMakeLists.txt](CMakeLists.txt) | Builds `ams_examples_mfem`, the shared C++ library, and its optional test. Requires AMS and MFEM CMake packages. |
| [pyproject.toml](pyproject.toml) | Installs the five Python packages below as the distribution `ams-example-tools`. |
| [.gitignore](.gitignore) | Excludes generated Python installation metadata. |

## Python packages

| Package | Job |
| --- | --- |
| [mfem_tools](src/python/mfem_tools/README.md) | Create regular or seeded random meshes in 1D/2D/3D, read/write MFEM files, identify matching meshes and check geometry. |
| [surrogate_data](src/python/surrogate_data/README.md) | Read AMS recordings and calculate averages/spreads. |
| [surrogate_models](src/python/surrogate_models/README.md) | Build a network that combines information from connected mesh points. |
| [surrogate_training](src/python/surrogate_training/README.md) | Shuffle training examples, update model weights, select their best validation predictions, record measurements, and choose CPU/GPU. |
| [surrogate_export](src/python/surrogate_export/README.md) | Save a prediction program with the labels AMS needs to load it. |

From the repository root, install into an environment with NumPy, SciPy and setuptools:

```bash
python3 -m pip install --no-build-isolation --no-deps -e examples/common
```

The distribution name is used by the installer; Python imports use the package
names above directly. Model, device, and export helpers also need your selected
PyTorch installation. These tools are installed separately from AMSWorkflow.

The C++ [MFEM helpers](src/cpp/mfem/README.md) load/refine meshes and turn their
points and connections into an AMS graph. Each physics example supplies the
physical input columns, predicted quantities, and boundary conditions.

To create your first mesh, start with the [mesh generation guide](docs/mesh_generation.md).
It progresses from one unit-square file to all supported element shapes,
random point sampling, quality reports and training campaigns. The [graph
guide](docs/mfem_graphs.md) explains the C++ arrays used to feed a learned model.
SciPy is a required dependency of this package; `--no-deps` above assumes it is
already installed. To let pip install missing NumPy/SciPy dependencies, omit
`--no-deps` in an environment with package access.
