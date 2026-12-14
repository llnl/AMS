# Learn a temperature predictor with AMS

This example simulates heat spreading across a square. It starts with a warm spot
near `(0.3, 0.3)` and keeps the outside edges at temperature zero. At each time
step it computes how much the temperature changes at each mesh point. A **mesh**
is the collection of points and connected triangles or quadrilaterals used to represent the square.

You first record answers from a numerical solver, then teach a **surrogate model**
to predict those temperature changes. Finally, you run the learned model inside
the same simulation. The new temperature is the current temperature plus the
predicted change.

Three libraries have distinct jobs here: **MFEM** builds the mesh and computes the
numerical answers; **PyTorch** trains and saves the learned model; **AMS** passes
the simulation's inputs to that saved model and returns its predictions to C++.

## What you will do

| Step | Command | Result |
| --- | --- | --- |
| [Record examples](docs/generate_data.md) | `heat-generate-data` | A directory of mesh files and numerical input/answer pairs, called a corpus. |
| [Train](docs/train_model.md) | `heat-train` | Saved learned weights in `checkpoint_best.pt`, plus training reports. |
| [Check predictions](docs/evaluate_model.md) | `heat-evaluate` | A JSON report comparing predictions with solver answers on separate test examples. |
| [Export and run](docs/run_surrogate.md) | `heat-export`, then `heat_equation --mode surrogate` | A model C++ can load, then a final temperature field and run summary. |

Training examples adjust the model. Validation examples select the best saved
model. Test examples measure its error after that selection. The baseline uses
Cartesian grids with 6 and 8 cells per side for training, 10 for validation, and
12 for testing. Each square cell is divided into two triangles; each simulation
records 20 steps.

## Prepare the software

You need:

- AMS built with `ENABLE_TORCH=ON`. GPU prediction also needs the corresponding
  `ENABLE_CUDA=ON` or `ENABLE_HIP=ON` build.
- Serial, double-precision MFEM and its CMake package.
- A C++17 compiler, CMake 3.21+, Python 3.10+, NumPy, SciPy, PyTorch 2.6+, and setuptools.

Select your CPU, CUDA, or ROCm PyTorch installation first. AMS's C++ PyTorch
library (libTorch) must match the Python PyTorch installation and GPU backend.
`AMS_DIR` and `MFEM_DIR` below are directories containing the libraries' CMake
package configuration files. See the repository's [installation
instructions](../../INSTALL.md) for building AMS.

Run builds, training, and numerical checks in a compute-node allocation. All
commands below start at the AMS repository root. The package installation uses
your existing dependencies and makes the four Python commands available.

```bash
python3 -m pip install --no-build-isolation --no-deps \
  -e examples/common -e examples/heat_equation
cmake -S examples/heat_equation -B examples/heat_equation/build \
  -DAMS_DIR=/path/to/AMS/config -DMFEM_DIR=/path/to/MFEM/config \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build examples/heat_equation/build --parallel 4
```

This creates the C++ program `examples/heat_equation/build/heat_equation` and its
small test programs. It does not train a model.

To list a Python command's options, use `--help`. For example:

```bash
heat-train --help
heat-evaluate --help
```

## Run the baseline

Use new directories for the corpus, training run, and simulation output. Export
also requires a new model filename. Choose new names when repeating the workflow.

```bash
heat-generate-data --heat-binary examples/heat_equation/build/heat_equation \
  --config examples/heat_equation/configurations/baseline.json \
  --output-dir examples/heat_equation/corpus
heat-train --corpus examples/heat_equation/corpus \
  --output-dir examples/heat_equation/runs/baseline
heat-evaluate --checkpoint examples/heat_equation/runs/baseline/checkpoint_best.pt \
  --corpus examples/heat_equation/corpus --split test \
  --output examples/heat_equation/runs/baseline/test_error.json
heat-export --checkpoint examples/heat_equation/runs/baseline/checkpoint_best.pt \
  --output examples/heat_equation/runs/baseline/model.pt
examples/heat_equation/build/heat_equation --mode surrogate \
  --model examples/heat_equation/runs/baseline/model.pt \
  --mesh examples/heat_equation/corpus/test_000.mesh \
  --output-dir examples/heat_equation/runs/surrogate
```

Read `test_error.json` using the [evaluation guide](docs/evaluate_model.md). In
`runs/surrogate/summary.json`, `surrogate_steps` should equal `steps` and
`physics_solves` should be zero. `solution.gf` contains the final temperatures;
`mesh.mesh` describes their locations. These are MFEM text files.

The model learns a single next-step change from a recorded temperature field.
During a surrogate simulation it uses its own updated temperatures as the next
input, so errors can accumulate. The test report measures single-step error;
it does not establish accuracy over a full simulation or a speedup.

## GPU use and supported heat problem

Add `--device cuda` to training, evaluation, and export to use an available GPU.
PyTorch uses the same `cuda` name for AMD ROCm. Training and evaluation also accept
`cuda:N`; export for AMS requires the selected GPU to be visible as device zero.
MFEM still computes numerical answers on the CPU.

The [training guide](docs/train_model.md#choose-cpu-or-gpu) and
[export guide](docs/run_surrogate.md#use-a-gpu) include complete GPU commands.

The supported problem has one temperature per vertex of a two-dimensional mesh,
with order-one H1 interpolation: linear on triangles and bilinear on
quadrilaterals. The numerical solve and model still have one temperature per vertex.
Conductivity is constant, the source is stationary, outside temperatures are
zero, and time stepping uses backward Euler. Source options and simulation
settings are explained in [configurations](configurations/README.md).

## Find your way around

| File or directory | Contents |
| --- | --- |
| [docs/](docs/README.md) | Step-by-step guides and a description of saved data. |
| [configurations/](configurations/README.md) | Baseline Cartesian and tiny irregular/quadrilateral campaigns, with JSON settings explained. |
| [src/](src/README.md) | The heat solver, prediction model, and command implementations. |
| [tests/](tests/README.md) | Checks of mesh data, heat steps, and the complete workflow. |
| [CMakeLists.txt](CMakeLists.txt) | Builds the C++ program and tests, including shared MFEM helpers. |
| [pyproject.toml](pyproject.toml) | Installs `heat_example` and registers the four Python commands. |
| [.gitignore](.gitignore) | Keeps generated datasets, runs, build products, and package metadata out of Git. |

For a complete compute-node check, use the [validation
instructions](tests/integration/README.md). Tools shared with other physics
examples are in [common](../common/README.md).

For meshes beyond the Cartesian baseline, use [irregular data generation](docs/generate_data.md#record-irregular-and-quadrilateral-examples).
The [common mesh guide](../common/docs/mesh_generation.md) covers all 1D/2D/3D
geometries, but the heat solver itself remains two-dimensional. The tiny irregular
campaign is a workflow check, rather than a dataset intended for accurate training.
