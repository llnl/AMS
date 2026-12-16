# Check the complete workflow on a compute node

These checks create a new dataset, train a small model, evaluate/export it, and
compare its Python prediction with C++ running through AMS. They check that the
pieces work together; the short training run is not an accuracy benchmark.

| File | What it does |
| --- | --- |
| [validate.sh](validate.sh) | Installs the local Python packages, builds C++, runs the small tests, checks Python/MFEM mesh interoperability, then runs both Cartesian and tiny irregular/quadrilateral workflows on CPU and GPU, followed by graph Valgrind checks. |
| [check_workflow.py](check_workflow.py) | Creates fresh artifacts for one processor and checks recordings, selected weights, held-out error, export, Python/C++ agreement, reference runs without training files, and invalid-output rejection. |

## Prepare and run

Use an allocated compute-node shell with a compiler, NumPy, SciPy, setuptools, Valgrind, and
PyTorch 2.6+ for the intended CPU/GPU backend. AMS must provide `AMS::TorchInterop`
and be built with `ENABLE_TORCH=ON`; GPU checks also require the matching CUDA/HIP
build. MFEM must be compatible, serial, and double precision. CPU MFEM is sufficient
for a GPU surrogate.

From the repository root, set the directories containing the libraries' CMake
package configuration files, choose Python, and choose a new results directory:

```bash
export AMS_DIR=/path/to/current/AMS/config
export MFEM_DIR=/path/to/compatible/MFEM/config
export PYTHON=/path/to/python3
export HEAT_VALIDATION_DIR=/path/to/new/validation-results
bash examples/heat_equation/tests/integration/validate.sh
```

| Environment variable | Meaning |
| --- | --- |
| `AMS_DIR`, `MFEM_DIR` | Required CMake package directories for AMS and MFEM. |
| `PYTHON` | Python executable; defaults to `python3`. |
| `HEAT_BUILD_DIR` | C++ build directory; defaults to `examples/heat_equation/build-validation`. |
| `HEAT_VALIDATION_DIR` | Result root; defaults to `examples/heat_equation/runs/validation`. Each backend's directory must be new. |
| `HEAT_GPU_DEVICE` | GPU processor name; defaults to `cuda`. Exports require visible device zero. |

Installation uses `--no-deps --no-build-isolation`, so dependencies must already
be installed. An unavailable GPU causes an error; it is not silently skipped.
For a CPU-only check, build/install as in the [walkthrough](../../README.md), then
run this from the repository root in a compute-node allocation:

```bash
python3 examples/heat_equation/tests/integration/check_workflow.py \
  --heat-binary examples/heat_equation/build/heat_equation \
  --config examples/heat_equation/configurations/baseline.json \
  --output-dir examples/heat_equation/runs/cpu_validation --device cpu
```

This performs the recording, training, export, and C++ comparisons on CPU only.
Use a new `--output-dir` for every run. Select a different Python executable if
your environment requires it.

## Understand the results

The check records every numerical step, reloads selected model weights, evaluates
test data, and exports in a fresh Python process. It compares one-step Python and
C++ predictions and compares recorded solver answers with a reference run through
AMS. The reference run must report one numerical solve, no surrogate steps, and
write only the mesh, final temperatures, and summary. It
also copies the corpus to check relocation and deliberately supplies invalid
predictions/model labels to confirm rejection. Surrogate summaries must report
zero numerical solves.

Each backend writes a corpus, training files, evaluation reports, exported
models, and C++ run outputs under its results directory. It prints processor
and library-version evidence after success. The Cartesian smoke training uses 80 updates. The irregular/quadrilateral check
uses four updates, validation every two updates and model width eight. Keep stdout/stderr and the generated reports when
reviewing failures or sharing validation evidence. Generated results are ignored
by Git when stored under the example's runs directory.

Run the repository's formatting/lint check with Ruff and clang-format available
before numerical checks:

```bash
scripts/run-code-quality.sh --staged --clang-format --ruff --check
```

To build AMS itself inside the allocation, follow its [installation
instructions](../../../../INSTALL.md) with your dependency paths and selected
CUDA/HIP backend.

## Check shared storage and memory lifetime

The C++ tests check that assembled graphs share connectivity without copying,
that the stored connections outlive the mesh helper, and that heat inputs reuse
their buffers while showing the current temperatures and time. To check invalid
memory accesses and unreleased allocations with Valgrind, run these in a
compute-node allocation after building with the [walkthrough](../../README.md):

```bash
valgrind --leak-check=full --show-leak-kinds=definite \
  --errors-for-leak-kinds=definite --error-exitcode=1 \
  examples/heat_equation/build/common/test_mfem_graph
valgrind --leak-check=full --show-leak-kinds=definite \
  --errors-for-leak-kinds=definite --error-exitcode=1 \
  examples/heat_equation/build/test_heat
```

If you used `validate.sh` with its default build directory, replace `build/` with
`build-validation/` in these commands. Keep the Valgrind output with the numerical
validation reports.

## Check only the tiny irregular workflow

With existing binaries and packages, run in a compute-node allocation:

```bash
python3 examples/heat_equation/tests/integration/check_workflow.py \
  --heat-binary examples/heat_equation/build/heat_equation \
  --config examples/heat_equation/configurations/irregular.json \
  --output-dir examples/heat_equation/runs/irregular_validation --device cpu \
  --max-steps 4 --val-frequency 2 --latent-feature-dim 8
```

`--max-steps`, `--val-frequency` and `--latent-feature-dim` select training updates,
validation interval and the width of internal model summaries. Omitting them
retains the Cartesian check defaults of 80, 20 and 64. Use `--device cuda` for
the corresponding GPU check. See [common interoperability](../../../common/tests/integration/README.md)
for the file/graph-only command without training.
