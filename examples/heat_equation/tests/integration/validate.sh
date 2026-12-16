#!/usr/bin/env bash
# Check the complete heat workflow from an allocated compute-node shell.
# Inputs: required AMS_DIR/MFEM_DIR CMake package paths and an installed Python
# environment. Optional PYTHON/HEAT_BUILD_DIR/HEAT_VALIDATION_DIR/HEAT_GPU_DEVICE
# select the executable and output locations; see this directory's README.md.
# Results: C++ builds, tests, and fresh CPU/GPU datasets, models, and run reports.
# Stop at the first failed command; use new result directories on a repeat run.
set -euo pipefail

: "${AMS_DIR:?Set AMS_DIR to a current AMS build/install package directory}"
: "${MFEM_DIR:?Set MFEM_DIR to a compatible serial MFEM package directory}"

task_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../.." && pwd)
task_python=${PYTHON:-python3}
task_build=${HEAT_BUILD_DIR:-"$task_root/examples/heat_equation/build-validation"}
task_output=${HEAT_VALIDATION_DIR:-"$task_root/examples/heat_equation/runs/validation"}
task_device=${HEAT_GPU_DEVICE:-cuda}

# Fail early if the existing environment lacks a required Python dependency.
"$task_python" -c 'import numpy, scipy, torch; print("NumPy", numpy.__version__, "SciPy", scipy.__version__, "PyTorch", torch.__version__)'
# Make local Python commands available without changing installed dependencies.
"$task_python" -m pip install --no-build-isolation --no-deps \
  -e "$task_root/examples/common" -e "$task_root/examples/heat_equation"
# Configure/build the C++ program and its small geometry/heat tests.
cmake -S "$task_root/examples/heat_equation" -B "$task_build" \
  -DAMS_DIR="$AMS_DIR" -DMFEM_DIR="$MFEM_DIR" -DBUILD_TESTING=ON \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
cmake --build "$task_build" --parallel 4
# Run the targeted C++ tests and both example Python test suites.
ctest --test-dir "$task_build" --output-on-failure -R '^(examples_mfem_graph|heat_physics_and_commit)$'
"$task_python" -m unittest discover -s "$task_root/examples/common/tests/python"
"$task_python" -m unittest discover -s "$task_root/examples/heat_equation/tests/python"
# Check generated files with MFEM, including heat dimension rejection.
"$task_python" "$task_root/examples/common/tests/integration/check_meshes.py" \
  --graph-binary "$task_build/common/test_mfem_graph" --heat-binary "$task_build/heat_equation"
# Train/export/check a fresh workflow for CPU, then for the selected GPU.
for task_backend in cpu "$task_device"; do
  "$task_python" "$task_root/examples/heat_equation/tests/integration/check_workflow.py" \
    --heat-binary "$task_build/heat_equation" \
    --config "$task_root/examples/heat_equation/configurations/baseline.json" \
    --output-dir "$task_output/$task_backend" --device "$task_backend"
  "$task_python" "$task_root/examples/heat_equation/tests/integration/check_workflow.py" \
    --heat-binary "$task_build/heat_equation" \
    --config "$task_root/examples/heat_equation/configurations/irregular.json" \
    --output-dir "$task_output/irregular-$task_backend" --device "$task_backend" \
    --max-steps 4 --val-frequency 2 --latent-feature-dim 8
done
# Check graph storage lifetime under Valgrind after the normal tests pass.
valgrind --leak-check=full --errors-for-leak-kinds=definite \
  --error-exitcode=1 "$task_build/common/test_mfem_graph"
