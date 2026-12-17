# Python tools used by the examples

These packages help prepare simulation data, build a prediction model, and save
the trained model for use with AMS. They are shared so another physics example
can use the same tools with its own inputs and predicted quantities.

| Directory | What it contains |
| --- | --- |
| [mfem_tools/](mfem_tools/README.md) | Functions that create regular or random meshes in 1D/2D/3D, read/save MFEM files, recognize matching meshes, and check connections and shapes. |
| [surrogate_data/](surrogate_data/README.md) | Functions that read simulation inputs and solver answers recorded by AMS, and calculate averages and spreads used to rescale training data. |
| [surrogate_models/](surrogate_models/README.md) | A model that predicts values at each mesh point using inputs at that point and its connected neighbors. |
| [surrogate_training/](surrogate_training/README.md) | Shuffle training examples, update model weights, select their best validation predictions, record measurements, and choose CPU/GPU. |
| [surrogate_export/](surrogate_export/README.md) | Functions that save a trained model as a file AMS can load and run in a C++ simulation. |

The physics example defines the meaning of inputs and predictions, prepares
recorded examples, calculates loss and validation measurements, and supplies
its checkpoint labels. The common loop adjusts weights and selects predictions. The [heat
example](../../../heat_equation/README.md) shows how these packages work together
to predict temperature changes.

Install all five packages from the repository root:

```bash
python3 -m pip install --no-build-isolation --no-deps -e examples/common
```

NumPy, SciPy and setuptools must already be installed. The model, CPU/GPU, and export
tools also require PyTorch. Import functions using the directory names shown
above, such as `from mfem_tools import structured_mesh`.

The [mesh generation guide](../../docs/mesh_generation.md) and [Python component
guide](../../docs/surrogate_training.md) contain usage examples. See the
[common overview](../../README.md) for installation details and the shared C++
tools.
