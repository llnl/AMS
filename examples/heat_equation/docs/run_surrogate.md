# Run the learned model through AMS

Export turns the trained Python model into a saved prediction program that C++
can load. This format is **TorchScript**. The exported file contains both the
learned weights and the calculation, including input normalization and conversion
back to physical temperature changes.

After [checking the model](evaluate_model.md), run from the repository root:

```bash
heat-export --checkpoint examples/heat_equation/runs/baseline/checkpoint_best.pt \
  --output examples/heat_equation/runs/baseline/model.pt
examples/heat_equation/build/heat_equation --mode surrogate \
  --model examples/heat_equation/runs/baseline/model.pt \
  --mesh examples/heat_equation/corpus/test_000.mesh \
  --output-dir examples/heat_equation/runs/surrogate
```

`checkpoint_best.pt` is the training result; `model.pt` is the exported program
passed to AMS. Use a new export filename and a new simulation output directory.
The simulation asks AMS for a temperature change, checks that the result contains
one finite number per point, adds it to the current temperatures, and advances
time. Outside temperatures remain fixed at zero.

## Simulation modes

| Mode | What the simulation does |
| --- | --- |
| `reference` | Compute temperature changes with the numerical heat solver and apply them to advance the simulation. |
| `export-data` | Run the numerical heat solver and record the current inputs and next-step temperature changes as training examples. |
| `surrogate` | Use the trained model to predict the temperature change at each mesh point, add those changes to the current temperatures, and advance time. |

Every mode asks AMS for the next temperature change. In `reference` and
`export-data`, no model is selected, so AMS calls the numerical heat solver.
Only `export-data` saves the inputs and answers as training examples.
In `surrogate`, AMS uses the supplied trained model.

## Simulation settings

| Option | Default | Meaning |
| --- | --- | --- |
| `--mode` | `reference` | Select `reference`, `export-data`, or `surrogate` as described in the simulation modes above. |
| `--model` | empty | Exported TorchScript file, required for surrogate mode. |
| `--mesh` | empty | MFEM mesh file; if omitted, create a triangulated unit square. |
| `--cells` | `8` | Square cells per side for a generated mesh. |
| `--refine` | `0` | Number of uniform mesh refinements before simulation. |
| `--num-steps` | `20` | Number of simulation steps. |
| `--time-step` | `0.01` | Simulated time advanced by each step. |
| `--conductivity` | `1.0` | Constant heat-spreading coefficient. |
| `--source-mode` | `none` | Stationary heating: `none`, `constant`, or `gaussian`. |
| `--output-dir` | `heat-run` | New directory for the final solution and report. |

Use settings represented by your training examples when checking model quality.
The baseline trains with the defaults above and a specific initial warm spot;
changing a parameter does not retrain the model.

## Read the simulation results

| Output | Meaning |
| --- | --- |
| `solution.gf` | Final temperature at every mesh point, in MFEM's field format. |
| `mesh.mesh` | Mesh describing the points and triangles of that field. |
| `summary.json` | Run settings, completed steps, final time, and prediction/solve counts. Also printed to standard output. |

Display the run summary:

```bash
python3 -m json.tool examples/heat_equation/runs/surrogate/summary.json
```

In `summary.json`, `steps` is the completed step count and `time` is `steps * dt`.
`dt`, `conductivity`, and `source_mode` record the selected settings.
`surrogate_steps` counts steps answered by the learned model; `physics_solves`
counts numerical solves. In surrogate mode these should equal `steps` and zero,
respectively. `feature_contract` labels the input-column format.

Surrogate mode fails if AMS calls the numerical solver instead of the model.
The command checks that AMS used the model before applying the temperature change.
Missing format labels, malformed outputs, or nonfinite values also cause an
error. A rejected prediction does not advance the temperatures or time.

## Use a GPU

From a GPU allocation, export the selected model for GPU prediction and run it
through AMS. These commands use a new model filename and output directory:

```bash
heat-export --checkpoint examples/heat_equation/runs/baseline/checkpoint_best.pt \
  --output examples/heat_equation/runs/baseline/model_gpu.pt --device cuda:0
examples/heat_equation/build/heat_equation --mode surrogate \
  --model examples/heat_equation/runs/baseline/model_gpu.pt \
  --mesh examples/heat_equation/corpus/test_000.mesh \
  --output-dir examples/heat_equation/runs/surrogate_gpu
```

The intended GPU must be visible as device zero. The saved model's metadata
selects its hardware for AMS; C++ has no separate `--device` option. A checkpoint
trained on CPU can be exported for GPU prediction. Use AMS and libTorch built
for the same CUDA or ROCm backend. MFEM's mesh and temperature storage remain on
CPU; predicted changes are copied there before being applied.

The [integration checks](../tests/integration/README.md) compare Python and C++
predictions on the same input. A longer simulation also needs a separate
comparison with a numerical trajectory to assess accumulated error.
