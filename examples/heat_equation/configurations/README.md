# Choose the numerical examples

[baseline.json](baseline.json) tells `heat-generate-data` which meshes and heat
settings to use. It describes the solver examples, not the model's learning
settings. See [data generation](../docs/generate_data.md) for the command.

| Setting | Baseline | Meaning |
| --- | --- | --- |
| `meshes.train` | `[6, 8]` | Square cells per side for the two meshes used to adjust model weights. |
| `meshes.validation` | `[10]` | Mesh used to select the saved model. |
| `meshes.test` | `[12]` | Mesh used to check the selected model on separate examples. |
| `steps` | `20` | Recorded simulation steps per mesh. |
| `dt` | `0.01` | Amount of simulated time advanced per step; must be finite and positive. |
| `conductivity` | `1.0` | Constant coefficient controlling heat spreading; must be finite and positive. |
| `source` | `"none"` | Stationary heating function: `none`, `constant`, or `gaussian`. |

Each square cell is split into two triangles. A grid with `c` cells per side has
`(c+1)^2` points and `2*c^2` triangles. Grid sizes must be at least 2, and a mesh
family must belong to only one data group.

`none` adds no heating. `constant` adds source value 1 everywhere. `gaussian`
adds a smooth localized source centered at `(0.5, 0.5)` with peak 10; its value is
`10 * exp(-50 * ((x-0.5)^2 + (y-0.5)^2))`. All source modes start from the same
warm spot centered at `(0.3, 0.3)` and keep outside temperatures zero.

## Example: learn with constant heating

To generate examples with a constant source, create this settings file from the
repository root. Store it under `runs/` so the local experiment stays with other
generated work:

```bash
mkdir -p examples/heat_equation/runs
cat > examples/heat_equation/runs/constant.json <<'JSON'
{
  "meshes": {"train": [6, 8], "validation": [10], "test": [12]},
  "steps": 20,
  "dt": 0.01,
  "conductivity": 1.0,
  "source": "constant"
}
JSON
```

Then record the numerical answers and train a new model in a compute-node
allocation. Both output directories must be new:

```bash
heat-generate-data --heat-binary examples/heat_equation/build/heat_equation \
  --config examples/heat_equation/runs/constant.json \
  --output-dir examples/heat_equation/runs/constant_corpus
heat-train --corpus examples/heat_equation/runs/constant_corpus \
  --output-dir examples/heat_equation/runs/constant_model --device cpu
heat-evaluate --checkpoint examples/heat_equation/runs/constant_model/checkpoint_best.pt \
  --corpus examples/heat_equation/runs/constant_corpus --split test \
  --output examples/heat_equation/runs/constant_model/test_error.json
```

This learns and checks temperature changes for `source="constant"`. A subsequent
C++ run using this model should also specify `--source-mode constant`. Model
learning options belong to [the training command](../docs/train_model.md#options).
