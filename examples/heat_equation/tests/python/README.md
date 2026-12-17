# Check heat data and model rules

These tests use artificial data, temporary records, small models, and tiny training runs. They verify data separation, model rules, and validation error targets; they do not establish trained-model accuracy.

| File or directory | What it does |
| --- | --- |
| [test_generate_meshes.py](test_generate_meshes.py) | Checks simulation-setting/CLI validation without numerical work, relative input-file paths, equivalent mesh identifiers, tiny campaign expansion, and failures before output creation or solver launch. |
| [test_heat_python.py](test_heat_python.py) | Checks data integrity, normalization, fixed-temperature predictions, unchanged inputs, and learning. Also checks architecture and optimizer options, clipping controls, early rejection of invalid settings, saved reports, training targets, older checkpoints, and AMS-compatible export/reload. |

From the repository root, with both example packages installed:

```bash
python3 -m unittest discover -s examples/heat_equation/tests/python
```

To check saved-model compatibility, run in a compute-node allocation:

```bash
python3 -m unittest discover -s examples/heat_equation/tests/python \
  -p test_heat_python.py -k checkpoint -v
```

These tests load current and older names for the summary width, message-passing
layer count, and learned weights, then compare predictions exactly. They also check that
loading preserves the checkpoint, rejects duplicate names or incompatible
weights, and produces a model that can be saved and reloaded as TorchScript.

The architecture tests include models with no intermediate MLP layers,
multiple intermediate layers, and optional latent normalization. They check
the saved settings, reconstruction, fixed-temperature points, and agreement
with AMS-compatible exports. A tiny custom training run verifies that the
selected checkpoint can reproduce its recorded validation error.

Run these numerical tests in a compute-node allocation. To check only the
training target behavior:

```bash
python3 -m unittest discover -s examples/heat_equation/tests/python \
  -p test_heat_python.py -k training_target -v
```

The stopping tests perform a few real weight updates and supply known validation
scores. This lets them check that stopping uses the requested validation target,
that the final update is checked, and that the saved model matches the lowest
validation error. They include an omitted target, an unreached target, and zero,
negative, and nonfinite target values.

The heat command now runs through the shared training loop. These existing
checks exercise its heat loss, validation metrics, and saved checkpoint/report
formats together. The [common training tests](../../../common/tests/python/README.md)
also exercise the loop with different inputs and output names.

The learning-control tests check default/custom command options, clipping
disabled, conflicting clipping flags, rejection before reading data or writing
outputs, and custom values reaching AdamW, the shared loop, and saved reports.
Run them in a compute-node allocation with PyTorch installed:

```bash
python3 -m unittest discover -s examples/heat_equation/tests/python \
  -p test_heat_python.py -k training_controls -v
```

The settings and command-parser tests can run locally without solving physics:

```bash
python3 -m unittest discover -s examples/heat_equation/tests/python \
  -p test_generate_meshes.py -k configuration -v
```
