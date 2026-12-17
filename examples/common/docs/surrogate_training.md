# Python building blocks for a surrogate

A training workflow needs recorded input/answer pairs, a prediction model, and
a loop that adjusts the model's weights. The common packages provide selected
pieces of that workflow; the physics example connects them and defines what the
numbers mean.

| Package | What it does |
| --- | --- |
| `mfem_tools` | Create mesh points and triangles and save them in MFEM text files. |
| `surrogate_data` | Read AMS recordings into numerical arrays and calculate their averages and spreads. |
| `surrogate_models` | Predict values at mesh points using each point's inputs and connected neighbors. |
| `surrogate_training` | Shuffle training examples, update model weights, select their best validation predictions, record measurements, and choose CPU/GPU. |
| `surrogate_export` | Save a trained model in a form AMS can run from C++. |

Import the packages directly, for example:

```python
from surrogate_models.mgn import MGNCore
from surrogate_models.architecture import resolve_mgn_architecture
from surrogate_training.device import resolve_device
from surrogate_export.torchscript import export_model
```

`MGNCore` is the reusable part of a MeshGraphNet, a model that combines information
from connected points. It receives the numbers of node, edge, global, and output
columns. It produces one output row per node. The physics wrapper supplies
normalization (rescaling inputs), output names, and fixed-boundary behavior.

One **message-passing layer** updates connection summaries from their endpoints,
adds incoming connection information at each point, and updates point summaries.
`num_message_passing_layers` selects how many times the model repeats this round;
the default is two. Each round has its own learned weights. This count differs
from the intermediate layers inside the MLPs, which transform rows of numbers
within a round.

For example, create a small core for a model with three inputs per point, two
per connection, one shared input, and two outputs per point:

```python
core = MGNCore(
    node_dim=3,
    edge_dim=2,
    global_dim=1,
    output_dim=2,
    latent_feature_dim=8,
    num_message_passing_layers=3,
    mlp_hidden_dims=[12, 6],
    latent_layer_norm=True,
)
```

Here `latent_feature_dim=8` gives each internal point and connection summary eight
numbers; the model exchanges neighboring information three times before
returning two outputs per point. Each MLP has two intermediate layers, with
twelve and six numbers per row. Latent normalization rescales encoder and
update-function outputs across each row's entries; the output decoder remains
unnormalized. A physics example supplies the input arrays and defines what
those inputs and outputs mean.

The architecture defaults are two message-passing layers, one intermediate MLP
layer with `latent_feature_dim` entries, and latent normalization disabled.
`mlp_hidden_dims=[]` selects a direct learned transformation in each MLP.
All widths and the message-passing count must be positive integers.
Latent normalization requires `latent_feature_dim` of at least two.

To check settings before constructing a model or starting a training run:

```python
architecture = resolve_mgn_architecture(
    latent_feature_dim=8,
    num_message_passing_layers=3,
    mlp_hidden_dims=[12, 6],
    latent_layer_norm=True,
)
```

The result is a dictionary with all four settings, including resolved defaults.
An example can save it in a checkpoint and pass it back to `MGNCore` alongside
its input/output column counts. This helper needs no PyTorch; it checks
settings without allocating a model or learning weights.

`surrogate_data.jsondb` reads AMS JSONDB version 1 recordings. A manifest is the
JSON inventory describing saved arrays; a tensor is one of those numerical arrays.
`RunningStatistics` accumulates column averages and spreads without requiring all
rows at once. The example chooses which data groups and columns to summarize.

## Train with another example's inputs

The shared `fit` function learns from an indexable collection of recorded cases.
The example defines how a case becomes inputs and answers and how prediction
error is measured. It supplies `loss_fn(model, case)` for one training error and
`validate_fn(model)` for a dictionary of validation measurements. The loop
uses `selection_metric` to select the lowest validation score. Validation runs
with weight-gradient calculations disabled.

An optional `save_best(state_dict, step, metrics)` function receives selected
CPU weights, their update number, and the validation measurements. It writes
the example's checkpoint format. This keeps physical input names and model
metadata in the example while sharing the learning mechanics.

For a complete small demonstration, run the following in a compute-node
allocation with PyTorch and the common package installed. It learns two
made-up output numbers from two inputs; it is a programming example. Use a
new output directory, changing `/tmp/ams-training-demo` for a repeated run.

```bash
python3 - <<'PYTHON'
from pathlib import Path

import torch
from surrogate_training.loop import fit
from surrogate_training.reporting import write_json_report
from surrogate_training.settings import OptimizerSettings, TrainingSettings

output = Path("/tmp/ams-training-demo")
output.mkdir(exist_ok=False)
torch.manual_seed(42)
num_inputs = 2
num_outputs = 2
model = torch.nn.Linear(num_inputs, num_outputs)
optimizer_settings = OptimizerSettings(learning_rate=0.01, weight_decay=0.0)
optimizer = torch.optim.AdamW(
    model.parameters(), lr=optimizer_settings.learning_rate, weight_decay=optimizer_settings.weight_decay
)
training_cases = [
    (torch.tensor([[1.0, 0.0]]), torch.tensor([[0.5, -0.5]])),
    (torch.tensor([[0.0, 1.0]]), torch.tensor([[1.0, 0.0]])),
]
validation_cases = [
    (torch.tensor([[0.5, 0.5]]), torch.tensor([[0.75, -0.25]])),
]

def loss_fn(current_model, case):
    inputs, answers = case
    return ((current_model(inputs) - answers) ** 2).mean()

def validate_fn(current_model):
    losses = [loss_fn(current_model, case) for case in validation_cases]
    return {"example_mse": torch.stack(losses).mean().item()}

def save_best(state_dict, step, metrics):
    torch.save(
        {"model_state_dict": state_dict, "step": step, "metrics": metrics},
        output / "checkpoint_best.pt",
    )

settings = TrainingSettings(max_steps=5, validation_frequency=2, seed=42)
result = fit(
    model,
    optimizer,
    training_cases,
    settings=settings,
    loss_fn=loss_fn,
    validate_fn=validate_fn,
    selection_metric="example_mse",
    save_best=save_best,
)
write_json_report(
    output / "training_report.json",
    {
        "selection_metric": "example_mse",
        "seed": settings.seed,
        "learning_rate": optimizer_settings.learning_rate,
        "weight_decay": optimizer_settings.weight_decay,
        "gradient_clip_norm": settings.gradient_clip_norm,
        **result.to_report(),
    },
)
print("Completed updates:", result.updates)
print("Selected update:", result.best_step)
print("Selected validation score:", result.best_validation_score)
PYTHON
```

The loop visits each training case once before shuffling a new order. It makes
five weight updates and checks validation at updates two, four, and five.
`checkpoint_best.pt` contains the lowest-error weights observed at those checks;
`training_report.json` contains update errors, validation measurements, and
stopping status. Read the report with:

```bash
python3 -m json.tool /tmp/ams-training-demo/training_report.json
```

The `model` object keeps the last updated weights. The selected snapshot is also
available as `result.best_model_state`; use `model.load_state_dict(...)` if a
caller wants to run those selected weights in the same process.
Equal validation scores retain the earlier snapshot. `TrainingSettings` can
set `target_validation_score` to stop at a check that meets a chosen score, or
`gradient_clip_norm` to limit the combined size of weight gradients before an
update. A gradient describes how changing a weight changes the loss. The
application chooses the score's meaning and units; the shared loop minimizes it.

`OptimizerSettings` validates learning rate and weight decay before constructing
the application's optimizer. The shared loop uses that optimizer; it does not
choose the optimizer or replace its configuration. The heat command exposes
learning controls as user options and records their resolved values. See the
[heat learning controls](../../heat_equation/docs/train_model.md#choose-learning-controls)
for complete commands, including disabling gradient clipping.

The [heat training command](../../heat_equation/src/python/heat_example/workflows/train.py)
uses these functions with temperature-change error, heat validation metrics,
and a checkpoint containing heat feature labels and normalization. Its command
options and output file formats remain the same. The shared settings and
report-writing modules can be imported without PyTorch; the learning loop and
model calculations require it.

## Choose CPU or GPU

In the heat example, `--device` selects the hardware that performs the model's
calculations. For example, after installing the packages and generating the
baseline corpus, run either command from the repository root in a compute-node
allocation:

```bash
# Train on the CPU and save the result in a new directory.
heat-train --corpus examples/heat_equation/corpus \
  --output-dir examples/heat_equation/runs/cpu --device cpu

# Train on the first visible GPU and save a separate result.
heat-train --corpus examples/heat_equation/corpus \
  --output-dir examples/heat_equation/runs/gpu --device cuda:0
```

PyTorch uses the `cuda` name for both NVIDIA CUDA and AMD ROCm GPUs. GPU numbering
starts at zero among the GPUs visible to the process.

The command uses `resolve_device` to choose the CPU or GPU for the model's
calculations and `graph_to_device` to prepare its input arrays on that hardware.
See the [device helpers](../src/python/surrogate_training/README.md)
for a Python usage example. The common training loop handles updates and
validation selection; heat supplies input preparation, error measurements,
and its saved checkpoint format.

`export_model` takes an application model whose `forward` method accepts a graph
dictionary and returns named tensor outputs. It writes a float32 TorchScript
program with AMS processor/type labels and the application's extra labels.
GPU exports require visible device zero. See [the heat export
guide](../../heat_equation/docs/run_surrogate.md) for a complete command.

The [Python source index](../src/python/README.md) links to each file's role.
