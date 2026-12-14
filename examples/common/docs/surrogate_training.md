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
| `surrogate_training` | Helpers for choosing the CPU or GPU used to train or run a model. The training loop currently lives in the heat example. |
| `surrogate_export` | Save a trained model in a form AMS can run from C++. |

Import the packages directly, for example:

```python
from surrogate_models.mgn import MGNCore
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
    latent_dim=8,
    num_message_passing_layers=3,
)
```

Here `latent_dim=8` gives each internal point and connection summary eight
numbers; the model exchanges neighboring information three times before
returning two outputs per point. A physics example supplies the input arrays
and defines what those inputs and outputs mean.

`surrogate_data.jsondb` reads AMS JSONDB version 1 recordings. A manifest is the
JSON inventory describing saved arrays; a tensor is one of those numerical arrays.
`RunningStatistics` accumulates column averages and spreads without requiring all
rows at once. The example chooses which data groups and columns to summarize.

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
for a Python usage example. The training loop, error calculation, validation
selection, and saved checkpoint format currently live in the heat example.

`export_model` takes an application model whose `forward` method accepts a graph
dictionary and returns named tensor outputs. It writes a float32 TorchScript
program with AMS processor/type labels and the application's extra labels.
GPU exports require visible device zero. See [the heat export
guide](../../heat_equation/docs/run_surrogate.md) for a complete command.

The [Python source index](../src/python/README.md) links to each file's role.
