# Train a model and record its prediction errors

This package adjusts a model's learned weights using recorded examples. It
shuffles their order, checks predictions on separate validation examples,
selects the lowest validation error, and records measurements. It also helps
choose the CPU or GPU used for calculations.

The physics example supplies its input/answer pairs and three functions: one
calculates training loss, one measures validation predictions, and an optional
third function saves improved weights with the example's model settings.
A **loss** is one number measuring prediction error; learning adjusts weights
to reduce it. A **validation score** is a separate measurement used to select
weights and, optionally, decide when to stop.

| File | What it does |
| --- | --- |
| [__init__.py](__init__.py) | Identifies the surrogate_training package. |
| [settings.py](settings.py) | TrainingSettings checks update limits, validation frequency, stopping targets, and gradient limits; OptimizerSettings checks learning rate and weight decay. Both provide configurable defaults without requiring PyTorch. |
| [loop.py](loop.py) | fit updates model weights and selects their best validation snapshot; TrainingResult holds the measurements, completed update count, stopping status, and selected weights. |
| [reporting.py](reporting.py) | write_json_report saves the example's measurements and labels as readable JSON, rejecting nonfinite values before modifying the file. |
| [device.py](device.py) | resolve_device validates a CPU/GPU selection; graph_to_device prepares graph input arrays on that processor. |

`fit` uses one case per update and visits every case before shuffling again.
It checks validation at the requested interval and at the last update. A lower
selected score is better; equal scores keep the earlier model. Selected weights
are detached CPU copies, so subsequent updates cannot change the snapshot.
The model itself keeps its last updated weights. A result's `to_report()` method
returns measurements and stopping status; the example adds its settings before
writing a report. Restarting an interrupted optimizer is separate work.

The application chooses and creates its optimizer. `OptimizerSettings` checks
the learning rate (finite and positive) and weight decay (finite and
nonnegative, with zero disabling decay). Pass those values to the optimizer's
constructor. `TrainingSettings.gradient_clip_norm` limits the combined L2 norm
of weight gradients; None disables that limit. The heat command exposes these
choices as `--learning-rate`, `--weight-decay`, `--gradient-clip-norm`, and
`--no-gradient-clipping`, and records their resolved values in its report.

See the [shared training guide](../../../docs/surrogate_training.md#train-with-another-examples-inputs)
for a complete Python example using two arbitrary outputs, and the
[heat training guide](../../../../heat_equation/docs/train_model.md)
for the user commands that use these components.

To inspect a validation schedule after installing the common package:

```bash
python3 - <<'PYTHON'
from surrogate_training.settings import TrainingSettings

settings = TrainingSettings(max_steps=5, validation_frequency=2)
print([step for step in range(1, 6) if settings.should_validate(step)])
PYTHON
```

This prints `[2, 4, 5]`: two periodic checks and the final update. This command
requires no PyTorch and performs no training.

To inspect a hardware selection in an environment with PyTorch installed:

```bash
python3 - <<'PYTHON'
from surrogate_training.device import resolve_device

print(resolve_device("cpu"))
PYTHON
```

It prints `cpu`. The returned object tells PyTorch where to store arrays and
perform calculations. In a GPU allocation, `resolve_device("cuda:0")` selects
the first visible GPU. User commands expose this choice as `--device`; see the
[CPU/GPU command examples](../../../docs/surrogate_training.md#choose-cpu-or-gpu).
