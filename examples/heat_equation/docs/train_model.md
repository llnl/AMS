# Teach the temperature predictor

Training repeatedly shows the model a recorded heat step. The model predicts a
temperature change, compares it with the solver's answer, and adjusts its learned
numbers, called **weights**, to reduce the difference. Each such adjustment is
one training update; it is different from advancing a heat simulation one step.

The heat command prepares temperature inputs, calculates heat prediction error,
and writes the selected model. The [shared training loop](../../common/src/python/surrogate_training/README.md)
chooses case order, adjusts weights, and schedules validation checks. Other
physics examples can use that loop with their own inputs and error measurements.

Use the corpus from [data generation](generate_data.md). From the repository root:

```bash
heat-train --corpus examples/heat_equation/corpus \
  --output-dir examples/heat_equation/runs/baseline --device cpu
```

The output directory must be new. The default run uses CPU and performs 500
updates. Every 25 updates, and at the last update, it measures error on the
validation group without adjusting weights. It saves the model with the lowest
validation error as `checkpoint_best.pt`. A **checkpoint** here is a saved
prediction model and the information needed to reconstruct it.

## Files to look at

| Output | Contents and next use |
| --- | --- |
| `checkpoint_best.pt` | Selected weights, model dimensions, input-format label, and normalization. Use it with `heat-evaluate` and `heat-export`. |
| `training_report.json` | Training and validation errors, completed updates, requested update limit and error target, whether that target was reached, seed, processor, model dimensions, learning rate, weight decay, and gradient clipping limit. |
| `normalization.json` | The training inputs' averages and spreads used to rescale values internally. |

Display the training report in the terminal with Python's JSON reader:

```bash
python3 -m json.tool examples/heat_equation/runs/baseline/training_report.json
```

Look at `training_losses` for individual updates and `validation` for the periodic
measurements used to select the saved model.

The `architecture` section records `latent_feature_dim`, the width of internal learned
summaries, and `num_message_passing_layers`, the number of rounds of information
exchange between connected points. It also records `mlp_hidden_dims`, the list
of intermediate widths in the smaller learned functions, and
`latent_layer_norm`, whether their internal outputs are normalized.
New runs save all four settings explicitly in both the report and checkpoint,
including defaults. `heat-evaluate` and `heat-export` reconstruct the saved
architecture without requiring these options again. Earlier checkpoints use
`latent_dim` for the summary width and `blocks` for the exchange-round count,
and may omit the MLP settings. Both commands translate older names and load
omitted settings with their original defaults.

`updates` is the number of completed weight updates; `max_steps` is the requested
upper limit. `target_val_mse` records the requested validation error, and
`target_reached` is true when a validation check met that target. Without a
target, these last two fields are `null` and `false`.

`learning_rate` and `weight_decay` record the resolved AdamW controls.
`gradient_clip_norm` records the gradient-size limit; it is `null` when
clipping is disabled. Defaults are recorded even when their options are omitted.

**Normalization** subtracts a typical training value and divides by its spread.
The model works with these rescaled inputs but returns temperature changes in
the original physical scale. Outside-boundary flags stay zero or one. These
statistics use only training data; validation and test answers do not set them.

The report's training loss measures prediction error for the case used in that
update, so it can rise and fall between cases. Validation error summarizes a
fixed, separate group. Lower error is better; [the evaluation
guide](evaluate_model.md) explains the metrics.

## Options

| Option | Default | Meaning |
| --- | --- | --- |
| `--device` | `cpu` | Processor for learning: CPU, `cuda`, or `cuda:N` for a selected visible GPU. ROCm uses the `cuda` name too. |
| `--max-steps` | `500` | Maximum number of weight updates, each using one recorded case. |
| `--val-frequency` | `25` | How often to measure validation error. |
| `--target-val-mse` | no target | Stop when normalized validation mean squared error is at or below this value. Accepts finite, nonnegative numbers. |
| `--learning-rate` | `0.001` | Controls the scale of changes AdamW makes to learned weights. Must be finite and positive. |
| `--weight-decay` | `0.000001` | Controls how strongly AdamW shrinks learned weights independently of the loss gradient. Must be finite and nonnegative; zero disables decay. |
| `--gradient-clip-norm` | `1.0` | Limits the combined L2 norm of weight gradients before each update. Must be finite and positive. |
| `--no-gradient-clipping` | clipping enabled | Disables the gradient-size limit. Cannot be combined with `--gradient-clip-norm`. |
| `--latent-feature-dim` | `64` | Number of learned features in each internal point and connection summary. Larger values make a larger model. |
| `--num-message-passing-layers` | `2` | Number of rounds of information exchange between connected points. Must be a positive integer. |
| `--mlp-hidden-dims` | one layer as wide as `--latent-feature-dim` | Intermediate widths in each smaller learned function (MLP). Supply positive integers such as `64 64`; the option with no widths selects direct transformations. |
| `--latent-layer-norm` | disabled | Rescale encoder and update-function outputs across each row's entries. Requires `--latent-feature-dim` of at least two. |
| `--seed` | `42` | Number used to initialize weights and shuffle training cases. |
| `--normalization` | computed from this corpus | Optional saved statistics file, which must match this corpus's training data. |

The older `--latent-dim` spelling remains an alias for `--latent-feature-dim`,
so existing training commands continue to work. New reports and checkpoints
always use the `latent_feature_dim` setting name.

## Choose learning controls

The **optimizer** updates the model's learned weights using prediction error.
This example uses AdamW. `--learning-rate` controls the scale of those changes;
`--weight-decay` controls how strongly weights are shrunk toward zero.
These options adjust learning without changing the model's architecture or
the physical meaning of its predictions.

A **gradient** describes how changing a weight changes the loss.
`--gradient-clip-norm` rescales the combined weight gradients when their L2 norm
exceeds the requested value. The L2 norm is the square root of the sum of
squared gradient values. Clipping limits the gradients supplied to AdamW;
it does not directly cap the optimizer's resulting weight changes.

For a short run with a smaller learning rate, no weight decay, and a gradient
limit of `0.5`, use a new output directory:

```bash
heat-train --corpus examples/heat_equation/corpus \
  --output-dir examples/heat_equation/runs/learning_controls --device cpu \
  --max-steps 50 --val-frequency 10 \
  --learning-rate 0.0005 --weight-decay 0 --gradient-clip-norm 0.5
```

To run without gradient clipping:

```bash
heat-train --corpus examples/heat_equation/corpus \
  --output-dir examples/heat_equation/runs/no_clipping --device cpu \
  --max-steps 50 --val-frequency 10 --no-gradient-clipping
```

The report records the chosen values. Invalid learning controls are rejected
before reading the corpus or creating the run directory. Omitting these options
uses the existing defaults. Evaluate the selected model on separate data when
comparing learning settings.

## Choose model sizes

Each point and connection has an internal learned summary containing
`--latent-feature-dim` numbers. One **message-passing layer** updates connections from
their endpoints, adds incoming connection information at each point, and
updates point summaries. `--num-message-passing-layers` repeats this round with
separate learned weights for each round.

The smaller learned functions inside the network are called **multilayer
perceptrons (MLPs)**. They transform one row of numbers into another.
`--mlp-hidden-dims 64 64` gives each MLP two intermediate layers, each with
64 numbers per row. These layers are used in the point and connection encoders,
the message-passing update functions, and the point decoder. Their layer count
differs from the number of exchanges between neighboring points.

For a model with four exchange rounds and two intermediate MLP layers:

```bash
heat-train --corpus examples/heat_equation/corpus \
  --output-dir examples/heat_equation/runs/deeper --device cpu \
  --latent-feature-dim 64 --num-message-passing-layers 4 \
  --mlp-hidden-dims 64 64 --latent-layer-norm
```

`--latent-layer-norm` rescales each row produced by the encoders and update MLPs
using that row's entries, with learned scale and offset. It operates inside
the network, separately from the training-data statistics used to rescale
physical inputs. It leaves the decoder's physical output unnormalized.
The model still returns temperature changes in the original units and keeps
fixed-temperature points unchanged. This option requires at least two entries
per internal summary.

For a short run whose MLPs use direct input-to-output transformations, supply
the width option without any numbers:

```bash
heat-train --corpus examples/heat_equation/corpus \
  --output-dir examples/heat_equation/runs/direct --device cpu \
  --max-steps 50 --mlp-hidden-dims
```

The report records an empty list, `"mlp_hidden_dims": []`, for this choice.
When the option is omitted, it records `[64]` with the default summary width.
Model widths and the exchange-round count must be positive integers; invalid
settings are rejected before reading the corpus or creating a run directory.
Increasing sizes creates more learned weights; evaluate the saved model to
measure whether the change improves predictions on separate data.

## Stop at a requested validation error

To train until normalized validation mean squared error (MSE) reaches `0.01`,
with an upper limit of 2,000 updates, use a new run directory:

```bash
heat-train --corpus examples/heat_equation/corpus \
  --output-dir examples/heat_equation/runs/target_error --device cpu \
  --target-val-mse 0.01 --max-steps 2000 --val-frequency 25
```

For each validation case, this error averages squared differences between
predicted and recorded temperature changes at points whose temperatures are
free to change. It divides that average by the squared standard deviation of
training temperature changes, then averages the results over validation cases.
The result is dimensionless. Smaller values mean closer agreement, and zero
means exact agreement. `0.01` is an example target; choose a value appropriate
for your prediction task.

The target is checked every 25 updates in this command and at the final update.
Training stops at the first check whose error is at or below the target, after
saving that model. If no check reaches the target, training completes 2,000
updates and keeps the model with the lowest validation error.
`training_report.json` records the completed updates and whether the target
was reached. Completing the update limit is a successful run even if the
target was not reached. Omitting `--target-val-mse` runs all requested updates.
Next, evaluate the saved model on the separate test group to measure its error
on examples that did not select the model.

## Choose CPU or GPU

The command above explicitly chooses the CPU. To train on the first visible GPU,
run the following in a GPU allocation. It uses a separate, new output directory:

```bash
heat-train --corpus examples/heat_equation/corpus \
  --output-dir examples/heat_equation/runs/gpu --device cuda:0
```

`cuda:0` is the first GPU visible to PyTorch; `cuda:1` is the second if one is
available. AMD ROCm installations use the same names. These options select where
the model calculates predictions and learns; MFEM's numerical solves stay on CPU.

## Try a short training run

To check the training task with fewer updates, use a new directory and request
50 updates with validation every 10 updates:

```bash
heat-train --corpus examples/heat_equation/corpus \
  --output-dir examples/heat_equation/runs/quick --device cpu \
  --max-steps 50 --val-frequency 10
```

This writes the same types of files under `runs/quick`. A short run exercises
the workflow; evaluate its saved model before drawing conclusions about accuracy.

The model is a MeshGraphNet: a network that combines each point's information
with information from connected neighbors. By default it uses two **message-passing
layers**. Each layer updates connections from their endpoints, adds incoming
connection information at each point, and updates point summaries. These
rounds differ from the intermediate layers inside the smaller learned functions
called MLPs. You do not need to change its architecture to run this example.

The small corpus is loaded into CPU memory and one case at a time is sent to
the chosen processor. CPU and GPU runs can produce slightly different numbers.
The checkpoint stores the selected prediction model; it does not include the
optimizer and sample-order state needed to resume an interrupted training run.

Next, [check the saved model](evaluate_model.md) on the test group.
