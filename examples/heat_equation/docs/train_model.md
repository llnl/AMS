# Teach the temperature predictor

Training repeatedly shows the model a recorded heat step. The model predicts a
temperature change, compares it with the solver's answer, and adjusts its learned
numbers, called **weights**, to reduce the difference. Each such adjustment is
one training update; it is different from advancing a heat simulation one step.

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
| `training_report.json` | Training and validation errors, completed updates, requested update limit and error target, whether that target was reached, seed, processor, and model dimensions. |
| `normalization.json` | The training inputs' averages and spreads used to rescale values internally. |

Display the training report in the terminal with Python's JSON reader:

```bash
python3 -m json.tool examples/heat_equation/runs/baseline/training_report.json
```

Look at `training_losses` for individual updates and `validation` for the periodic
measurements used to select the saved model.

The `architecture` section records `latent_dim`, the width of internal learned
summaries, and `num_message_passing_layers`, the number of rounds of information
exchange between connected points. New runs use this name in both the report
and checkpoint. Earlier checkpoints use `blocks` for the same count;
`heat-evaluate` and `heat-export` can load those checkpoints directly.

`updates` is the number of completed weight updates; `max_steps` is the requested
upper limit. `target_val_mse` records the requested validation error, and
`target_reached` is true when a validation check met that target. Without a
target, these last two fields are `null` and `false`.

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
| `--latent-dim` | `64` | Width of the model's internal learned summaries. Larger values make a larger model. |
| `--seed` | `42` | Number used to initialize weights and shuffle training cases. |
| `--normalization` | computed from this corpus | Optional saved statistics file, which must match this corpus's training data. |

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
with information from connected neighbors. It uses two **message-passing
layers**. Each layer updates connections from their endpoints, adds incoming
connection information at each point, and updates point summaries. These
rounds differ from the intermediate layers inside the smaller learned functions
called MLPs. You do not need to change its architecture to run this example.

The small corpus is loaded into CPU memory and one case at a time is sent to
the chosen processor. CPU and GPU runs can produce slightly different numbers.
The checkpoint stores the selected prediction model; it does not include the
optimizer and sample-order state needed to resume an interrupted training run.

Next, [check the saved model](evaluate_model.md) on the test group.
