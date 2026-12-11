# Check prediction error

Evaluation answers: how close is the model's predicted temperature change to
the numerical solver's change? It uses recorded temperatures as inputs and
does not teach the model or run a simulation forward using its own predictions.

From the repository root, after [training](train_model.md):

```bash
heat-evaluate --checkpoint examples/heat_equation/runs/baseline/checkpoint_best.pt \
  --corpus examples/heat_equation/corpus --split test \
  --output examples/heat_equation/runs/baseline/test_error.json
```

`--checkpoint` selects the learned model, `--corpus` supplies recorded solver
answers, and `--split test` selects examples kept separate from training and
model selection. The default split is `validation`; `train` is also available.
`--output` names the JSON report. Add `--device cuda` or `cuda:N` to predict on a
visible GPU; CPU is the default. The report file is written at the supplied path,
replacing an existing file there.

For example, evaluate the same saved model on the first visible GPU and write a
separate report:

```bash
heat-evaluate --checkpoint examples/heat_equation/runs/baseline/checkpoint_best.pt \
  --corpus examples/heat_equation/corpus --split test --device cuda:0 \
  --output examples/heat_equation/runs/baseline/test_error_gpu.json
```

The GPU command requires a GPU allocation and a compatible PyTorch installation.

## Read the report

Display the CPU report from the first command:

```bash
python3 -m json.tool examples/heat_equation/runs/baseline/test_error.json
```

Only points whose temperatures are free to change contribute to the errors.
The outer points are fixed at zero. A degree of freedom (DOF) means one adjustable
value; in this example, one vertex temperature.

| JSON field | Meaning |
| --- | --- |
| `cases` | Number of recorded steps evaluated; the baseline test group has 20. |
| `normalized_mse` | Mean squared prediction error, divided by the squared training spread of temperature changes. Lower is better; zero is exact agreement. |
| `zero_increment_mse` | The same error for a predictor that always says the temperature will stay unchanged. This provides a simple comparison. |
| `quality_ratio` | Model error divided by that unchanged-temperature error. Below 1 beats this comparison; above 1 is worse. `null` means the comparison error was zero, so the ratio is undefined. |
| `mean_case_free_dof_rmse` | Root mean squared error at free points, in the original temperature scale, averaged across recorded cases. Lower is better. |

Each case receives equal weight in the final averages, regardless of mesh size.
These are point-temperature errors; they are not weighted by triangle areas.
No particular ratio or error is guaranteed by the baseline training settings.

The command checks that the checkpoint's normalization matches the corpus's
training data. Use the corpus that trained this checkpoint, or a complete copy
of it, for this workflow.

A good single-step report is useful before [running the
surrogate](run_surrogate.md). Repeated surrogate steps can accumulate errors
because their updated temperatures become future inputs; this report does not
measure that accumulated error.
