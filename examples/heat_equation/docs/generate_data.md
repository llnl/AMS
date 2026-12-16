# Record examples for learning

This command runs the numerical heat solver and saves what it was asked to
compute together with its answer. One recorded **case** is one time step: the
current temperatures are inputs and the next temperature changes are targets
(the answers the model should learn). A **trajectory** is a sequence of cases
from one simulation. A **corpus** contains all the trajectories.

After [building and installing the example](../README.md#prepare-the-software),
run from the repository root:

```bash
heat-generate-data --heat-binary examples/heat_equation/build/heat_equation \
  --config examples/heat_equation/configurations/baseline.json \
  --output-dir examples/heat_equation/corpus
```

`--heat-binary` selects the compiled solver. `--config` selects the simulation
settings; see [every baseline setting](../configurations/README.md).
`--output-dir` names a new directory. An existing directory is rejected.

The baseline makes four Cartesian meshes, divides their square cells into
triangles, and records 20 steps on each. It produces 40 training cases, 20
validation cases, and 20 test cases. An entire mesh and trajectory belong to one
group: training adjusts the model, validation selects it, and testing measures
its error on separate examples.

## What the output contains

```text
corpus/
  dataset_index.json
  train_000.mesh          # 6 cells per side
  train_001.mesh          # 8 cells per side
  validation_000.mesh     # 10 cells per side
  test_000.mesh           # 12 cells per side
  train_000/              # numerical records and final state for this mesh
  train_001/
  validation_000/
  test_000/
```

| File inside a trajectory | Meaning |
| --- | --- |
| `*_jsondb.json` | A JSON inventory of the input/answer arrays saved by AMS. JSONDB is AMS's JSON-described recording format. |
| Numerical array files named by that inventory | Mesh connections, input values, and the answer `outputs.node.delta_u` for each step. |
| `mesh.mesh` | The mesh used for this trajectory, in MFEM text format. |
| `solution.gf` | The temperatures after the final numerical step. |
| `summary.json` | Time, settings, number of completed steps, and numerical solve count. |

`dataset_index.json` lists these trajectories and their groups. It includes
fingerprints of meshes and saved numbers, plus mesh-generation settings and
geometry-quality summaries so training can detect changed data.
You can move the complete corpus to another directory; keep its contents
together. [Data format](data_format.md) explains the recorded columns.

To inspect the trajectory inventory and one completed numerical run:

```bash
python3 -m json.tool examples/heat_equation/corpus/dataset_index.json
python3 -m json.tool examples/heat_equation/corpus/train_000/summary.json
```

The inventory lists each trajectory's data group and directory. The summary
should show 20 completed steps and 20 numerical solves for this baseline run.

The command finishes after verifying all recorded steps can be read. Missing
steps or incompatible arrays produce an error. Next, [train a
model](train_model.md) using this corpus.

## Run or record one simulation

To run the numerical solver without creating a training corpus, generate an
8-cell-per-side square mesh and save 20 steps' final result:

```bash
examples/heat_equation/build/heat_equation --mode reference --cells 8 \
  --num-steps 20 --time-step 0.01 --conductivity 1.0 --source-mode none \
  --output-dir examples/heat_equation/runs/reference
```

To record the same numerical task's inputs and answers through AMS, use a
separate output directory and `--mode export-data`:

```bash
examples/heat_equation/build/heat_equation --mode export-data --cells 8 \
  --num-steps 20 --time-step 0.01 --conductivity 1.0 --source-mode none \
  --output-dir examples/heat_equation/runs/recorded
```

Both commands write `mesh.mesh`, `solution.gf`, and `summary.json`. The recording
command also writes an AMS recording inventory and numerical arrays. A single
recording does not contain the grouped `dataset_index.json` required by
`heat-train`; use `heat-generate-data` for the training corpus.

## Record irregular and quadrilateral examples

With the software installed/built, run the tiny irregular campaign from the
repository root inside a compute-node allocation:

```bash
heat-generate-data --heat-binary examples/heat_equation/build/heat_equation \
  --config examples/heat_equation/configurations/irregular.json \
  --output-dir examples/heat_equation/runs/irregular_corpus
heat-train --corpus examples/heat_equation/runs/irregular_corpus \
  --output-dir examples/heat_equation/runs/irregular_model --device cpu \
  --max-steps 4 --val-frequency 2 --latent-feature-dim 8
heat-evaluate --checkpoint examples/heat_equation/runs/irregular_model/checkpoint_best.pt \
  --corpus examples/heat_equation/runs/irregular_corpus --split test --device cpu \
  --output examples/heat_equation/runs/irregular_model/test_error.json
heat-export --checkpoint examples/heat_equation/runs/irregular_model/checkpoint_best.pt \
  --output examples/heat_equation/runs/irregular_model/model.pt --device cpu
examples/heat_equation/build/heat_equation --mode surrogate \
  --model examples/heat_equation/runs/irregular_model/model.pt \
  --mesh examples/heat_equation/runs/irregular_corpus/test_000.mesh \
  --num-steps 2 --time-step 0.01 --conductivity 1.0 --source-mode none \
  --output-dir examples/heat_equation/runs/irregular_surrogate
```

The corpus has two random triangular training meshes, one separate random
validation mesh and one quadrilateral test mesh. Each records two steps. Four
training updates and a small internal model width exercise the workflow; these
settings do not establish useful prediction accuracy. For a scientific training
campaign, choose representative meshes and longer trajectories/training, inspect
held-out errors and assess accumulated error in complete simulations.

The [configuration directory](../configurations/README.md) describes every
request type. The [common mesh walkthrough](../../common/docs/mesh_generation.md)
explains point sampling, quality controls, mesh files and expanded campaigns.
Every mesh is checked before any numerical solver is launched. Invalid meshes
or a repeated mesh across groups fail without creating the corpus. Input file
paths are relative to the JSON configuration file, and normalized mesh copies
are saved in the corpus so the original files are unnecessary after generation.
The inventory's optional `generation` and `mesh_quality` fields describe these
choices. The recorded heat columns and corpus version remain unchanged.
