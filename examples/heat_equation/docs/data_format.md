# Understand the saved data

Every recorded case describes one current heat state and the numerical solver's
next temperature change. A **graph** represents the mesh as points (**nodes**)
and their connections (**edges**). A **feature** is an input value describing a
point, connection, or whole simulation. A **tensor** is an array of numbers.

## Input and answer arrays

`N` below is the number of mesh vertices and `E` is the number of directed
connections. Each mesh connection is stored twice, once in each direction.
Shapes give row and column counts; column order starts at zero in source code.

| Array | Shape | Columns, in order |
| --- | --- | --- |
| `node_features` | `[N, 7]` | x position, y position, current temperature `u_n`, conductivity `kappa`, heating source, outside-boundary flag, fixed-temperature flag. |
| `edge_index` | `[2, E]` | First row: source point indices. Second row: destination point indices. |
| `edge_features` | `[E, 4]` | Destination-minus-source x displacement `dx`, y displacement `dy`, connection length, average conductivity at its ends. |
| `global_features` | `[2]` | Time step `dt`, current time `time_n`. These describe the whole graph. |
| `outputs.node.delta_u` | `[N, 1]` | Numerical answer: next temperature minus current temperature at each point. |

Flags are 0 for false and 1 for true. All outside points have fixed temperature
zero in this example, so the last two node columns coincide. They remain distinct
because an outside point and a fixed-value condition describe different things.
Conductivity is constant here, including on connections.

A connection from `(0, 0)` to `(0.5, 0)` has `dx=0.5`, `dy=0`, and length `0.5`.
Its reverse has `dx=-0.5`, `dy=0`, and the same length. The version label
`heat_edges_src_to_dst_v2` identifies this direction convention and these heat
columns. The reader and exported model require this label.

## Inventories and numerical files

`dataset_index.json` is the corpus inventory. It contains `format_version`,
`feature_contract`, and a list called `trajectories`. Each trajectory has:

| Entry | Meaning |
| --- | --- |
| `id` | Name such as `train_000`. |
| `split` | Its group: `train`, `validation`, or `test`. |
| `path` | Trajectory directory, relative to the corpus. |
| `mesh_id` | Fingerprint of the mesh coordinates, triangles, and boundary labels. |
| `manifest` | Filename of that trajectory's AMS recording inventory. |
| `payload_digest` | Fingerprint of the recording descriptions and numerical contents. |

An AMS **JSONDB manifest** is the `*_jsondb.json` inventory inside a trajectory.
It lists `cases`, each with descriptions of its input/output arrays. A description
includes the array's shape, number type, and storage location. Data may be in a
binary file or encoded directly in JSON. The shared reader accepts JSONDB
version 1 and returns NumPy arrays. Open the JSON inventory to inspect descriptions;
use the reader for binary numerical contents.

The corpus reader checks array sizes, finite numbers, graph geometry, fingerprints,
and separation of mesh families across groups. Keep the inventory and numerical
files together when copying a corpus.

## Inspect one recorded heat step

After generating the baseline corpus and installing both example packages, this
command reads the first training case and prints its array sizes. It does not
train a model or run the numerical solver:

```bash
python3 - <<'PY'
from heat_example.data.corpus import Corpus

corpus = Corpus("examples/heat_equation/corpus")
graph, answer = next(corpus.cases("train"))
for name, values in graph.items():
    print(name, values.shape)
print("Temperature-change answer:", answer.shape)
PY
```

Run it from the repository root. For the first baseline training mesh,
`node_features` has shape `(49, 7)` and the answer has shape `(49, 1)`: 49 points,
seven input values per point, and one next-step temperature change per point.
The connection arrays describe the edges between those points.

## Saved model files

`normalization.json` contains training averages (`mean`), spreads (`std`), and
rescaling flags (`normalize_mask`) for node, edge, global, and target values.
Point/connection statistics include every training row. Graph-wide statistics
include one row per case. Target statistics include only free-temperature points.
Boundary flags are not rescaled. `train_digest` binds these statistics to the
recorded training group.

`checkpoint_best.pt` contains the selected model weights, dimensions, training
step, validation error, normalization, and input-format label. It is read by
the Python evaluation/export commands. The exported `model.pt` contains the
prediction program for C++. Its `get_ams_info()` method reports text metadata:
`ams_type` is `float32`, `ams_device` selects CPU or GPU, and
`heat_feature_contract` identifies the heat columns. The prediction dictionary
uses the name `node:delta_u` for physical temperature changes.
