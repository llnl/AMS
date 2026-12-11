# Represent an MFEM mesh as a graph

MFEM is a numerical library that represents a physical domain with a mesh.
A mesh has points (vertices) and elements connecting them. A graph view uses
those points as **nodes** and their connections as **edges**, so a learned model
can combine information from neighboring points.

The shared C++ helpers provide the geometry and connections. They do not assign
physical meaning such as temperature or velocity to the input numbers.

| Helper | What it does |
| --- | --- |
| `LoadMesh(path, cells, refinements)` | Reads an MFEM mesh, or creates a triangular unit-square grid when `path` is empty, then applies the requested refinements. |
| `ValidateP1Space(mesh, space)` | Checks that the numerical representation has one scalar value at each vertex and a supported two-dimensional mesh. |
| `EssentialVertexMask(space, attributes)` | Marks vertices whose values are fixed by the caller's chosen boundary labels. |
| `SampleVertices(mesh, field)` | Evaluates a caller-provided function at every vertex and returns those values. |
| `P1VertexGraph(mesh, space)` | Stores vertex coordinates, outside-boundary flags, and directed connections/displacements. |
| `graph.Assemble(node_features, edge_features, global_features)` | Moves the supplied input arrays into an AMS graph and shares its stored connections without copying them. |

The supported MFEM space is serial scalar 2D H1/P1: one scalar value per vertex,
varying linearly across each triangle. A degree of freedom (DOF) is one independent
numerical value; its index must match the vertex index here. Higher-order, vector,
constrained, and parallel representations need a different mapping.

## Arrays in the graph

For `N` points and `E` directed edges, node inputs have shape `[N, F_node]`,
edge inputs `[E, F_edge]`, and graph-wide inputs `[F_global]`. An `F` is the
number of input columns chosen by the physics example. A tensor is a numerical
array; `Assemble` takes AMS tensors and returns a graph that keeps its arrays alive.

Every MFEM connection produces two adjacent directed edges, forward then reverse.
The connection array has shape `[2, E]`: sources in the first row and destinations
in the second. The geometry array has three columns: destination-minus-source x
and y displacements, then length. The reverse edge negates the displacements.

The connection indices are written directly into an owning AMS tensor once.
Assembled graphs share that storage through a tensor view: another reference to
the same numbers. Each view retains the storage owner, so the connections remain
valid even after the mesh helper is destroyed. Models must leave them unchanged.

Create the geometry object once while the mesh stays unchanged. Supply the
physical input arrays to `Assemble`, then update the values that change before
each model evaluation. The [heat feature
builder](../../heat_equation/src/cpp/heat_features.hpp) creates one graph and
keeps its positions, conductivity, source, flags, connections, and edge inputs.
Each `Build` updates only temperatures and current time in the same arrays.
Finish evaluating those inputs before refreshing the graph for another step.

Link the CMake target `ams_examples_mfem` and include `mfem/p1_vertex_graph.hpp`;
the helpers are in namespace `ams::examples`. The [source
directory](../src/cpp/mfem/README.md) lists each implementation file.
For mesh generation from Python, [mfem_tools](../src/python/mfem_tools/README.md)
writes MFEM files using NumPy, without requiring Python MFEM bindings.

## Make a mesh from Python

After installing `examples/common`, run this from the repository root to create
an 8-cell-per-side unit-square mesh:

```bash
python3 - <<'PY'
from pathlib import Path
from mfem_tools.mesh import structured_square, write_mesh

points, triangles, boundary = structured_square(8)
output = Path("examples/heat_equation/runs/grid8.mesh")
output.parent.mkdir(parents=True, exist_ok=True)
write_mesh(output, points, triangles, boundary)
print("Points:", len(points))
print("Triangles:", len(triangles))
print("Mesh file:", output)
PY
```

This writes `grid8.mesh` and prints 81 points and 128 triangles. Each square cell
has two triangles. To use that file for a numerical heat run in a compute-node
allocation:

```bash
examples/heat_equation/build/heat_equation --mode reference \
  --mesh examples/heat_equation/runs/grid8.mesh \
  --output-dir examples/heat_equation/runs/grid8_reference
```

The output directory must be new. This command requires the heat program built
as described in the [walkthrough](../../heat_equation/README.md#prepare-the-software).
