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
| `ValidateVertexSpace(mesh, space)` | Checks that the numerical representation has one scalar value at each vertex and a supported one-, two- or three-dimensional mesh. |
| `EssentialVertexMask(space, attributes)` | Marks vertices whose values are fixed by the caller's chosen boundary labels. |
| `SampleVertices(mesh, field)` | Evaluates a caller-provided function at every vertex and returns those values. |
| `VertexGraph(mesh, space)` | Stores vertex coordinates, outside-boundary flags, and directed connections/displacements. |
| `graph.Assemble(node_features, edge_features, global_features)` | Moves the supplied input arrays into an AMS graph and shares its stored connections without copying them. |

The solver stores one number, such as temperature, at each mesh point. MFEM calls
the description of those numbers and their interpolation a **finite-element
space**. The supported space is scalar **order-one H1**: values agree where
elements meet, and the independent values are at the vertices. Interpolation
is linear on segments/triangles/tetrahedra and multilinear on quads/hexes.
Prisms and pyramids are also supported. A **degree of freedom** (DOF) is one
independent numerical value; its index must match its vertex index here.

`ValidateVertexSpace` checks that this representation fits the mesh. The mesh
uses one main element shape, though element sizes may differ, in dimension
1, 2 or 3. Its elements meet along whole matching edges/faces (**conforming**),
its geometry is straight-sided, and it is used by one process (**serial**).
The number of coordinate components can exceed the element dimension: a line
in 3D, for example, has dimension one but three coordinates per point. Up to
three coordinate components are supported. Higher-order, vector, constrained,
curved and parallel representations are unsupported by this mapping.

Construct native 2D MFEM meshes with edge generation enabled
(e.g. `MakeCartesian2D(nx, ny, type, true)`); file loading through `LoadMesh`
already enables it. Missing edge topology is rejected. Mixed volume elements are
deferred; different boundary face shapes on prisms/pyramids are supported.

## Arrays in the graph

For `N` points and `E` directed edges, node inputs have shape `[N, F_node]`,
edge inputs `[E, F_edge]`, and graph-wide inputs `[F_global]`. An `F` is the
number of input columns chosen by the physics example. A tensor is a numerical
array; `Assemble` takes AMS tensors and returns a graph that keeps its arrays alive.

Every MFEM edge (or volume segment in 1D) produces two adjacent directed edges, forward then reverse.
The connection array has shape `[2, E]`: sources in the first row and destinations
in the second. The geometry array has `D+1` columns, where `D` is coordinate dimension:
destination-minus-source displacements along each coordinate axis, then length.
`VertexGraph.dimension` records the element dimension and `.space_dimension`
records the number of coordinate components per point.
Coordinates have shape `[N,D]`. Thus 1D/2D/3D have 2/3/4 geometry columns
when their coordinate and volume dimensions match. The reverse edge negates the displacements.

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

Link the CMake target `ams_examples_mfem` and include `mfem/vertex_graph.hpp`;
the helpers are in namespace `ams::examples`. The [source
directory](../src/cpp/mfem/README.md) lists each implementation file.
For mesh generation from Python, [mfem_tools](../src/python/mfem_tools/README.md)
writes MFEM files using NumPy, without requiring Python MFEM bindings.

## Use the C++ geometry with your own physical inputs

For a one-, two- or three-dimensional mesh file, the following C++ statements
build the geometry and combine it with one input per node, edge and graph:

```cpp
#include "mfem/vertex_graph.hpp"

auto mesh = ams::examples::LoadMesh("mesh.mesh");
mfem::H1_FECollection collection(1, mesh->Dimension());
mfem::FiniteElementSpace space(mesh.get(), &collection);
ams::examples::VertexGraph topology(*mesh, space);
const int node_columns = 1;  // One physical input per mesh vertex.
const int edge_columns = 1;  // One physical input per directed connection.
const int global_columns = 1;  // One physical input for the whole mesh.
auto node_inputs = ams::AMSTensor::create<float>(
    {topology.nodes, node_columns}, {node_columns, 1}, ams::AMS_HOST);
auto edge_inputs = ams::AMSTensor::create<float>(
    {topology.edges, edge_columns}, {edge_columns, 1}, ams::AMS_HOST);
auto global_inputs = ams::AMSTensor::create<float>(
    {global_columns}, {1}, ams::AMS_HOST);
// Fill all input entries with your physical values before model evaluation.
auto graph = topology.Assemble(std::move(node_inputs), std::move(edge_inputs),
                               std::move(global_inputs));
```

This is the geometry part of an example, rather than a complete simulation.
The physics example chooses the physical columns, updates changing inputs,
computes reference answers and calls AMS. The heat builder still supplies
7 node columns, 4 edge columns and 2 global values, exactly as in its baseline;
common dimension support does not make the heat solver one- or three-dimensional.

For complete Python commands to make regular/random mesh files and campaigns,
see [mesh generation](mesh_generation.md). To check C++ graphs using those files,
see [interoperability tests](../tests/integration/README.md).
