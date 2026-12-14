# Make meshes for numerical examples

A **mesh** represents a region using points and small connected pieces called
**elements**. A segment represents part of a line, a triangle or quadrilateral
part of a surface, and a tetrahedron, hexahedron, prism or pyramid part of a
volume. The example's numerical solver computes physical values on this mesh.
A surrogate model learns to predict those values from recorded solver examples.

The shared `mfem_tools` package creates and checks geometry. The heat example
chooses its temperature inputs, solver, and learning commands. Its solver uses
2D triangles or quadrilaterals. The shared tools also support 1D and 3D meshes
for other physics examples.

## Create one mesh file

Install `examples/common` in a Python environment with setuptools, NumPy and
SciPy. If dependencies are already installed, retain `--no-deps`:

```bash
python3 -m pip install --no-build-isolation --no-deps -e examples/common
```

Run mesh generation and numerical validation in your compute-node allocation.
From the repository root, create a triangular unit-square mesh:

```bash
python3 - <<'PYTHON'
from pathlib import Path
from mfem_tools import structured_mesh, mesh_quality, write_mesh

mesh = structured_mesh("triangle", 8)
output = Path("examples/heat_equation/runs/grid8.mesh")
output.parent.mkdir(parents=True, exist_ok=True)
write_mesh(output, mesh)
print("Vertices:", len(mesh.coordinates))
print("Elements:", len(mesh.elements.connectivity))
print("Quality:", mesh_quality(mesh))
print("File:", output)
PYTHON
```

Eight square cells along each axis produce 81 points and 128 triangles, with
two triangles per cell. The unit square runs from zero to one on both axes.
The result is an MFEM text file containing coordinates, element connections,
and labeled outside edges. With the [heat program built](../../heat_equation/README.md#prepare-the-software), run:

```bash
examples/heat_equation/build/heat_equation --mode reference \
  --mesh examples/heat_equation/runs/grid8.mesh \
  --output-dir examples/heat_equation/runs/grid8_reference
```

The new output directory contains the mesh, final temperatures and summary.
`reference` asks AMS to obtain every temperature change from the numerical solver.

## Read, save and identify a mesh

```bash
python3 - <<'PYTHON'
from mfem_tools import read_mesh, write_mesh, mesh_identity
mesh = read_mesh("examples/heat_equation/runs/grid8.mesh")
write_mesh("examples/heat_equation/runs/grid8_copy.mesh", mesh)
print(mesh_identity(mesh))
print(mesh.elements.geometry, mesh.coordinates.shape)
PYTHON
```

The identifier is a text fingerprint of coordinates, element connections and
element/boundary labels. Moving the file or renumbering its vertices/elements
does not change it. Changing coordinates, labels or connections does. It keeps
the reference edges/faces of quads and hexes, rather than treating every ordering
of their corners as the same connections. Coordinates compare exactly. Generation
metadata and file locations do not contribute. Existing stored heat corpora and
checkpoints stay readable; new corpora use this identifier, which is independent
of vertex and element numbering.

`read_mesh` accepts MFEM mesh v1.0 files with one main element shape, straight
geometry, and no division across parallel processes. The API calls the main
elements **volume** elements, including segments in 1D and triangles in 2D;
their endpoints/edges/faces on the outside form the boundary. Comments and blank
lines are allowed. Curved `nodes` sections, nonconforming/parallel sections and
mixed volume geometries produce errors. A nonconforming mesh has connections
that do not meet along whole matching edges or faces.
The reader/writer check geometry and connectivity, with no minimum size policy
beyond positivity; `mesh_quality` additionally applies your size/shape limits.
They preserve labels. The writer uses 17 significant digits for coordinates.
Metadata is kept in campaign inventories, rather than added to the MFEM file.

## Choose element shapes and grid dimensions

`structured_mesh(geometry, cells)` covers a unit interval, square or cube.
An integer repeats the same grid count along each axis; a list specifies
counts in x/y/z order. Counts must be positive integers.

| Geometry | Dimension | Example | Elements per grid cell |
| --- | --- | --- | --- |
| `segment` | 1 | `structured_mesh("segment", 8)` | 1 |
| `triangle` | 2 | `structured_mesh("triangle", [4, 8])` | 2 |
| `quadrilateral` | 2 | `structured_mesh("quadrilateral", [4, 8])` | 1 |
| `tetrahedron` | 3 | `structured_mesh("tetrahedron", [2, 3, 4])` | 6 |
| `hexahedron` | 3 | `structured_mesh("hexahedron", [2, 3, 4])` | 1 |
| `prism` | 3 | `structured_mesh("prism", [2, 3, 4])` | 2 |
| `pyramid` | 3 | `structured_mesh("pyramid", [2, 3, 4])` | 6, with one additional center vertex |

Here is a complete 3D file example, for use with another physics solver:

```bash
python3 - <<'PYTHON'
from mfem_tools import structured_mesh, mesh_quality, write_mesh
mesh = structured_mesh("prism", [2, 3, 4])
write_mesh("prisms.mesh", mesh)
print(mesh_quality(mesh))
PYTHON
```

Vertices follow x fastest, then y, then z. All generated volume elements have
label one. Boundary labels identify sides so a solver can choose which outside
values to fix:

| Domain | Labels |
| --- | --- |
| Interval | x=0: 1; x=1: 2 |
| Square | y=0: 1; x=1: 2; y=1: 3; x=0: 4 |
| Cube | z=0: 1; y=0: 2; x=1: 3; y=1: 4; x=0: 5; z=1: 6 |

Cube labels follow MFEM's Cartesian convention. A prism's exterior uses
triangle and quadrilateral blocks. Supporting different boundary shapes does
not imply support for different volume shapes in one mesh.

## Create irregular simplex meshes

Random meshes vary the interior points while keeping the boundary covered.
A **seed** chooses a reproducible sequence of random numbers. In 1D the points
are sorted and joined by segments. In 2D/3D SciPy's Delaunay algorithm joins
points into triangles/tetrahedra. Segments, triangles and tetrahedra are the
simplest element shapes in their respective dimensions, called **simplices**.

```bash
python3 - <<'PYTHON'
from pathlib import Path
from mfem_tools import random_mesh, mesh_quality, write_mesh
output = Path("examples/heat_equation/runs/random.mesh")
output.parent.mkdir(parents=True, exist_ok=True)
mesh = random_mesh(2, interior_points=64, seed=11)
write_mesh(output, mesh)
print(mesh_quality(mesh))
print(mesh.metadata)
PYTHON
```

This requests exactly 64 points **inside** the unit square, in addition to
regular boundary points. `random_mesh(1, 64, 11)` makes segments;
`random_mesh(3, 64, 11)` makes tetrahedra. Those dimensions are common mesh
infrastructure, and cannot be passed to the 2D heat program.

| Option | Default | Meaning |
| --- | --- | --- |
| `sampling` | `"poisson_disk"` | Reject new interior points too close to accepted/boundary points. `"uniform"` draws points without a separation check. |
| `boundary_resolution` | `ceil(interior_points ** (1/dimension))` | Segments per side in 2D/3D; 1D always uses the two endpoints. |
| `separation_factor` | `0.6` | Minimum point distance divided by interior spacing, for Poisson-disk sampling. |
| `clearance_factor` | `0.05` | Minimum distance from a domain side divided by interior spacing. |
| `max_attempts` | `5` | Maximum independent sampling/triangulation attempts. |
| `max_candidates_per_point` | `1000` | Candidate budget per attempt is this value times the requested interior count. |
| `quality_limits` | `None` | Default minimum element measure is `1e-12`; optional shape limits are disabled. |

Interior spacing is `interior_points ** (-1/dimension)`, a length estimate for
that many points in a unit domain. Boundary clearance is measured perpendicular
to a side. Poisson-disk separation is Euclidean distance to accepted points.
Uniform sampling still applies clearance. No attempt silently reduces the point
count, changes sampling, or relaxes your quality limits. Too-demanding settings
produce a bounded failure describing the last problem.

Each attempt uses an independent stream from `SeedSequence([seed, attempt])`.
Metadata records resolved options, the successful zero-based attempt, candidate
count and NumPy/SciPy versions. Identical calls in the same environment reproduce
the mesh; different SciPy/Qhull versions may choose different triangulations.
Delaunay cells with zero area or volume can be removed only when the remaining
mesh uses all intended points, has a complete boundary and covers the full unit
domain. A zero-sized cell is collapsed, so it cannot represent part of the region.

## Read quality reports and apply limits

`mesh_quality(mesh)` checks that elements join correctly, match the outside
boundary, and have positive lengths, areas or volumes. It returns a dictionary
of sizes and shapes, or raises `ValueError` for invalid connections/geometry or
an exceeded limit. The function leaves the mesh arrays unchanged.

A **facet** is an element's endpoint, edge or face in 1D, 2D or 3D. One adjoining
element means an outside facet, which must appear exactly once in the boundary.
Two adjoining elements mean an internal connection. More than two is a
**nonmanifold** connection and is rejected. Invalid vertex indices, unused or
repeated vertices, repeated cells, and missing/extra outside pieces are also
rejected. Positive **signed** size means the corners follow the expected order;
zero means a collapsed element and negative means the opposite corner order.

The result describes geometry, not prediction error or numerical accuracy:

| Result | Meaning |
| --- | --- |
| `vertices`, `elements`, `boundary_facets` | Numbers of points, volume pieces and outside pieces. |
| `dimension`, `geometry` | The volume dimension and element shape. |
| `total_measure`, `min_measure` | Sum/minimum of element lengths, areas or volumes. Quads, hexes, prisms and pyramids are measured by adding the sizes of prescribed triangle/tetrahedron pieces. |
| `max_edge_ratio` | Largest, over all cells, of longest/shortest reference edge length. |
| `min_angle_degrees` | Smallest triangle corner angle or tetrahedron interior dihedral angle (between faces); simplex meshes only. |
| `max_radius_ratio` | Largest `R/(dimension*r)`, where R is the radius of the circle/sphere through all vertices (circumradius) and r is the radius of the largest circle/sphere inside the element (inradius). Triangle/tetrahedron meshes only. One means an equilateral triangle or regular tetrahedron; larger values mean more distortion. |

2D polygons must have no inward corners (**convex**) and list their corners
counterclockwise. 3D cells must have no inward indentations and flat (**planar**)
faces. Each prescribed tetrahedron piece must have positive signed volume.
These geometric checks do not guarantee solver accuracy or detect every overlap
between unrelated cells.

For example, request an explicit shape limit during generation:

```python
from mfem_tools import random_mesh, mesh_quality
mesh = random_mesh(2, 64, 11, quality_limits={"max_edge_ratio": 100})
print(mesh_quality(mesh, limits={"max_edge_ratio": 100}))
```

You can also set `min_measure`, `min_angle_degrees` or `max_radius_ratio`.
Angle/radius limits on nonsimplex meshes produce an error instead of being
ignored. Tight limits may exhaust all attempts; increase sampling/boundary
resolution or choose limits appropriate to your solver after inspecting reports.

## Describe a training campaign

A **campaign** is a collection of simulations on chosen meshes. Keep entire
meshes in separate training, validation and test groups: training changes model
weights, validation selects a model, and testing measures its error on held-out
examples. Disjoint seeds help make these groups different; canonical identifiers
check the actual geometry too.

The heat configuration accepts original integer grid sizes and these objects:

```json
{
  "meshes": {
    "train": [{"kind": "random", "dimension": 2, "interior_points": [64, 128], "seeds": [11, 12]}],
    "validation": [{"kind": "random", "dimension": 2, "interior_points": [64, 128], "seeds": [21]}],
    "test": [{"kind": "structured", "geometry": "quadrilateral", "cells": [8, 8]}]
  },
  "steps": 20,
  "dt": 0.01,
  "conductivity": 1.0,
  "source": "none"
}
```

The train request expands to four meshes, ordered (64,11), (64,12), (128,11),
(128,12). Validation has two; testing has one quadrilateral grid. Random objects
accept the controls above, with `seeds` instead of one `seed`. Structured objects
accept `geometry`, `cells` and optional `quality_limits`. To supply your own
file, use `{"kind":"file","path":"meshes/example.mesh"}` with optional
`quality_limits`. A relative file path is relative to the configuration file.

`expand_mesh_specs(specifications)` returns normalized individual requests
without generating geometry. The heat workflow creates every mesh, checks its
shape and supported dimension, and rejects matching mesh IDs across splits
**before starting any heat solve or creating the corpus directory**. It writes
normalized copies of supplied meshes into the corpus, so moving the corpus does
not require the original input files. Inventory rows retain generation settings
and quality reports. Existing corpus format and heat columns remain unchanged.

For complete record/train/evaluate/export/run commands and a tiny campaign,
continue with [heat data generation](../../heat_equation/docs/generate_data.md).
For C++ coordinate/connection arrays, see [MFEM graphs](mfem_graphs.md).
