# Create and inspect simulation meshes

A mesh divides a physical region into elements connected at points called
vertices. These tools create meshes, save/read MFEM files, identify matching
meshes, and check their shapes. They supply geometry for different physics
examples; they do not compute temperatures or train a model.

Start with the [mesh generation walkthrough](../../../docs/mesh_generation.md).
Python MFEM bindings are unnecessary; NumPy and SciPy are required.

| File | What it contains |
| --- | --- |
| [__init__.py](__init__.py) | Public imports for the mesh containers and functions below. |
| [mesh.py](mesh.py) | `ElementBlock` and `MeshData` hold coordinates, connections and labels; `read_mesh`/`write_mesh` read/save MFEM files; `mesh_identity` recognizes equivalent mesh contents. |
| [structured.py](structured.py) | `structured_mesh` creates regular grids on a unit interval, square or cube, using the chosen element shape. |
| [delaunay.py](delaunay.py) | `random_mesh` chooses random interior points and joins them into segments, triangles or tetrahedra on a unit interval, square or cube. A seed selects a reproducible point sequence. |
| [quality.py](quality.py) | `mesh_quality` checks that elements join correctly and match the outside boundary, then reports their sizes and shapes. Optional limits reject elements that are too small or distorted. |
| [campaign.py](campaign.py) | `expand_mesh_specs` turns compact mesh lists into individual requests, such as every requested point-count/seed combination. |
| [geometry.py](geometry.py) | Private tables listing each shape's corners, edges, faces and MFEM file number. |

```python
from mfem_tools import structured_mesh, mesh_quality, write_mesh
mesh = structured_mesh("quadrilateral", [4, 8])
print(mesh_quality(mesh))
write_mesh("grid.mesh", mesh)
```

This makes 32 quadrilaterals on the unit square, with 45 vertices. All volume
elements have material label one. The four outside sides have boundary labels
one through four. `grid.mesh` contains the coordinates and labeled connections.

`MeshData.coordinates` has shape `[vertices, dimension]` and float64 values.
`mesh.elements` is one `ElementBlock`: a geometry name, int64 connectivity rows
and one int64 attribute (positive label) per row. A connectivity row lists the
indices of an element's corners in `mesh.coordinates`; for example, `[0, 1, 2]`
joins the first three points into a triangle. A label groups elements by material
region or boundary condition; it does not set a temperature. `mesh.boundary` is a list of
blocks; prisms can have both triangle and quadrilateral boundary faces. Pyramids
have both face shapes as reference cells; a generated cube made of pyramids has
only quadrilateral faces on its outside. `mesh.metadata` records generation
settings; it is separate from MFEM file contents.

Existing arrays with the required types are retained. Mutating them changes the
mesh, so call `mesh_quality` again after an edit and recompute its identity.
The main elements must all have one shape. The API calls these **volume** elements,
including line segments in 1D and triangles/quadrilaterals in 2D. Their outside
pieces are endpoints in 1D, edges in 2D or faces in 3D; these are called **facets**.
Connections must meet along whole matching pieces. Curved geometry, extra points
used to describe higher-order geometry, and parallel mesh files are unsupported.
Python meshes have matching
volume and coordinate dimensions; C++ graph coordinates can also describe
embedded meshes. For 3D quality checks, cells must have flat faces and no inward
indentations (planar faces and convex cells). See the guide for metric definitions
and generation defaults.
