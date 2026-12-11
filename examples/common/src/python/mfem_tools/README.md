# Create MFEM mesh files

These NumPy helpers create points and triangles without importing MFEM in Python. The C++ example later reads the resulting text file.

| File or directory | What it does |
| --- | --- |
| [__init__.py](__init__.py) | Identifies the mfem_tools package; mesh functions are imported from mfem_tools.mesh. |
| [mesh.py](mesh.py) | structured_square creates a triangular grid; write_mesh saves it; mesh_identity fingerprints its contents. |

See [make a mesh from Python](../../../docs/mfem_graphs.md#make-a-mesh-from-python)
for a complete command that writes a mesh file and uses it in a heat simulation.
