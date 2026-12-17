# MFEM meshes and graph inputs

A mesh represents a domain with points and elements. These helpers expose its points and connections to a learned model; the consuming example supplies physical values.

| File or directory | What it does |
| --- | --- |
| [mesh.hpp](mesh.hpp) | Declares functions to read/create meshes, divide their elements into smaller pieces, check that the solver stores one value per point, and mark points whose values are fixed. |
| [mesh.cpp](mesh.cpp) | Implements those functions and rejects unsupported meshes or numerical representations. |
| [field_sampling.hpp](field_sampling.hpp) | Defines a scalar function of position and declares evaluation at mesh points. |
| [field_sampling.cpp](field_sampling.cpp) | Returns one sampled value per mesh vertex. |
| [vertex_graph.hpp](vertex_graph.hpp) | Declares VertexGraph, which stores point locations, connections, distances and outside-boundary flags, and combines them with physical inputs for AMS. |
| [vertex_graph.cpp](vertex_graph.cpp) | Reads those connections from MFEM and assembles the AMS input graph. Mesh connections are shared between graphs; each graph keeps the supplied physical input arrays alive. |

See [MFEM graphs](../../../docs/mfem_graphs.md) for input/output shapes and a
C++ usage example. The heat solver keeps its 2D feature definitions; other
examples can supply their own physical values using the same geometry helpers.
