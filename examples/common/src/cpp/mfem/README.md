# MFEM meshes and graph inputs

A mesh represents a domain with points and elements. These helpers expose its points and connections to a learned model; the consuming example supplies physical values.

| File or directory | What it does |
| --- | --- |
| [mesh.hpp](mesh.hpp) | Declares mesh loading/refinement, supported-space validation, and selection of fixed-value vertices. |
| [mesh.cpp](mesh.cpp) | Reads or creates a mesh and implements those checks and boundary masks. |
| [field_sampling.hpp](field_sampling.hpp) | Defines a scalar function of position and declares evaluation at mesh points. |
| [field_sampling.cpp](field_sampling.cpp) | Returns one sampled value per mesh vertex. |
| [p1_vertex_graph.hpp](p1_vertex_graph.hpp) | Declares the stored coordinates, shared directed connections, geometry, and graph assembly API. |
| [p1_vertex_graph.cpp](p1_vertex_graph.cpp) | Writes connections into an AMS tensor once and shares it with assembled graphs while moving caller-supplied feature arrays into them. |
