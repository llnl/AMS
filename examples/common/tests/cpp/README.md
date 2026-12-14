# Check C++ mesh tools

CMake builds these checks when BUILD_TESTING=ON. Run them inside a compute-node allocation after building the heat example.

| File or directory | What it does |
| --- | --- |
| [test_mfem_graph.cpp](test_mfem_graph.cpp) | Checks all seven native MFEM volume shapes, dimension-dependent coordinates/displacements/lengths, boundary masks, field samples, and rejection of higher-order/vector spaces. An optional mesh-file argument checks Python-generated geometry. Also checks that assembled graphs share connections, keep them alive after the helper dies, and release them after the last graph dies. |

```bash
ctest --test-dir examples/heat_equation/build --output-on-failure -R '^examples_mfem_graph$'
```

To check one file after building, use a compute-node shell:

```bash
examples/heat_equation/build/common/test_mfem_graph path/to/mesh.mesh
```

The [interoperability test](../integration/README.md) supplies files for every
shape and random 1D/2D/3D meshes. This checks both file compatibility and graphs.
