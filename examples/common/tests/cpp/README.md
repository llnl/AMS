# Check C++ mesh tools

CMake builds these checks when BUILD_TESTING=ON. Run them inside a compute-node allocation after building the heat example.

| File or directory | What it does |
| --- | --- |
| [test_mfem_graph.cpp](test_mfem_graph.cpp) | Checks edge directions, geometry, boundary masks, samples, and unsupported spaces. Also checks that assembled graphs share connections, keep them alive after the helper dies, and release them after the last graph dies. |

```bash
ctest --test-dir examples/heat_equation/build --output-on-failure -R '^examples_mfem_graph$'
```
