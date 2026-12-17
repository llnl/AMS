# Check Python mesh files with MFEM

These checks create small mesh files in Python and read them with the actual
MFEM C++ library. They verify that independent implementations agree about
vertex order, directed connections, geometry and boundary flags. With the heat
binary supplied, they also check clean rejection of 1D/3D inputs before output
creation. They do not measure surrogate accuracy.

| File | What it does |
| --- | --- |
| [check_meshes.py](check_meshes.py) | Creates regular meshes of all seven volume shapes and seeded random simplices in 1D/2D/3D, then runs the compiled shared graph checker on every file. Optionally checks heat dimension errors. Temporary meshes are removed on completion. |

After [building heat](../../../heat_equation/README.md#prepare-the-software),
run from the repository root inside a compute-node allocation:

```bash
python3 examples/common/tests/integration/check_meshes.py \
  --graph-binary examples/heat_equation/build/common/test_mfem_graph \
  --heat-binary examples/heat_equation/build/heat_equation
```

The command fails on the first rejected graph or incorrect heat behavior. On
success it prints that interoperability and heat dimension checks passed.
`--heat-binary` is optional for users building only the common C++ library.
The complete [heat validation script](../../../heat_equation/tests/integration/README.md)
includes these checks before its CPU/GPU workflow tests.
