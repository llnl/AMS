# Copyright 2026 Lawrence Livermore National Security, LLC and other
# AMSLib Project Developers
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Check Python mesh files with the independent MFEM C++ reader/graph builder.

Run from a compute-node shell with --graph-binary pointing to the compiled
shared test_mfem_graph. The test creates temporary regular meshes of all seven
volume geometries and random simplices in 1D/2D/3D. Optional --heat-binary
also checks that 1D/3D meshes fail cleanly before heat output is created.
"""

import argparse
import subprocess
import tempfile
from pathlib import Path

from mfem_tools import random_mesh, structured_mesh, write_mesh


def main():
    """Write small meshes, validate their C++ graphs and check heat dimension errors."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph-binary", type=Path, required=True)
    parser.add_argument("--heat-binary", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        geometries = ("segment", "triangle", "quadrilateral", "tetrahedron", "hexahedron", "prism", "pyramid")
        meshes = [(name, structured_mesh(name, 2)) for name in geometries]
        meshes.extend((f"random{dimension}", random_mesh(dimension, 16, 11)) for dimension in (1, 2, 3))
        for name, mesh in meshes:
            path = root / f"{name}.mesh"
            write_mesh(path, mesh)
            subprocess.run([str(args.graph_binary.resolve()), str(path)], check=True)
            if args.heat_binary is not None and mesh.dimension != 2:
                output = root / f"heat-{name}"
                result = subprocess.run([str(args.heat_binary.resolve()), "--mode", "reference", "--mesh", str(path),
                                         "--output-dir", str(output)], capture_output=True, text=True, check=False)
                assert result.returncode == 1, result.stderr
                assert "two-dimensional mesh" in result.stderr, result.stderr
                assert not output.exists()
    print("Python/MFEM interoperability and heat dimension checks passed")


if __name__ == "__main__":
    main()
