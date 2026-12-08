# Copyright 2026 Lawrence Livermore National Security, LLC and other
# AMSLib Project Developers
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Create the points and triangles that describe a square simulation area.

A mesh divides an area into small pieces. Here those pieces are triangles,
and their corners are points called vertices. MFEM is the numerical library
that reads this mesh for a numerical simulation. This file creates
the mesh, saves it in MFEM's text format, and gives it a content identifier.
"""

import hashlib
from pathlib import Path

import numpy as np


def structured_square(cells: int):
    """Create a unit square divided into a regular grid of triangles.

    ``cells`` is the number of square cells along each side. Each cell is
    split into two triangles; cells=2 produces 9 points and 8 triangles.
    Return coordinates, triangle corner indices, and outside-edge records.
    Each outside-edge record contains a side label and two point indices.
    """
    if type(cells) is not int or cells < 2:
        raise ValueError("cells must be an integer >= 2")
    points = np.array([(x / cells, y / cells) for y in range(cells + 1) for x in range(cells + 1)])
    triangles = []
    boundary = []
    for y in range(cells):
        for x in range(cells):
            a = y * (cells + 1) + x
            b, c, d = a + 1, a + cells + 1, a + cells + 2
            triangles.extend([(a, b, d), (a, d, c)])
    for i in range(cells):
        boundary.extend(
            [
                (1, i, i + 1),
                (2, i * (cells + 1) + cells, (i + 1) * (cells + 1) + cells),
                (3, cells * (cells + 1) + i + 1, cells * (cells + 1) + i),
                (4, (i + 1) * (cells + 1), i * (cells + 1)),
            ]
        )
    return points, np.asarray(triangles, dtype=np.int64), boundary


def mesh_identity(points, triangles, boundary) -> str:
    """Return a text identifier for these mesh coordinates and connections.

    The inputs are the three outputs of structured_square. Identical
    arrays have the same identifier even if their files have moved.
    Changing a coordinate, triangle, or outside-edge label changes it.
    """
    digest = hashlib.sha256()
    for array, dtype in [(points, "<f8"), (triangles, "<i8"), (boundary, "<i8")]:
        values = np.asarray(array, dtype=dtype)
        digest.update(str(values.shape).encode())
        digest.update(values.tobytes())
    return digest.hexdigest()


def write_mesh(path: Path, points, triangles, boundary):
    """Save points, triangles, and outside edges in a file MFEM can read.

    ``path`` is the destination file. ``points`` contains x/y coordinates;
    ``triangles`` contains three point indices per triangle; ``boundary``
    contains a side label and two point indices per outside edge.
    Reject invalid coordinates or triangles with zero/negative area.
    The destination's parent directory must already exist.
    """
    points = np.asarray(points)
    triangles = np.asarray(triangles)
    a, b, c = points[triangles[:, 0]], points[triangles[:, 1]], points[triangles[:, 2]]
    signed = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    if not np.isfinite(points).all() or np.any(signed <= 0):
        raise ValueError("Mesh requires finite coordinates and positively oriented triangles")
    lines = ["MFEM mesh v1.0", "", "dimension", "2", "", "elements", str(len(triangles))]
    lines.extend(f"1 2 {a} {b} {c}" for a, b, c in triangles)
    lines.extend(["", "boundary", str(len(boundary))])
    lines.extend(f"{attribute} 1 {a} {b}" for attribute, a, b in boundary)
    lines.extend(["", "vertices", str(len(points)), "2"])
    lines.extend(f"{x:.17g} {y:.17g}" for x, y in points)
    Path(path).write_text("\n".join(lines) + "\n")
