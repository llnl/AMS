# Copyright 2026 Lawrence Livermore National Security, LLC and other
# AMSLib Project Developers
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Create regularly spaced meshes on a unit interval, square or cube.

The cells option sets the number of grid cells along each axis. A cell can
remain a quadrilateral/hexahedron or be divided into triangles, tetrahedra,
prisms or pyramids; pyramids add a center point. The result contains point
locations, element connections and outside-side labels.
"""

from itertools import product

import numpy as np

from .geometry import _geometry
from .mesh import ElementBlock, MeshData
from .quality import _unit_boundary, mesh_quality


def _cell_counts(geometry, cells):
    """Return a list giving the number of grid cells along each coordinate axis.

    geometry determines how many axes are needed. Repeat an integer cells along
    all axes, or use its list/tuple entries in x/y/z order. Require positive
    integers and the correct number of axes; raise ValueError for invalid choices.
    """
    dimension = _geometry(geometry).dimension
    if dimension == 0:
        raise ValueError("point is boundary-only; choose a volume geometry")
    if type(cells) is int:
        counts = [cells] * dimension
    elif isinstance(cells, (list, tuple)):
        counts = list(cells)
    else:
        raise ValueError("cells must be a positive integer or axis-count list")
    if len(counts) != dimension or any(type(value) is not int or value < 1 for value in counts):
        raise ValueError(f"cells requires {dimension} positive integers")
    return counts


def structured_mesh(geometry, cells) -> MeshData:
    """Create a regular mesh of one element shape on a unit interval, square or cube.

    geometry chooses segment, triangle, quadrilateral, tetrahedron, hexahedron,
    prism or pyramid. cells is a positive integer repeated on each axis or a list
    of axis counts: cells=8 gives eight grid cells per axis; cells=[4, 8] gives
    four along x and eight along y. Each domain side has length one.

    Return MeshData containing coordinates, element connections, labeled outside
    pieces and the resolved grid settings. Every main element has label one;
    boundary labels identify the domain sides. Vertices are ordered x fastest,
    then y, then z. Triangle grids keep the baseline square splitting, outside-edge
    order/labels and MFEM file bytes.
    """
    counts = _cell_counts(geometry, cells)
    dimension = len(counts)
    points = [tuple(index / count for index, count in zip(reversed(indices), counts, strict=True))
              for indices in product(*(range(count + 1) for count in reversed(counts)))]
    strides = np.cumprod([1, *(count + 1 for count in counts[:-1])])

    def vertex(indices):
        """Return the point-array index for an integer grid position.

        indices supplies the grid coordinates in x/y/z order. The returned integer
        locates that point in the mesh's coordinate array.
        """
        return int(np.dot(indices, strides))

    rows = []
    for reversed_indices in product(*(range(count) for count in reversed(counts))):
        indices = tuple(reversed(reversed_indices))
        if dimension == 1:
            a = vertex(indices)
            rows.append((a, a + 1))
        elif dimension == 2:
            x, y = indices
            a, b, c, d = [vertex(item) for item in ((x, y), (x + 1, y), (x, y + 1), (x + 1, y + 1))]
            rows.extend(((a, b, d), (a, d, c)) if geometry == "triangle" else ((a, b, d, c),))
        else:
            x, y, z = indices
            cube = [vertex((x + dx, y + dy, z + dz)) for dx, dy, dz in
                    ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
                     (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1))]
            if geometry == "hexahedron":
                rows.append(cube)
            elif geometry == "tetrahedron":
                rows.extend(tuple(cube[index] for index in simplex) for simplex in _geometry("hexahedron").simplices)
            elif geometry == "prism":
                rows.extend(tuple(cube[index] for index in local) for local in ((0, 1, 2, 4, 5, 6), (0, 2, 3, 4, 6, 7)))
            else:
                cube.append(len(points))
                points.append(tuple((index + 0.5) / count for index, count in zip(indices, counts, strict=True)))
                rows.extend(tuple(cube[index] for index in local) for local in
                            ((0, 1, 2, 3, 8), (0, 4, 5, 1, 8), (1, 5, 6, 2, 8),
                             (2, 6, 7, 3, 8), (3, 7, 4, 0, 8), (7, 6, 5, 4, 8)))
    mesh = MeshData(np.asarray(points, dtype=np.float64),
                    ElementBlock(geometry, np.asarray(rows, dtype=np.int64), np.ones(len(rows), dtype=np.int64)), [],
                    {"kind": "structured", "geometry": geometry, "cells": counts})
    if dimension == 2:
        nx, ny = counts
        boundary = []
        # Preserve the original interleaved order on square grids.
        for i in range(max(counts)):
            if i < nx:
                boundary.append((1, vertex((i, 0)), vertex((i + 1, 0))))
            if i < ny:
                boundary.append((2, vertex((nx, i)), vertex((nx, i + 1))))
            if i < nx:
                boundary.append((3, vertex((i + 1, ny)), vertex((i, ny))))
            if i < ny:
                boundary.append((4, vertex((0, i + 1)), vertex((0, i))))
        values = np.asarray(boundary, dtype=np.int64)
        mesh.boundary = [ElementBlock("segment", values[:, 1:], values[:, 0])]
    else:
        mesh.boundary = _unit_boundary(mesh)
    mesh_quality(mesh)
    return mesh
