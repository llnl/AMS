# Copyright 2026 Lawrence Livermore National Security, LLC and other
# AMSLib Project Developers
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Describe the corners, edges and faces of each supported element shape.

A connectivity row lists an element's corners in MFEM's reference order.
These private tables use local corner numbers within one element, and give
the MFEM file number for each shape. They follow MFEM fem/geom.hpp and
fem/geom.cpp (Geometry::Constants). The segment/triangle/tetrahedron pieces
listed in simplices describe how quality checks measure a cell's size.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class _Geometry:
    """Hold one shape's MFEM number, dimension, corner count and connections.

    edges lists local corner pairs; facets lists endpoint/edge/face shapes and
    local corners. simplices lists the segment/triangle/tetrahedron pieces used
    for length/area/volume checks. These numbers describe geometry, not physics.
    """

    number: int
    dimension: int
    vertices: int
    edges: tuple
    facets: tuple
    simplices: tuple


_GEOMETRIES = {
    "point": _Geometry(
        number=0,
        dimension=0,
        vertices=1,
        edges=(),
        facets=(),
        simplices=(),
    ),
    "segment": _Geometry(
        number=1,
        dimension=1,
        vertices=2,
        edges=(
            (0, 1),
        ),
        facets=(
            ("point", (0,)),
            ("point", (1,)),
        ),
        simplices=(
            (0, 1),
        ),
    ),
    "triangle": _Geometry(
        number=2,
        dimension=2,
        vertices=3,
        edges=(
            (0, 1),
            (1, 2),
            (2, 0),
        ),
        facets=(
            ("segment", (0, 1)),
            ("segment", (1, 2)),
            ("segment", (2, 0)),
        ),
        simplices=(
            (0, 1, 2),
        ),
    ),
    "quadrilateral": _Geometry(
        number=3,
        dimension=2,
        vertices=4,
        edges=(
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 0),
        ),
        facets=(
            ("segment", (0, 1)),
            ("segment", (1, 2)),
            ("segment", (2, 3)),
            ("segment", (3, 0)),
        ),
        simplices=(
            (0, 1, 2),
            (0, 2, 3),
        ),
    ),
    "tetrahedron": _Geometry(
        number=4,
        dimension=3,
        vertices=4,
        edges=(
            (0, 1),
            (0, 2),
            (0, 3),
            (1, 2),
            (1, 3),
            (2, 3),
        ),
        facets=(
            ("triangle", (1, 2, 3)),
            ("triangle", (0, 3, 2)),
            ("triangle", (0, 1, 3)),
            ("triangle", (0, 2, 1)),
        ),
        simplices=(
            (0, 1, 2, 3),
        ),
    ),
    "hexahedron": _Geometry(
        number=5,
        dimension=3,
        vertices=8,
        edges=(
            (0, 1),
            (1, 2),
            (3, 2),
            (0, 3),
            (4, 5),
            (5, 6),
            (7, 6),
            (4, 7),
            (0, 4),
            (1, 5),
            (2, 6),
            (3, 7),
        ),
        facets=(
            ("quadrilateral", (3, 2, 1, 0)),
            ("quadrilateral", (0, 1, 5, 4)),
            ("quadrilateral", (1, 2, 6, 5)),
            ("quadrilateral", (2, 3, 7, 6)),
            ("quadrilateral", (3, 0, 4, 7)),
            ("quadrilateral", (4, 5, 6, 7)),
        ),
        simplices=(
            (0, 1, 2, 6),
            (0, 2, 3, 6),
            (0, 3, 7, 6),
            (0, 7, 4, 6),
            (0, 4, 5, 6),
            (0, 5, 1, 6),
        ),
    ),
    "prism": _Geometry(
        number=6,
        dimension=3,
        vertices=6,
        edges=(
            (0, 1),
            (1, 2),
            (2, 0),
            (3, 4),
            (4, 5),
            (5, 3),
            (0, 3),
            (1, 4),
            (2, 5),
        ),
        facets=(
            ("triangle", (0, 2, 1)),
            ("triangle", (3, 4, 5)),
            ("quadrilateral", (0, 1, 4, 3)),
            ("quadrilateral", (1, 2, 5, 4)),
            ("quadrilateral", (2, 0, 3, 5)),
        ),
        simplices=(
            (0, 1, 2, 3),
            (1, 4, 2, 3),
            (2, 4, 5, 3),
        ),
    ),
    "pyramid": _Geometry(
        number=7,
        dimension=3,
        vertices=5,
        edges=(
            (0, 1),
            (1, 2),
            (3, 2),
            (0, 3),
            (0, 4),
            (1, 4),
            (2, 4),
            (3, 4),
        ),
        facets=(
            ("quadrilateral", (3, 2, 1, 0)),
            ("triangle", (0, 1, 4)),
            ("triangle", (1, 2, 4)),
            ("triangle", (2, 3, 4)),
            ("triangle", (3, 0, 4)),
        ),
        simplices=(
            (0, 1, 2, 4),
            (0, 2, 3, 4),
        ),
    ),
}
_BY_NUMBER = {value.number: name for name, value in _GEOMETRIES.items()}


def _geometry(name):
    """Return the shape description for a supported name such as "triangle".

    name is a geometry string. Return its _Geometry record or raise ValueError
    with the supported names if the requested shape is unknown.
    """
    if not isinstance(name, str) or name not in _GEOMETRIES:
        supported = ", ".join(_GEOMETRIES)
        raise ValueError(f"Unknown geometry {name!r}; choose from {supported}")
    return _GEOMETRIES[name]
