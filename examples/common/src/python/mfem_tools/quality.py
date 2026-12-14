# Copyright 2026 Lawrence Livermore National Security, LLC and other
# AMSLib Project Developers
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Check that mesh pieces join correctly and report their sizes and shapes.

A mesh represents a region with connected pieces called elements. This file
checks their vertex indices, shared connections, outside boundaries and sizes.
It also reports stretching and, for triangles/tetrahedra, angles and distortion.
An element's endpoint, edge or face is called a facet in 1D, 2D or 3D.
For 3D cells, these checks require flat faces and no inward indentations.
"""

import math
from collections import defaultdict

import numpy as np

from .geometry import _geometry
from .mesh import ElementBlock, MeshData


def _facet_key(kind, row):
    """Return a matching identifier for the same endpoint, edge or face.

    kind names its shape; row lists its vertex indices. The returned pair contains
    the shape and sorted indices, so neighboring elements can identify their shared
    piece even when they list its vertices in a different order.
    """
    return kind, tuple(sorted(map(int, row)))


def _facet_edges(kind, row):
    """Return the vertex pairs forming the edges of a segment or face.

    kind selects the shape and row supplies its vertex indices. Return sorted
    pairs, ignoring each edge's direction; a point has no edges and returns []. For a quadrilateral, these pairs record
    which corners are neighbors, rather than just which corners are present.
    """
    return sorted(tuple(sorted(int(row[i]) for i in edge)) for edge in _geometry(kind).edges)


def _facets(mesh):
    """Collect the endpoints, edges or faces belonging to each mesh element.

    mesh supplies the element shape and vertex connections. Return a dictionary
    from each facet identifier to the lists of vertices supplied by its adjoining
    elements. One adjoining element means an outside boundary; two means an
    internal connection. Reject repeated elements, more than two elements at a
    facet, or inconsistent connections/directions on a shared facet.
    """
    facets = defaultdict(list)
    seen = set()
    endpoint_signs = defaultdict(list)
    for row in mesh.elements.connectivity:
        key = tuple(sorted(map(int, row)))
        if key in seen:
            raise ValueError("Duplicate volume element")
        seen.add(key)
        for kind, local in _geometry(mesh.elements.geometry).facets:
            face = row[list(local)]
            key = _facet_key(kind, face)
            facets[key].append(face)
            if kind == "point":
                endpoint_signs[key].append(-1 if local[0] == 0 else 1)
    for (kind, vertices), rows in facets.items():
        if len(rows) > 2:
            raise ValueError("Nonmanifold facet belongs to more than two elements")
        if len(rows) == 2 and _facet_edges(kind, rows[0]) != _facet_edges(kind, rows[1]):
            raise ValueError("Shared facet has inconsistent vertex connections")
        if len(rows) == 2:
            if kind == "point":
                opposite = sum(endpoint_signs[(kind, vertices)]) == 0
            elif kind == "segment":
                opposite = np.array_equal(rows[0], rows[1][::-1])
            else:
                opposite = any(np.array_equal(rows[0], np.roll(rows[1][::-1], shift)) for shift in range(len(rows[0])))
            if not opposite:
                raise ValueError("Shared facets must have opposite outward orientation")
    return facets


def _unit_boundary(mesh):
    """Return labeled outside endpoints, edges or faces of a unit-domain mesh.

    mesh covers an interval, square or cube whose coordinates run from zero to
    one. Find the pieces belonging to only one element and group them into
    ElementBlock objects by shape. Reject an outside piece that does not lie on
    exactly one domain side. Labels name sides; they do not set physical values.

    Interval labels are x=0: 1 and x=1: 2. Square labels are bottom/right/top/left:
    1/2/3/4. Cube labels follow MFEM: z=0, y=0, x=1, y=1, x=0, z=1: 1/2/3/4/5/6.
    """
    grouped = {}
    sides = {1: ((0, 0, 1), (0, 1, 2)),
             2: ((1, 0, 1), (0, 1, 2), (1, 1, 3), (0, 0, 4)),
             3: ((2, 0, 1), (1, 0, 2), (0, 1, 3), (1, 1, 4), (0, 0, 5), (2, 1, 6))}
    for (kind, _), rows in _facets(mesh).items():
        if len(rows) != 1:
            continue
        face = rows[0]
        points = mesh.coordinates[face]
        labels = [label for axis, value, label in sides[mesh.dimension]
                  if np.all(np.abs(points[:, axis] - value) <= 1e-12)]
        if len(labels) != 1:
            raise ValueError("Exterior facet does not lie on exactly one unit-domain side")
        indices, attributes = grouped.setdefault(kind, ([], []))
        indices.append(face)
        attributes.append(labels[0])
    return [ElementBlock(kind, np.asarray(indices, dtype=np.int64), np.asarray(attributes, dtype=np.int64))
            for kind, (indices, attributes) in grouped.items()]


def _simplex_measures(points, shape):
    """Return the length, area or volume of each simple piece of each cell.

    points contains cell coordinates as [elements, vertices, dimension]; shape
    specifies how each cell is divided into segments, triangles or tetrahedra.
    These simple shapes are called simplices. Return an array with one row per
    element and one column per piece. Positive values indicate the expected
    vertex order, negative values the opposite order, and zero a collapsed piece.
    Adding a row gives that cell's length, area or volume.
    """
    simplices = points[:, np.asarray(shape.simplices)]
    matrices = simplices[:, :, 1:] - simplices[:, :, :1]
    return np.linalg.det(matrices) / math.factorial(shape.dimension)


def _convex_cells(points, dimension):
    """Check that a 2D polygon has no inward corners and uses counterclockwise vertices.

    points contains one polygon's vertex coordinates in boundary order. For
    dimension=2, return None on success or raise ValueError for an inward corner,
    a straight corner or the wrong vertex order. Other dimensions perform no
    check here; _volume_faces checks the faces of 3D elements.
    """
    if dimension == 2:
        edges = np.roll(points, -1, axis=0) - points
        following = np.roll(edges, -1, axis=0)
        turns = edges[:, 0] * following[:, 1] - edges[:, 1] * following[:, 0]
        if np.any(turns <= 0):
            raise ValueError("Requires positively oriented convex polygons")


def _volume_faces(points, shape):
    """Check that a 3D element has flat faces and no inward indentations.

    points contains one cell's vertex coordinates; shape lists its outward-facing
    faces. Check that each face lies in a plane, quadrilateral faces have no inward
    corners, and the remaining vertices lie on the interior side of that face.
    Return None on success or raise ValueError for an invalid cell.
    """
    scale = float(np.max(np.ptp(points, axis=0)))
    tolerance = 128 * np.finfo(float).eps * scale
    for _, local in shape.facets:
        face = points[list(local)]
        normal = np.cross(face[1] - face[0], face[2] - face[0])
        norm = np.linalg.norm(normal)
        if norm <= 0:
            raise ValueError("Degenerate volume face")
        normal /= norm
        if np.any(np.abs((face - face[0]) @ normal) > tolerance):
            raise ValueError("Requires planar volume faces")
        if len(face) == 4:
            edges = np.roll(face, -1, axis=0) - face
            if np.any(np.cross(edges, np.roll(edges, -1, axis=0)) @ normal <= 0):
                raise ValueError("Requires convex volume faces")
        others = [index for index in range(len(points)) if index not in local]
        if np.any((points[others] - face[0]) @ normal >= -tolerance):
            raise ValueError("Requires positively oriented convex volume elements")


def _simplex_shapes(points, dimension, measures):
    """Return the smallest angle and largest distortion ratio for triangles or tetrahedra.

    points contains [elements, vertices, dimension] coordinates; dimension is 2
    or 3; measures supplies each element's positive area or volume. Return two
    numbers: the smallest angle in degrees and the largest radius ratio. Triangle
    angles are at the corners; tetrahedron angles are inside the cell between faces.

    The ratio is R/(dimension*r): R is the radius of the circle/sphere through all
    vertices, and r is the radius of the largest circle/sphere inside the element.
    It equals one for an equilateral triangle or regular tetrahedron and increases
    as the element becomes distorted.
    """
    angles = []
    ratios = []
    for vertices, measure in zip(points, measures, strict=True):
        matrix = vertices[1:] - vertices[0]
        center = np.linalg.solve(2 * matrix, np.sum(matrix * matrix, axis=1))
        circumradius = np.linalg.norm(center)
        if dimension == 2:
            perimeter = sum(np.linalg.norm(vertices[(i + 1) % 3] - vertices[i]) for i in range(3))
            inradius = 2 * measure / perimeter
            for i in range(3):
                a = vertices[(i + 1) % 3] - vertices[i]
                b = vertices[(i + 2) % 3] - vertices[i]
                angles.append(np.degrees(np.arccos(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)), -1, 1))))
        else:
            normals = []
            area = 0.0
            for _, face in _geometry("tetrahedron").facets:
                a, b, c = vertices[list(face)]
                normal = np.cross(b - a, c - a)
                norm = np.linalg.norm(normal)
                area += norm / 2
                normals.append(normal / norm)
            inradius = 3 * measure / area
            for i in range(4):
                for j in range(i):
                    angles.append(180 - np.degrees(np.arccos(np.clip(normals[i] @ normals[j], -1, 1))))
        ratios.append(circumradius / (dimension * inradius))
    return float(min(angles)), float(max(ratios))


def mesh_quality(mesh: MeshData, *, limits=None) -> dict:
    """Check a mesh and return a summary of its element sizes and shapes.

    mesh is a MeshData object describing a 1D, 2D or 3D region. Check that every
    vertex is used, elements connect consistently, outside pieces match the
    recorded boundary, and element lengths/areas/volumes are positive. Raise
    ValueError for invalid geometry or connections, or an exceeded quality limit.

    Return a dictionary with vertex/element/boundary counts, dimension, geometry,
    total and minimum element measure, and the largest per-element edge ratio
    (longest divided by shortest edge). Triangle/tetrahedron reports also include
    the smallest angle in degrees and largest radius ratio; _simplex_shapes
    explains those definitions. The checks leave the supplied mesh arrays unchanged.

    limits may set min_measure (default 1e-12), max_edge_ratio, min_angle_degrees
    and max_radius_ratio. Angle/radius limits require triangles or tetrahedra.
    For example, limits={"max_edge_ratio": 100} rejects cells whose longest edge
    is more than 100 times their shortest. For 3D cells, faces must be flat and
    cells must have no inward indentations. These are geometric checks, not a
    prediction-error report, accuracy guarantee or complete overlap detector.
    """
    limits = dict(limits or {})
    allowed = {"min_measure", "max_edge_ratio", "min_angle_degrees", "max_radius_ratio"}
    if set(limits) - allowed:
        raise ValueError(f"Unknown quality limits: {sorted(set(limits) - allowed)}")
    for name, value in limits.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be a finite nonnegative number")
    points = mesh.coordinates
    rows = mesh.elements.connectivity
    if len(points) == 0 or len(rows) == 0 or not np.isfinite(points).all():
        raise ValueError("Mesh requires finite vertices and nonempty volume elements")
    if len(np.unique(points, axis=0)) != len(points):
        raise ValueError("Duplicate vertex coordinates")
    for block in [mesh.elements, *mesh.boundary]:
        if block.attributes.shape != (len(block.connectivity),) or np.any(block.attributes <= 0):
            raise ValueError("Each element requires one positive attribute")
        indices = block.connectivity
        if np.any(indices < 0) or np.any(indices >= len(points)):
            raise ValueError("Connectivity index outside vertex array")
        if any(len(set(map(int, row))) != len(row) for row in indices):
            raise ValueError("Repeated vertex in an element")
    if len(np.unique(rows)) != len(points):
        raise ValueError("All vertices must be used by volume elements")
    facets = _facets(mesh)
    expected = {key: faces[0] for key, faces in facets.items() if len(faces) == 1}
    supplied = {}
    for block in mesh.boundary:
        for face in block.connectivity:
            key = _facet_key(block.geometry, face)
            if key in supplied:
                raise ValueError("Duplicate boundary facet")
            supplied[key] = face
    if expected.keys() != supplied.keys():
        raise ValueError("Boundary must match all and only exterior facets")
    for (kind, vertices), face in supplied.items():
        if _facet_edges(kind, face) != _facet_edges(kind, expected[(kind, vertices)]):
            raise ValueError("Boundary facet has inconsistent vertex connections")
    shape = _geometry(mesh.elements.geometry)
    cells = points[rows]
    parts = _simplex_measures(cells, shape)
    measures = parts.sum(axis=1)
    if not np.isfinite(parts).all() or np.any(parts <= 0):
        raise ValueError("Requires positive length/area/volume and element orientation")
    if np.any(measures < limits.get("min_measure", 1e-12)):
        raise ValueError("Element measure below min_measure")
    for cell in cells:
        if mesh.dimension == 2:
            _convex_cells(cell, 2)
        elif mesh.dimension == 3:
            _volume_faces(cell, shape)
    edges = np.asarray(shape.edges)
    lengths = np.linalg.norm(cells[:, edges[:, 1]] - cells[:, edges[:, 0]], axis=2)
    edge_ratio = float(np.max(lengths.max(axis=1) / lengths.min(axis=1)))
    report = {"vertices": len(points), "elements": len(rows), "dimension": mesh.dimension,
              "geometry": mesh.elements.geometry, "boundary_facets": len(expected),
              "total_measure": float(measures.sum()), "min_measure": float(measures.min()),
              "max_edge_ratio": edge_ratio}
    if mesh.elements.geometry in ("triangle", "tetrahedron"):
        angle, ratio = _simplex_shapes(cells, mesh.dimension, measures)
        report.update(min_angle_degrees=angle, max_radius_ratio=ratio)
    elif {"min_angle_degrees", "max_radius_ratio"} & limits.keys():
        raise ValueError("Angle/radius limits require triangles or tetrahedra")
    for name in ("max_edge_ratio", "min_angle_degrees", "max_radius_ratio"):
        if name in limits:
            failed = report[name] < limits[name] if name.startswith("min") else report[name] > limits[name]
            if failed:
                raise ValueError(f"Mesh quality exceeds {name} limit")
    return report
