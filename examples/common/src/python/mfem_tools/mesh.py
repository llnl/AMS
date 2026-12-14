# Copyright 2026 Lawrence Livermore National Security, LLC and other
# AMSLib Project Developers
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Hold mesh coordinates, connections and labels, and read or save MFEM files.

A mesh describes a region using points called vertices and connected pieces
called elements. MeshData groups these coordinates, elements and outside
boundaries; ElementBlock groups elements with the same shape. read_mesh and
write_mesh exchange this information with MFEM, and mesh_identity returns a
text fingerprint for matching mesh contents. Existing float64/int64 arrays
are retained when creating the containers; use mesh_quality to check a mesh.
"""

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .geometry import _BY_NUMBER, _geometry


@dataclass
class ElementBlock:
    """Hold the vertex connections and labels for elements of one shape.

    geometry is a name such as "triangle". Each connectivity row lists the indices
    of that element's corners in MeshData.coordinates: [0, 1, 2] connects the first
    three points into a triangle. attributes supplies one positive label per row,
    used to identify a material region or a boundary condition group.

    connectivity has shape [elements, vertices_per_element]; attributes has shape
    [elements]. Store both as int64 arrays, retaining arrays already in that type.
    Reject fractional indices/labels, wrong row widths and missing/nonpositive labels.
    """

    geometry: str
    connectivity: np.ndarray
    attributes: np.ndarray

    def __post_init__(self):
        """Check the supplied connections and labels and store them as integer arrays.

        Run automatically when ElementBlock is created. Require the shape's number
        of corners per row and one positive label per element. Raise ValueError for
        invalid input; retain arrays already stored as int64.
        """
        shape = _geometry(self.geometry)
        for name in ("connectivity", "attributes"):
            values = np.asarray(getattr(self, name))
            if values.dtype.kind not in "iu":
                raise ValueError(f"{name} must contain integers")
            setattr(self, name, np.asarray(values, dtype=np.int64))
        if self.connectivity.ndim != 2 or self.connectivity.shape[1] != shape.vertices:
            raise ValueError(f"{self.geometry} requires {shape.vertices} indices per row")
        if self.attributes.shape != (len(self.connectivity),) or np.any(self.attributes <= 0):
            raise ValueError("Each element requires one positive integer attribute")


@dataclass
class MeshData:
    """Hold a mesh's point locations, main elements and labeled outside boundary.

    coordinates contains one row per point, with 1, 2 or 3 coordinate columns for
    an interval, flat region or solid region. elements is one ElementBlock giving
    the pieces covering that region. These are called volume elements in the API,
    including segments in 1D and triangles/quadrilaterals in 2D. boundary is a list
    of ElementBlock objects giving outside endpoints, edges or faces.

    The main elements use one shape; outside blocks may use several, as required
    for prisms and pyramids. metadata optionally records generation settings.
    Existing float64 coordinate and int64 element arrays are retained. MFEM files
    store the coordinates/connections/labels, while metadata stays separate.
    """

    coordinates: np.ndarray
    elements: ElementBlock
    boundary: list[ElementBlock]
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        """Check coordinate and boundary dimensions and store coordinates as float64.

        Run automatically when MeshData is created. Require one coordinate per
        spatial axis and boundary pieces with one fewer dimension than the main
        elements. Retain an existing float64 array; raise ValueError for an unsupported
        or inconsistent dimension. mesh_quality performs the remaining geometry checks.
        """
        self.coordinates = np.asarray(self.coordinates, dtype=np.float64)
        if self.dimension not in (1, 2, 3) or self.coordinates.ndim != 2:
            raise ValueError("Requires volume elements in dimension 1, 2 or 3")
        if self.coordinates.shape[1] != self.dimension:
            raise ValueError("Coordinate dimension must equal mesh dimension")
        if any(_geometry(block.geometry).dimension != self.dimension - 1 for block in self.boundary):
            raise ValueError("Boundary elements must have dimension one below the volume")

    @property
    def dimension(self):
        """Return 1 for line elements, 2 for area elements or 3 for solid elements."""
        return _geometry(self.elements.geometry).dimension


def _topology_key(geometry, vertices):
    """Return a description of how one element's corners are connected.

    geometry selects its shape and vertices lists its corner indices. The result
    contains the shape, sorted vertex indices, edge pairs and face vertex sets.
    It describes the same connections regardless of local corner ordering that
    preserves those edges/faces. Quad/hex connections remain distinct when their
    neighboring corner pairs or faces differ.
    """
    shape = _geometry(geometry)
    vertices = tuple(map(int, vertices))
    edges = sorted(tuple(sorted(vertices[i] for i in edge)) for edge in shape.edges)
    facets = sorted((kind, tuple(sorted(vertices[i] for i in face))) for kind, face in shape.facets)
    return geometry, tuple(sorted(vertices)), edges, facets


def mesh_identity(mesh: MeshData) -> str:
    """Return a text fingerprint for matching coordinates, connections and labels.

    mesh is a MeshData object. Moving its file, renumbering vertices/elements or
    changing generation metadata leaves the fingerprint unchanged. Changing a
    coordinate, connection or volume/boundary label changes it. Coordinates are
    compared exactly; the mesh's supplied arrays are left unchanged.
    The returned identifier is a SHA256 string used to detect repeated meshes.
    """
    points = mesh.coordinates.copy()
    points[points == 0] = 0  # Normalize negative zero without changing the caller's arrays.
    if not np.isfinite(points).all() or len(np.unique(points, axis=0)) != len(points):
        raise ValueError("Identity requires distinct finite vertex coordinates")
    order = np.lexsort(tuple(points[:, axis] for axis in reversed(range(mesh.dimension))))
    ranks = np.empty(len(points), dtype=np.int64)
    ranks[order] = np.arange(len(points))
    records = []
    for role, blocks in (("volume", [mesh.elements]), ("boundary", mesh.boundary)):
        rows = []
        for block in blocks:
            if np.any(block.connectivity < 0) or np.any(block.connectivity >= len(points)):
                raise ValueError("Connectivity index outside vertex array")
            rows.extend((int(label), _topology_key(block.geometry, ranks[row]))
                        for row, label in zip(block.connectivity, block.attributes, strict=True))
        records.append((role, sorted(rows)))
    digest = hashlib.sha256()
    digest.update(str(points.shape).encode())
    digest.update(np.asarray(points[order], dtype="<f8").tobytes())
    digest.update(json.dumps(records, separators=(",", ":")).encode())
    return digest.hexdigest()


def write_mesh(path: Path, mesh: MeshData) -> None:
    """Save a mesh's coordinates, connections and labels in an MFEM text file.

    path selects a destination whose parent directory already exists; mesh is a
    MeshData object. Check its geometry and connections before writing MFEM mesh
    v1.0, retaining enough coordinate digits for a float64 round trip. Return None
    on success. Different outside-face shapes are allowed; main elements must use
    one shape. Curved geometry is unsupported. Generation metadata is not saved.
    """
    from .quality import mesh_quality

    mesh_quality(mesh, limits={"min_measure": 0})
    lines = ["MFEM mesh v1.0", "", "dimension", str(mesh.dimension), "", "elements",
             str(len(mesh.elements.connectivity))]
    for section, blocks in (("elements", [mesh.elements]), ("boundary", mesh.boundary)):
        if section == "boundary":
            lines.extend(["", "boundary", str(sum(len(block.connectivity) for block in blocks))])
        for block in blocks:
            number = _geometry(block.geometry).number
            lines.extend(f"{label} {number} " + " ".join(map(str, row))
                         for label, row in zip(block.attributes, block.connectivity, strict=True))
    lines.extend(["", "vertices", str(len(mesh.coordinates)), str(mesh.dimension)])
    lines.extend(" ".join(f"{coordinate:.17g}" for coordinate in row) for row in mesh.coordinates)
    Path(path).write_text("\n".join(lines) + "\n")


def read_mesh(path: Path) -> MeshData:
    """Read an MFEM text file into coordinates, elements and labeled outside pieces.

    path selects a straight-sided serial MFEM mesh v1.0 file. Return a validated
    MeshData object, preserving coordinates, main-element corner order and labels;
    group outside pieces into ElementBlock objects by shape. Ignore comments and
    blank lines. Reject incomplete/invalid files, mixed main-element shapes and
    unsupported sections for curved, parallel or nonconforming meshes. A
    nonconforming mesh has connections that do not meet along whole matching pieces.
    """
    from .quality import mesh_quality

    lines = [line.split("#", 1)[0].strip() for line in Path(path).read_text().splitlines()]
    lines = [line for line in lines if line]
    cursor = 0

    def take():
        """Return the next nonempty line and move the reader past it.

        Raise ValueError if the file ends before the expected record appears.
        """
        nonlocal cursor
        if cursor == len(lines):
            raise ValueError("Incomplete MFEM mesh file")
        result = lines[cursor]
        cursor += 1
        return result

    def expect(record):
        """Read a line and require it to match the expected section name in record.

        Return None on a match or raise ValueError for a different or missing line.
        """
        actual = take()
        if actual != record:
            raise ValueError(f"Expected {record!r}, found unsupported record {actual!r}")

    def count():
        """Read and return a nonnegative section size, such as the element count.

        Raise ValueError for a negative, noninteger or missing count.
        """
        value = int(take())
        if value < 0:
            raise ValueError("MFEM section counts must be nonnegative")
        return value

    def blocks():
        """Read an element section and return one ElementBlock per shape.

        Each file row contains a label, an MFEM shape number and corner indices.
        Group matching shapes without changing the corner order or labels. Reject
        unknown shapes and records with the wrong number of corners.
        """
        grouped = {}
        for _ in range(count()):
            row = list(map(int, take().split()))
            if len(row) < 2 or row[1] not in _BY_NUMBER:
                raise ValueError("Unknown or incomplete MFEM element geometry")
            name = _BY_NUMBER[row[1]]
            if len(row) != _geometry(name).vertices + 2:
                raise ValueError(f"Incorrect vertex count for {name}")
            indices, labels = grouped.setdefault(name, ([], []))
            indices.append(row[2:])
            labels.append(row[0])
        return [ElementBlock(name, np.asarray(indices, dtype=np.int64), np.asarray(labels, dtype=np.int64))
                for name, (indices, labels) in grouped.items()]

    expect("MFEM mesh v1.0")
    expect("dimension")
    dimension = int(take())
    expect("elements")
    volume = blocks()
    if len(volume) != 1:
        raise ValueError("Requires one nonempty homogeneous volume geometry; mixed volume meshes are unsupported")
    expect("boundary")
    boundary = blocks()
    expect("vertices")
    vertices = count()
    space_dimension = int(take())
    coordinates = np.asarray([list(map(float, take().split())) for _ in range(vertices)], dtype=np.float64)
    if cursor != len(lines):
        raise ValueError(f"Unsupported MFEM section {lines[cursor]!r}; only straight-sided serial v1.0 is supported")
    mesh = MeshData(coordinates, volume[0], boundary)
    if mesh.dimension != dimension or space_dimension != dimension:
        raise ValueError("MFEM dimension/coordinate dimension disagrees with element geometry")
    mesh_quality(mesh, limits={"min_measure": 0})
    return mesh
