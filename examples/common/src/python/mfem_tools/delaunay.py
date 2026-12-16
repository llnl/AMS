# Copyright 2026 Lawrence Livermore National Security, LLC and other
# AMSLib Project Developers
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Create meshes with random interior points on a unit interval, square or cube.

A seed chooses the random point locations. Regular boundary points keep the
outside sides covered. Interior points are joined into segments in 1D,
triangles in 2D or tetrahedra in 3D; the latter two use SciPy's Delaunay
triangulation. The result includes coordinates, connections, boundary labels
and generation settings. Failed generation retries a bounded number of times.
"""

from itertools import product

import numpy as np
import scipy
from scipy.spatial import Delaunay, QhullError

from .mesh import ElementBlock, MeshData
from .quality import _unit_boundary, mesh_quality


def _settings(dimension, interior_points, seed, sampling, boundary_resolution,
              separation_factor, clearance_factor, max_attempts, max_candidates_per_point, quality_limits):
    """Return checked generation options with computed spacing and defaults.

    The arguments are the options accepted by random_mesh. Resolve the boundary
    resolution, typical interior-point spacing and minimum element-size limit,
    and return them with the supplied settings in a dictionary. Raise ValueError
    for invalid dimensions, counts, sampling choices, distances or retry limits.
    """
    for name, value, minimum in (("dimension", dimension, 1), ("interior_points", interior_points, 1),
                                 ("seed", seed, 0), ("max_attempts", max_attempts, 1),
                                 ("max_candidates_per_point", max_candidates_per_point, 1)):
        if type(value) is not int or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    if dimension > 3 or sampling not in ("poisson_disk", "uniform"):
        raise ValueError("Choose dimension 1/2/3 and sampling poisson_disk or uniform")
    resolution = boundary_resolution if boundary_resolution is not None else int(np.ceil(interior_points ** (1 / dimension)))
    if type(resolution) is not int or resolution < 1:
        raise ValueError("boundary_resolution must be a positive integer")
    for name, value in (("separation_factor", separation_factor), ("clearance_factor", clearance_factor)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative")
    spacing = interior_points ** (-1 / dimension)
    if clearance_factor * spacing >= 0.5:
        raise ValueError("clearance_factor leaves no interior sampling domain")
    if sampling == "poisson_disk" and separation_factor <= 0:
        raise ValueError("poisson_disk requires positive separation_factor")
    return {"kind": "random", "dimension": dimension, "interior_points": interior_points, "seed": seed,
            "sampling": sampling, "boundary_resolution": resolution, "separation_factor": separation_factor,
            "clearance_factor": clearance_factor, "spacing": spacing, "max_attempts": max_attempts,
            "max_candidates_per_point": max_candidates_per_point, "quality_limits": {"min_measure": 1e-12, **dict(quality_limits or {})}}


def _boundary_points(dimension, resolution):
    """Return distinct, regularly spaced points on the unit domain's outside sides.

    dimension selects an interval, square or cube. resolution is the number of
    intervals along each side in 2D/3D; 1D always returns the two endpoints.
    The coordinate array has one row per point and dimension columns. Corners
    and shared edges appear once, even when they belong to several sides.
    """
    if dimension == 1:
        return np.asarray([[0.0], [1.0]])
    rows = []
    for axis in range(dimension):
        for side in (0, resolution):
            for indices in product(range(resolution + 1), repeat=dimension - 1):
                row = list(indices)
                row.insert(axis, side)
                rows.append(row)
    return np.unique(np.asarray(rows, dtype=np.float64), axis=0) / resolution


def _sample_interior(rng, boundary, settings):
    """Return exactly the requested interior points and the number of draws used.

    rng supplies random numbers; boundary contains existing outside points;
    settings is the dictionary returned by _settings. Return a coordinate array
    [interior_points, dimension] and the draw count. Keep each point the requested
    distance from the domain sides. Poisson-disk sampling also requires a minimum
    distance from accepted interior and boundary points; uniform sampling does not.
    Raise ValueError if the candidate budget cannot place every requested point.
    """
    dimension = settings["dimension"]
    count = settings["interior_points"]
    clearance = settings["clearance_factor"] * settings["spacing"]
    if settings["sampling"] == "uniform":
        return rng.uniform(clearance, 1 - clearance, size=(count, dimension)), count
    separation = settings["separation_factor"] * settings["spacing"]
    buckets = {}

    def bucket(point):
        """Return the integer coordinates of the lookup box containing point.

        Each box has the minimum separation as its width. Its coordinates locate
        nearby accepted points when checking a candidate's distance.
        """
        return tuple(np.floor(point / separation).astype(int))

    def add(point):
        """Store an accepted point in its lookup box for later distance checks.

        point supplies its coordinates. Update the lookup dictionary and return None.
        """
        buckets.setdefault(bucket(point), []).append(point)

    for point in boundary:
        add(point)
    offsets = tuple(product((-1, 0, 1), repeat=dimension))
    accepted = []
    budget = settings["max_candidates_per_point"] * count
    for candidate_number in range(1, budget + 1):
        point = rng.uniform(clearance, 1 - clearance, size=dimension)
        location = bucket(point)
        neighbors = (other for offset in offsets
                     for other in buckets.get(tuple(a + b for a, b in zip(location, offset, strict=True)), ()))
        if any(np.sum((point - other) ** 2) < separation ** 2 for other in neighbors):
            continue
        accepted.append(point)
        add(point)
        if len(accepted) == count:
            return np.asarray(accepted), candidate_number
    raise ValueError(f"Poisson-disk sampling exhausted {budget} candidates before placing {count} interior points")


def random_mesh(dimension, interior_points, seed, *, sampling="poisson_disk", boundary_resolution=None,
                separation_factor=0.6, clearance_factor=0.05, max_attempts=5,
                max_candidates_per_point=1000, quality_limits=None) -> MeshData:
    """Create a random segment, triangle or tetrahedron mesh of a unit domain.

    dimension selects an interval (1), square (2) or cube (3). interior_points is
    the exact number of points strictly inside it; boundary points are additional.
    seed is a nonnegative integer selecting the random sequence. Return MeshData
    with coordinates, element connections, labeled outside pieces and metadata
    recording the resolved settings, successful attempt and library versions.

    sampling="poisson_disk" spaces new points apart; "uniform" only applies
    distance from the domain sides. Interior spacing is estimated as
    interior_points**(-1/dimension). The default minimum point separation is 0.6
    times that spacing, and side clearance is 0.05 times it. Boundary resolution
    defaults to ceil(interior_points**(1/dimension)) in 2D/3D; 1D uses endpoints.

    Up to five independent attempts allow at most 1000*interior_points candidate
    draws each. quality_limits sets mesh_quality limits; min_measure defaults to
    1e-12 and angle/ratio limits are disabled unless supplied. Raise ValueError
    on exhaustion, keeping the requested counts and limits throughout. Attempt
    streams use SeedSequence([seed, attempt]); metadata counts attempts from zero.
    The same settings reproduce a mesh in the same environment, although different
    SciPy/Qhull versions may produce different connections.
    """
    settings = _settings(dimension, interior_points, seed, sampling, boundary_resolution,
                         separation_factor, clearance_factor, max_attempts, max_candidates_per_point, quality_limits)
    boundary = _boundary_points(dimension, settings["boundary_resolution"])
    last_error = None
    for attempt in range(max_attempts):
        try:
            rng = np.random.default_rng(np.random.SeedSequence([seed, attempt]))
            interior, candidates = _sample_interior(rng, boundary, settings)
            points = np.concatenate((boundary, interior))
            if dimension == 1:
                points = points[np.argsort(points[:, 0])]
                rows = np.column_stack((np.arange(len(points) - 1), np.arange(1, len(points))))
            else:
                rows = Delaunay(points).simplices.copy()
                matrices = points[rows[:, 1:]] - points[rows[:, :1]]
                determinants = np.linalg.det(matrices)
                # Co-planar boundary points can produce zero-volume Qhull cells.
                # Removal is accepted only after complete topology/coverage checks.
                rows = rows[determinants != 0]
                determinants = determinants[determinants != 0]
                inverted = determinants < 0
                rows[inverted, :2] = rows[inverted, 1::-1]
            geometry = {1: "segment", 2: "triangle", 3: "tetrahedron"}[dimension]
            mesh = MeshData(points, ElementBlock(geometry, rows, np.ones(len(rows), dtype=np.int64)), [])
            mesh.boundary = _unit_boundary(mesh)
            report = mesh_quality(mesh, limits=settings["quality_limits"])
            if len(points) != len(boundary) + interior_points or not np.isclose(report["total_measure"], 1.0, rtol=0, atol=1e-10):
                raise ValueError("Random mesh does not retain all requested points and cover the full unit domain")
            mesh.metadata = {**settings, "successful_attempt": attempt, "candidate_count": candidates,
                             "versions": {"numpy": np.__version__, "scipy": scipy.__version__}}
            return mesh
        except (ValueError, QhullError, np.linalg.LinAlgError) as error:
            last_error = error
    raise ValueError(f"Random mesh failed after {max_attempts} attempts: {last_error}") from last_error
