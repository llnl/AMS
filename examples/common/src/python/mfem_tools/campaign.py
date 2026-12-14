# Copyright 2026 Lawrence Livermore National Security, LLC and other
# AMSLib Project Developers
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Turn compact mesh lists into individual requests for a simulation campaign.

A campaign runs simulations on several meshes. This module checks request
syntax and expands every requested random point-count/seed combination.
It returns requests; the physics workflow creates the meshes and runs the solver.
"""

from itertools import product

from .structured import _cell_counts


_RANDOM_KEYS = {
    "kind", "dimension", "interior_points", "seeds", "sampling", "boundary_resolution",
    "separation_factor", "clearance_factor", "max_attempts", "max_candidates_per_point", "quality_limits",
}


def expand_mesh_specs(specifications) -> list[dict]:
    """Return one request for each mesh described by the supplied list.

    specifications is a nonempty list of integer grid sizes or structured/random/
    file request dictionaries. Integers >=2 select square grids split into
    triangles. Structured requests give an element geometry and grid-cell counts;
    random requests give a dimension, interior-point counts and seeds; file
    requests give a mesh path for the calling workflow to resolve.

    Return a list of dictionaries with explicit axis counts or individual point
    counts/seeds. For counts=[64, 128] and seeds=[11, 12], random requests are
    ordered (64,11), (64,12), (128,11), (128,12). Input requests are left unchanged.
    Raise ValueError for unknown options, unsupported shapes or missing/invalid
    required values. No mesh generation or numerical solve occurs here.
    """
    if not isinstance(specifications, list) or not specifications:
        raise ValueError("Mesh specifications must be a nonempty list")
    expanded = []
    for specification in specifications:
        if type(specification) is int:
            if specification < 2:
                raise ValueError("Legacy grid sizes must be >=2")
            expanded.append({"kind": "structured", "geometry": "triangle", "cells": [specification, specification]})
            continue
        if not isinstance(specification, dict):
            raise ValueError("A mesh specification must be an integer or object")
        kind = specification.get("kind")
        allowed = {
            "structured": {"kind", "geometry", "cells", "quality_limits"},
            "random": _RANDOM_KEYS,
            "file": {"kind", "path", "quality_limits"},
        }
        if kind not in allowed or set(specification) - allowed[kind]:
            raise ValueError(f"Unknown mesh kind or options: {specification}")
        item = dict(specification)
        if kind == "structured":
            if "geometry" not in item or "cells" not in item:
                raise ValueError("Structured meshes require geometry and cells")
            item["cells"] = _cell_counts(item["geometry"], item["cells"])
            expanded.append(item)
        elif kind == "file":
            if not isinstance(item.get("path"), str) or not item["path"]:
                raise ValueError("File meshes require a nonempty path")
            expanded.append(item)
        else:
            dimension = item.get("dimension")
            if type(dimension) is not int or dimension not in (1, 2, 3):
                raise ValueError("Random meshes require dimension 1/2/3")
            counts, seeds = item.get("interior_points"), item.pop("seeds", None)
            counts = counts if isinstance(counts, list) else [counts]
            seeds = seeds if isinstance(seeds, list) else [seeds]
            if (
                not counts or not seeds
                or any(type(n) is not int or n < 1 for n in counts)
                or any(type(s) is not int or s < 0 for s in seeds)
            ):
                raise ValueError("Random meshes require positive interior_points and nonnegative seeds")
            expanded.extend({**item, "interior_points": count, "seed": seed} for count, seed in product(counts, seeds))
    return expanded
