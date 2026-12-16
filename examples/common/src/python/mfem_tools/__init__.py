# Copyright 2026 Lawrence Livermore National Security, LLC and other
# AMSLib Project Developers
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Provide mesh creation, inspection and MFEM file helpers through direct imports.

A mesh contains point coordinates, connected elements and outside boundaries.
MeshData/ElementBlock hold these arrays; structured_mesh creates a regular grid
and random_mesh places random interior points. read_mesh/write_mesh exchange
MFEM files, mesh_quality checks geometry and reports sizes/shapes, and
mesh_identity recognizes matching contents. expand_mesh_specs prepares mesh
lists for a campaign of numerical simulations.
"""

from .campaign import expand_mesh_specs
from .delaunay import random_mesh
from .mesh import ElementBlock, MeshData, mesh_identity, read_mesh, write_mesh
from .quality import mesh_quality
from .structured import structured_mesh


__all__ = ["ElementBlock", "MeshData", "expand_mesh_specs", "mesh_identity", "mesh_quality",
           "random_mesh", "read_mesh", "structured_mesh", "write_mesh"]
