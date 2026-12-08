# Copyright 2026 Lawrence Livermore National Security, LLC and other
# AMSLib Project Developers
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Describe and check the input numbers expected by the heat predictor.

A graph holds a table for mesh points, a table for connections, and inputs
shared by all points. The heat model expects these columns in a fixed order.
The feature-contract label names that agreement. A target is the temperature
change computed by the numerical solver for the next time step.
See the heat example's docs/data_format.md for every input and output column.
"""

import numpy as np

FEATURE_CONTRACT = "heat_edges_src_to_dst_v2"
U_CHANNEL = 2
DIRICHLET_CHANNEL = 6


def validate_case(graph, target):
    """Check that one recorded input and answer describe a usable heat step.

    graph contains NumPy point/connection tables and shared inputs.
    target has one temperature change per point. Check sizes, connection
    indices, binary boundary flags, edge directions, and unchanged fixed
    boundary temperatures. Return no value; raise ValueError on a mismatch.
    """
    nodes, edges = graph["node_features"], graph["edge_features"]
    indices, globals_ = graph["edge_index"], graph["global_features"]
    if nodes.ndim != 2 or nodes.shape[1] != 7 or len(nodes) == 0:
        raise ValueError("Heat nodes require [N,7]")
    if indices.ndim != 2 or indices.shape[0] != 2 or indices.dtype != np.dtype("<i8"):
        raise ValueError("Heat edge_index requires int64 [2,E]")
    if edges.shape != (indices.shape[1], 4) or globals_.shape != (2,) or target.shape != (len(nodes), 1):
        raise ValueError("Heat feature/target shape mismatch")
    if np.any(indices < 0) or np.any(indices >= len(nodes)):
        raise ValueError("Heat edge endpoint out of range")
    if not all(np.issubdtype(x.dtype, np.floating) for x in [nodes, edges, globals_, target]):
        raise ValueError("Heat features/targets must be floating point")
    if not np.isin(nodes[:, 5:7], [0, 1]).all() or np.any(nodes[:, 6] > nodes[:, 5]):
        raise ValueError("Invalid boundary masks")
    if not np.any(nodes[:, DIRICHLET_CHANNEL] == 0) or globals_[0] <= 0:
        raise ValueError("Heat graph needs free DOFs and a positive timestep")
    displacement = nodes[indices[1], :2] - nodes[indices[0], :2]
    if not np.allclose(edges[:, :2], displacement, rtol=1e-5, atol=1e-7):
        raise ValueError("Directed edge displacement mismatch")
    if not np.allclose(edges[:, 2], np.linalg.norm(displacement, axis=1), rtol=1e-5, atol=1e-7):
        raise ValueError("Edge length mismatch")
    if np.any(target[nodes[:, DIRICHLET_CHANNEL] == 1] != 0):
        raise ValueError("Essential DOF targets must be zero")
