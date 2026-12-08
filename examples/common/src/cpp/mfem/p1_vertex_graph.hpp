// Copyright 2026 Lawrence Livermore National Security, LLC and other
// AMSLib Project Developers
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * Represent an MFEM mesh as points (nodes) and directed connections (edges).
 * A feature is an input value attached to a point, connection, or whole graph.
 * This type supplies geometry; the physics example supplies feature meanings.
 */

#pragma once

#include <cstdint>
#include <vector>

#include "AMSGraph.hpp"
#include "mfem/mesh.hpp"

namespace ams::examples
{
/// Stored coordinates and connections for a mesh with one scalar per vertex.
/// Each MFEM connection appears forward then reverse, in adjacent entries.
/// Rebuild this object if the mesh changes.
struct P1VertexGraph {
  /// Number of mesh vertices (N).
  int nodes;
  /// Number of directed connections (E), twice the MFEM edge count.
  int edges;
  /// x/y positions of each vertex, stored row by row as [N, 2].
  std::vector<float> coordinates;
  /// Connections [2, E]: all source indices, then all destination indices.
  /// Stored once in an owning AMS tensor and shared by assembled graphs.
  ams::AMSTensor edge_index;
  /// Per-connection [E, 3] rows: destination-minus-source dx, dy, then length.
  std::vector<float> geometry;
  /// True for each vertex on an outside boundary.
  std::vector<bool> boundary;

  /// Read and store the mesh coordinates, connections, lengths, and boundary flags.
  /// Require a supported serial scalar 2D H1/P1 space with vertex-indexed values.
  P1VertexGraph(const mfem::Mesh& mesh, const mfem::FiniteElementSpace& space);
  /// Return an AMS graph combining stored connections with the supplied arrays.
  /// node_features has N rows; edge_features has E rows. global_features describes
  /// the entire graph. Feature arrays are moved into the result. Connectivity is
  /// shared without copying; its storage stays alive even after this object dies.
  /// Consumers must leave the shared connections unchanged.
  ams::AMSHomogeneousGraph Assemble(ams::AMSTensor node_features,
                                    ams::AMSTensor edge_features,
                                    ams::AMSTensor global_features);
};
}  // namespace ams::examples
