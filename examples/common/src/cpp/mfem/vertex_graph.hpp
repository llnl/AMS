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
/// Store point locations, connections and outside-boundary flags for a mesh.
/// The solver supplies one number per point; the physics example chooses its meaning.
/// Each MFEM connection appears forward then reverse, in adjacent entries.
/// Rebuild this object if the mesh changes.
struct VertexGraph {
  /// Number of mesh vertices (N).
  int nodes;
  /// Element dimension: 1 for lines, 2 for areas, 3 for solids.
  int dimension;
  /// Number of coordinates per point (D, between dimension and 3).
  int space_dimension;
  /// Number of directed connections (E), twice the edge/1D segment count.
  int edges;
  /// Vertex coordinates stored row by row as [N, D].
  std::vector<float> coordinates;
  /// Connections [2, E]: all source indices, then all destination indices.
  /// Stored once in an owning AMS tensor and shared by assembled graphs.
  ams::AMSTensor edge_index;
  /// Per-connection [E, D+1] rows: destination-minus-source displacement, then length.
  std::vector<float> geometry;
  /// True for each vertex on an outside boundary.
  std::vector<bool> boundary;

  /// Read and store the mesh coordinates, connections, lengths, and boundary flags.
  /// space describes the solver's values: one number per point with matching indices.
  /// ValidateVertexSpace checks that the mesh and numerical representation are supported.
  VertexGraph(const mfem::Mesh& mesh, const mfem::FiniteElementSpace& space);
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
