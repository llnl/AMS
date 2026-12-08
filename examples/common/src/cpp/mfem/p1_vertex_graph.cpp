// Copyright 2026 Lawrence Livermore National Security, LLC and other
// AMSLib Project Developers
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * Build mesh geometry arrays and combine them with a caller's input values.
 * Directed displacement always means destination position minus source position.
 */

#include "mfem/p1_vertex_graph.hpp"

#include <cmath>
#include <stdexcept>

namespace ams::examples
{
/// Store coordinates and both directions of each connection from mesh/space.
P1VertexGraph::P1VertexGraph(const mfem::Mesh& mesh,
                             const mfem::FiniteElementSpace& space)
    : nodes(mesh.GetNV()),
      edges(2 * mesh.GetNEdges()),
      coordinates(2 * nodes),
      edge_index(ams::AMSTensor::create<int64_t>({2, edges},
                                                 {edges, 1},
                                                 ams::AMS_HOST)),
      geometry(3 * edges),
      boundary(nodes, false)
{
  ValidateP1Space(mesh, space);
  auto* connectivity = edge_index.data<int64_t>();
  for (int vertex = 0; vertex < nodes; ++vertex)
    for (int axis = 0; axis < 2; ++axis)
      coordinates[2 * vertex + axis] =
          static_cast<float>(mesh.GetVertex(vertex)[axis]);
  for (int element = 0; element < mesh.GetNBE(); ++element) {
    mfem::Array<int> vertices;
    mesh.GetBdrElementVertices(element, vertices);
    for (int vertex : vertices)
      boundary[vertex] = true;
  }
  for (int edge = 0; edge < mesh.GetNEdges(); ++edge) {
    mfem::Array<int> vertices;
    mesh.GetEdgeVertices(edge, vertices);
    for (int direction = 0; direction < 2; ++direction) {
      const int index = 2 * edge + direction;
      const int source = vertices[direction];
      const int destination = vertices[1 - direction];
      connectivity[index] = source;
      connectivity[edges + index] = destination;
      const auto* a = mesh.GetVertex(source);
      const auto* b = mesh.GetVertex(destination);
      geometry[3 * index] = static_cast<float>(b[0] - a[0]);
      geometry[3 * index + 1] = static_cast<float>(b[1] - a[1]);
      geometry[3 * index + 2] =
          static_cast<float>(std::hypot(b[0] - a[0], b[1] - a[1]));
    }
  }
}

/// Combine supplied inputs with shared connections, retaining their storage owner.
ams::AMSHomogeneousGraph P1VertexGraph::Assemble(ams::AMSTensor node_features,
                                                 ams::AMSTensor edge_features,
                                                 ams::AMSTensor global_features)
{
  if (node_features.dim() != 2 || node_features.shape()[0] != nodes ||
      edge_features.dim() != 2 || edge_features.shape()[0] != edges)
    throw std::invalid_argument(
        "Features must match mesh node and edge counts");
  // The current Torch bridge needs a writable view; models must not alter inputs.
  return ams::AMSHomogeneousGraph(std::move(node_features),
                                  ams::AMSTensor::view(edge_index),
                                  std::move(edge_features),
                                  std::move(global_features));
}
}  // namespace ams::examples
