// Copyright 2026 Lawrence Livermore National Security, LLC and other
// AMSLib Project Developers
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * Build mesh geometry arrays and combine them with a caller's input values.
 * Directed displacement always means destination position minus source position.
 */

#include "mfem/vertex_graph.hpp"

#include <cmath>
#include <stdexcept>

namespace ams::examples
{
namespace
{
/// Validate before allocating graph arrays, then return the number of vertices.
int ValidatedNodes(const mfem::Mesh& mesh,
                   const mfem::FiniteElementSpace& space)
{
  ValidateVertexSpace(mesh, space);
  return mesh.GetNV();
}
}  // namespace
/// Store coordinates and both directions of each connection from mesh/space.
VertexGraph::VertexGraph(const mfem::Mesh& mesh,
                         const mfem::FiniteElementSpace& space)
    : nodes(ValidatedNodes(mesh, space)),
      dimension(mesh.Dimension()),
      space_dimension(mesh.SpaceDimension()),
      edges(2 * (dimension == 1 ? mesh.GetNE() : mesh.GetNEdges())),
      coordinates(space_dimension * nodes),
      edge_index(ams::AMSTensor::create<int64_t>({2, edges},
                                                 {edges, 1},
                                                 ams::AMS_HOST)),
      geometry((space_dimension + 1) * edges),
      boundary(nodes, false)
{
  auto* connectivity = edge_index.data<int64_t>();
  for (int vertex = 0; vertex < nodes; ++vertex)
    for (int axis = 0; axis < space_dimension; ++axis)
      coordinates[space_dimension * vertex + axis] =
          static_cast<float>(mesh.GetVertex(vertex)[axis]);
  for (int element = 0; element < mesh.GetNBE(); ++element) {
    mfem::Array<int> vertices;
    mesh.GetBdrElementVertices(element, vertices);
    for (int vertex : vertices)
      boundary[vertex] = true;
  }
  for (int edge = 0; edge < edges / 2; ++edge) {
    mfem::Array<int> vertices;
    if (dimension == 1)
      mesh.GetElementVertices(edge, vertices);
    else
      mesh.GetEdgeVertices(edge, vertices);
    for (int direction = 0; direction < 2; ++direction) {
      const int index = 2 * edge + direction;
      const int source = vertices[direction];
      const int destination = vertices[1 - direction];
      connectivity[index] = source;
      connectivity[edges + index] = destination;
      const auto* a = mesh.GetVertex(source);
      const auto* b = mesh.GetVertex(destination);
      const int width = space_dimension + 1;
      double squared_length = 0.0;
      for (int axis = 0; axis < space_dimension; ++axis) {
        const double displacement = b[axis] - a[axis];
        geometry[width * index + axis] = static_cast<float>(displacement);
        squared_length += displacement * displacement;
      }
      geometry[width * index + space_dimension] =
          static_cast<float>(std::sqrt(squared_length));
    }
  }
}

/// Combine supplied inputs with shared connections, retaining their storage owner.
ams::AMSHomogeneousGraph VertexGraph::Assemble(ams::AMSTensor node_features,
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
