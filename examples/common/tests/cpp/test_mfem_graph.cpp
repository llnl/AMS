// Copyright 2026 Lawrence Livermore National Security, LLC and other
// AMSLib Project Developers
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * Check shared MFEM graph helpers in one, two and three dimensions.
 * These assertions cover connections, displacement signs, boundary mapping,
 * field sampling, shared-storage lifetime, and unsupported-space rejection.
 */

#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <utility>

#include "mfem/field_sampling.hpp"
#include "mfem/vertex_graph.hpp"

/// Throw a test failure when condition is false.
void Require(bool condition)
{
  if (!condition) throw std::runtime_error("MFEM graph assertion failed");
}

/// Create zero-valued input tables for checks of shared mesh connectivity.
ams::AMSHomogeneousGraph MakeGraph(ams::examples::VertexGraph& topology)
{
  auto nodes =
      ams::AMSTensor::create<float>({topology.nodes, 1}, {1, 1}, ams::AMS_HOST);
  auto edges =
      ams::AMSTensor::create<float>({topology.edges, 1}, {1, 1}, ams::AMS_HOST);
  auto globals = ams::AMSTensor::create<float>({1}, {1}, ams::AMS_HOST);
  std::fill_n(nodes.data<float>(), nodes.elements(), 0.0f);
  std::fill_n(edges.data<float>(), edges.elements(), 0.0f);
  globals.data<float>()[0] = 0.0f;
  return topology.Assemble(std::move(nodes),
                           std::move(edges),
                           std::move(globals));
}

/// Check geometry, scalar vertex mapping and ownership for one supplied mesh.
void CheckMesh(std::unique_ptr<mfem::Mesh> mesh)
{
  mfem::H1_FECollection collection(1, mesh->Dimension());
  mfem::FiniteElementSpace space(mesh.get(), &collection);
  ams::examples::VertexGraph graph(*mesh, space);
  const int width = mesh->SpaceDimension();
  Require(graph.dimension == mesh->Dimension());
  Require(graph.space_dimension == width);
  Require(graph.coordinates.size() == static_cast<size_t>(graph.nodes * width));
  Require(graph.geometry.size() ==
          static_cast<size_t>(graph.edges * (width + 1)));
  Require(graph.edges > 0);
  Require(graph.edges ==
          2 * (graph.dimension == 1 ? mesh->GetNE() : mesh->GetNEdges()));
  const auto* connections = graph.edge_index.data<int64_t>();
  for (int edge = 0; edge < graph.edges; ++edge) {
    const int source = connections[edge];
    const int destination = connections[graph.edges + edge];
    Require(source == connections[graph.edges + (edge ^ 1)]);
    Require(destination == connections[edge ^ 1]);
    double squared_length = 0.0;
    for (int axis = 0; axis < width; ++axis) {
      const auto expected =
          mesh->GetVertex(destination)[axis] - mesh->GetVertex(source)[axis];
      Require(std::abs(graph.geometry[(width + 1) * edge + axis] - expected) <
              1e-6);
      Require(std::abs(graph.coordinates[width * source + axis] -
                       mesh->GetVertex(source)[axis]) < 1e-6);
      squared_length += expected * expected;
    }
    Require(std::abs(graph.geometry[(width + 1) * edge + width] -
                     std::sqrt(squared_length)) < 1e-6);
  }
  std::vector<bool> boundary(graph.nodes, false);
  for (int element = 0; element < mesh->GetNBE(); ++element) {
    mfem::Array<int> vertices;
    mesh->GetBdrElementVertices(element, vertices);
    for (int vertex : vertices)
      boundary[vertex] = true;
  }
  Require(graph.boundary == boundary);

  // Assembled graphs share connectivity and retain it after the helper dies.
  std::weak_ptr<void> owner;
  {
    auto retained = [&]() {
      ams::examples::VertexGraph temporary(*mesh, space);
      owner = temporary.edge_index.lifetimeToken();
      auto first = MakeGraph(temporary);
      auto second = MakeGraph(temporary);
      Require(first.edge_index.data<int64_t>() ==
              temporary.edge_index.data<int64_t>());
      Require(first.edge_index.data<int64_t>() ==
              second.edge_index.data<int64_t>());
      return first;
    }();
    Require(!owner.expired());
    for (int i = 0; i < 2 * graph.edges; ++i)
      Require(retained.edge_index.data<int64_t>()[i] == connections[i]);
  }
  Require(owner.expired());
  mfem::Array<int> attributes(mesh->bdr_attributes.Max());
  attributes = 0;
  attributes[0] = 1;
  const auto mask = ams::examples::EssentialVertexMask(space, attributes);
  int essential = 0;
  for (int vertex = 0; vertex < graph.nodes; ++vertex) {
    Require(!mask[vertex] || graph.boundary[vertex]);
    essential += mask[vertex] ? 1 : 0;
  }
  Require(essential > 0);
  const auto field = [](const mfem::Vector& x) {
    double value = 0.0;
    for (int axis = 0; axis < x.Size(); ++axis)
      value += (axis + 1) * x[axis];
    return value;
  };
  const auto samples = ams::examples::SampleVertices(*mesh, field);
  for (int vertex = 0; vertex < graph.nodes; ++vertex) {
    mfem::Vector point(width);
    for (int axis = 0; axis < width; ++axis)
      point[axis] = mesh->GetVertex(vertex)[axis];
    Require(std::abs(samples[vertex] - field(point)) < 1e-6);
  }
  mfem::H1_FECollection higher_order(2, mesh->Dimension());
  mfem::FiniteElementSpace unsupported(mesh.get(), &higher_order);
  bool rejected = false;
  try {
    ams::examples::VertexGraph invalid(*mesh, unsupported);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  Require(rejected);
  mfem::FiniteElementSpace vector_space(mesh.get(), &collection, 2);
  rejected = false;
  try {
    ams::examples::ValidateVertexSpace(*mesh, vector_space);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  Require(rejected);
}

/// Check all seven native MFEM volume shapes, or the file passed by Python.
int main(int argc, char** argv)
{
  if (argc == 2) {
    CheckMesh(ams::examples::LoadMesh(argv[1]));
    return 0;
  }
  Require(argc == 1);
  CheckMesh(std::make_unique<mfem::Mesh>(mfem::Mesh::MakeCartesian1D(3)));
  for (auto geometry : {mfem::Element::TRIANGLE, mfem::Element::QUADRILATERAL})
    CheckMesh(std::make_unique<mfem::Mesh>(
        mfem::Mesh::MakeCartesian2D(2, 3, geometry, true)));
  for (auto geometry : {mfem::Element::TETRAHEDRON,
                        mfem::Element::HEXAHEDRON,
                        mfem::Element::WEDGE,
                        mfem::Element::PYRAMID})
    CheckMesh(std::make_unique<mfem::Mesh>(
        mfem::Mesh::MakeCartesian3D(2, 2, 2, geometry)));
  return 0;
}
