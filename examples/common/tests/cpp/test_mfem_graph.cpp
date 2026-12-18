// Copyright 2026 Lawrence Livermore National Security, LLC and other
// AMSLib Project Developers
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * Check shared MFEM graph helpers using a small triangular mesh.
 * These assertions cover connections, displacement signs, boundary mapping,
 * field sampling, shared-storage lifetime, and unsupported-space rejection.
 */

#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <utility>

#include "mfem/field_sampling.hpp"
#include "mfem/p1_vertex_graph.hpp"

/// Throw a test failure when condition is false.
void Require(bool condition)
{
  if (!condition) throw std::runtime_error("MFEM graph assertion failed");
}

/// Create zero-valued input tables for checks of shared mesh connectivity.
ams::AMSHomogeneousGraph MakeGraph(ams::examples::P1VertexGraph& topology)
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

/// Build a small graph, check its stored arrays and samples, and return 0 on success.
int main()
{
  auto mesh = ams::examples::LoadMesh("", 3);
  mfem::H1_FECollection collection(1, 2);
  mfem::FiniteElementSpace space(mesh.get(), &collection);
  ams::examples::P1VertexGraph graph(*mesh, space);
  const auto* connections = graph.edge_index.data<int64_t>();
  for (int edge = 0; edge < graph.edges; ++edge) {
    const int source = connections[edge];
    const int destination = connections[graph.edges + edge];
    Require(source == connections[graph.edges + (edge ^ 1)]);
    Require(destination == connections[edge ^ 1]);
    for (int axis = 0; axis < 2; ++axis) {
      const auto expected =
          mesh->GetVertex(destination)[axis] - mesh->GetVertex(source)[axis];
      Require(std::abs(graph.geometry[3 * edge + axis] - expected) < 1e-7);
    }
  }

  // Both results share the source allocation. A result keeps it alive after its
  // mesh helper dies, and releases it when the last graph is destroyed.
  std::weak_ptr<void> owner;
  {
    auto retained = [&]() {
      ams::examples::P1VertexGraph temporary(*mesh, space);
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
  const auto samples =
      ams::examples::SampleVertices(*mesh, [](const mfem::Vector& x) {
        return x[0] + 2.0 * x[1];
      });
  for (int vertex = 0; vertex < graph.nodes; ++vertex)
    Require(std::abs(samples[vertex] - (mesh->GetVertex(vertex)[0] +
                                        2 * mesh->GetVertex(vertex)[1])) <
            1e-6);
  mfem::H1_FECollection higher_order(2, 2);
  mfem::FiniteElementSpace unsupported(mesh.get(), &higher_order);
  bool rejected = false;
  try {
    ams::examples::ValidateP1Space(*mesh, unsupported);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  Require(rejected);
  return 0;
}
