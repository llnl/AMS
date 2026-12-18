// Copyright 2026 Lawrence Livermore National Security, LLC and other
// AMSLib Project Developers
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * Combine shared mesh geometry with heat-specific physical inputs.
 * Every graph describes the temperatures before a proposed time step.
 */

#include "heat_features.hpp"

#include "mfem/p1_vertex_graph.hpp"

namespace heat
{
namespace
{
/// Create the initial heat inputs, keeping the mesh connectivity storage alive.
ams::AMSHomogeneousGraph CreateHeatGraph(const HeatSolver& solver)
{
  ams::examples::P1VertexGraph topology(solver.Mesh(), solver.Space());
  auto graph = topology.Assemble(
      ams::AMSTensor::create<float>({topology.nodes, 7}, {7, 1}, ams::AMS_HOST),
      ams::AMSTensor::create<float>({topology.edges, 4}, {4, 1}, ams::AMS_HOST),
      ams::AMSTensor::create<float>({2}, {1}, ams::AMS_HOST));
  mfem::Array<int> attributes(solver.Mesh().bdr_attributes.Size()
                                  ? solver.Mesh().bdr_attributes.Max()
                                  : 0);
  attributes = 1;
  const auto essential =
      ams::examples::EssentialVertexMask(solver.Space(), attributes);
  const auto source =
      ams::examples::SampleVertices(solver.Mesh(),
                                    SourceField(solver.Config().source));
  auto* nf = graph.node_features.data<float>();
  for (int vertex = 0; vertex < topology.nodes; ++vertex) {
    nf[7 * vertex] = topology.coordinates[2 * vertex];
    nf[7 * vertex + 1] = topology.coordinates[2 * vertex + 1];
    nf[7 * vertex + 2] = static_cast<float>(solver.State()[vertex]);
    nf[7 * vertex + 3] = static_cast<float>(solver.Config().conductivity);
    nf[7 * vertex + 4] = source[vertex];
    nf[7 * vertex + 5] = topology.boundary[vertex] ? 1.0f : 0.0f;
    nf[7 * vertex + 6] = essential[vertex] ? 1.0f : 0.0f;
  }
  auto* ef = graph.edge_features.data<float>();
  for (int edge = 0; edge < topology.edges; ++edge) {
    for (int channel = 0; channel < 3; ++channel)
      ef[4 * edge + channel] = topology.geometry[3 * edge + channel];
    ef[4 * edge + 3] = static_cast<float>(solver.Config().conductivity);
  }
  graph.global_features.data<float>()[0] =
      static_cast<float>(solver.TimeStep());
  graph.global_features.data<float>()[1] = static_cast<float>(solver.Time());
  return graph;
}
}  // namespace

/// Allocate the heat inputs once and keep them for all subsequent evaluations.
HeatFeatures::HeatFeatures(const HeatSolver& solver)
    : graph_(CreateHeatGraph(solver))
{
}

/// Refresh current temperatures and time in the same arrays used for prior steps.
const ams::AMSHomogeneousGraph& HeatFeatures::Build(const HeatSolver& solver)
{
  auto* nodes = graph_.node_features.data<float>();
  for (int vertex = 0; vertex < graph_.node_features.shape()[0]; ++vertex)
    nodes[7 * vertex + 2] = static_cast<float>(solver.State()[vertex]);
  graph_.global_features.data<float>()[1] = static_cast<float>(solver.Time());
  return graph_;
}

/// Copy the numerical temperature changes into the AMS recording output format.
ams::AMSTensor IncrementTensor(const mfem::Vector& increment)
{
  auto tensor = ams::AMSTensor::create<double>({increment.Size(), 1},
                                               {1, 1},
                                               ams::AMS_HOST);
  for (int i = 0; i < increment.Size(); ++i)
    tensor.data<double>()[i] = increment[i];
  return tensor;
}
}  // namespace heat
