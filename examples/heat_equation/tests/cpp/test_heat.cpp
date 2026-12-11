// Copyright 2026 Lawrence Livermore National Security, LLC and other
// AMSLib Project Developers
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * Check AMS numerical heat changes and accepted/rejected step application.
 * With no model or recording selected, AMS must return the numerical solver's
 * temperature change and report that it used the solver rather than a model.
 * The test confirms that evaluation leaves temperatures and time unchanged
 * and that malformed or nonfinite changes cannot be applied. It also checks
 * that cached input arrays stay allocated and show each step's temperatures.
 */

#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "surrogate_step.hpp"

/// Throw a test failure when condition is false.
void Require(bool condition)
{
  if (!condition) throw std::runtime_error("Heat assertion failed");
}

/// Check AMS reference changes, cached inputs, one-time application, and rejection.
int main()
{
  ams::AMSInit();
  const auto abstract =
      ams::AMSRegisterAbstractModel("heat_reference_test", 0.0, "", false);
  const auto executor = ams::AMSCreateExecutor(abstract, 0, 1);
  try {
    heat::HeatSolver solver("", 4, 0, 0.01, {});
    const mfem::Vector initial(solver.State());
    const auto delta = solver.ReferenceIncrement();
    Require(solver.Step() == 0 && solver.Time() == 0);
    for (int i = 0; i < initial.Size(); ++i)
      Require(initial[i] == solver.State()[i]);

    // Check the backward Euler equation independently on unconstrained rows.
    auto* space = const_cast<mfem::FiniteElementSpace*>(&solver.Space());
    mfem::BilinearForm mass(space), stiffness(space);
    mfem::ConstantCoefficient conductivity(1.0);
    mass.AddDomainIntegrator(
        std::make_unique<mfem::MassIntegrator>().release());
    stiffness.AddDomainIntegrator(
        std::make_unique<mfem::DiffusionIntegrator>(conductivity).release());
    mass.Assemble();
    mass.Finalize();
    stiffness.Assemble();
    stiffness.Finalize();
    mfem::Vector next(initial);
    next += delta;
    mfem::Vector residual(initial.Size()), diffusion(initial.Size());
    mass.Mult(delta, residual);
    stiffness.Mult(next, diffusion);
    residual.Add(0.01, diffusion);
    mfem::Array<int> attributes(solver.Mesh().bdr_attributes.Max());
    attributes = 1;
    const auto essential =
        ams::examples::EssentialVertexMask(solver.Space(), attributes);
    for (int i = 0; i < residual.Size(); ++i) {
      if (!essential[i])
        Require(std::abs(residual[i]) < 1e-11);
      else
        Require(next[i] == 0.0);
    }

    heat::HeatFeatures features(solver);
    const auto& graph = features.Build(solver);
    const auto* nodes = graph.node_features.data<float>();
    const auto* edges = graph.edge_features.data<float>();
    const auto* connections = graph.edge_index.data<int64_t>();
    const auto* globals = graph.global_features.data<float>();
    const std::vector<float> original_nodes(nodes,
                                            nodes +
                                                graph.node_features.elements());
    const std::vector<float> original_edges(edges,
                                            edges +
                                                graph.edge_features.elements());
    const std::vector<int64_t> original_connections(
        connections, connections + graph.edge_index.elements());
    for (int vertex = 0; vertex < initial.Size(); ++vertex) {
      Require(nodes[7 * vertex] ==
              static_cast<float>(solver.Mesh().GetVertex(vertex)[0]));
      Require(nodes[7 * vertex + 1] ==
              static_cast<float>(solver.Mesh().GetVertex(vertex)[1]));
      Require(nodes[7 * vertex + 2] == static_cast<float>(initial[vertex]));
      Require(nodes[7 * vertex + 3] == 1.0f);
      Require(nodes[7 * vertex + 4] == 0.0f);
      Require(nodes[7 * vertex + 5] == (essential[vertex] ? 1.0f : 0.0f));
      Require(nodes[7 * vertex + 6] == (essential[vertex] ? 1.0f : 0.0f));
    }
    Require(globals[0] == static_cast<float>(solver.TimeStep()));
    Require(globals[1] == 0.0f);

    // AMS must call the numerical solver once and return the same change.
    const int solves_before_evaluation = solver.Solves();
    auto candidate = heat::Evaluate(solver, features, executor);
    Require(!candidate.used_surrogate && candidate.increment.has_value());
    Require(candidate.step == 0 && solver.Step() == 0 && solver.Time() == 0);
    Require(solver.Solves() == solves_before_evaluation + 1);
    for (int i = 0; i < initial.Size(); ++i) {
      Require(std::abs((*candidate.increment)[i] - delta[i]) < 1e-12);
      Require(solver.State()[i] == initial[i]);
    }
    heat::Commit(solver, candidate);
    Require(solver.Step() == 1 && solver.Time() == 0.01);

    // Refresh the same graph. Only the temperature column and time can change.
    const auto& refreshed = features.Build(solver);
    Require(&refreshed == &graph);
    Require(refreshed.node_features.data<float>() == nodes);
    Require(refreshed.edge_features.data<float>() == edges);
    Require(refreshed.edge_index.data<int64_t>() == connections);
    Require(refreshed.global_features.data<float>() == globals);
    bool changed = false;
    for (int vertex = 0; vertex < initial.Size(); ++vertex) {
      Require(nodes[7 * vertex + 2] ==
              static_cast<float>(solver.State()[vertex]));
      changed |= nodes[7 * vertex + 2] != original_nodes[7 * vertex + 2];
      for (int column = 0; column < 7; ++column)
        if (column != 2)
          Require(nodes[7 * vertex + column] ==
                  original_nodes[7 * vertex + column]);
    }
    Require(changed);
    for (int i = 0; i < graph.edge_features.elements(); ++i)
      Require(edges[i] == original_edges[i]);
    for (int i = 0; i < graph.edge_index.elements(); ++i)
      Require(connections[i] == original_connections[i]);
    Require(globals[0] == static_cast<float>(solver.TimeStep()));
    Require(globals[1] == static_cast<float>(solver.Time()));
    bool rejected = false;
    try {
      heat::Commit(solver, candidate);
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    Require(rejected && solver.Step() == 1);

    auto tensor = heat::IncrementTensor(delta);
    tensor.data<double>()[0] = std::numeric_limits<double>::quiet_NaN();
    rejected = false;
    try {
      heat::ValidateIncrement(tensor, initial.Size());
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    Require(rejected && solver.Step() == 1);
    mfem::Vector invalid(delta);
    invalid[0] = std::numeric_limits<double>::infinity();
    const mfem::Vector committed(solver.State());
    rejected = false;
    try {
      solver.Commit(invalid);
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    Require(rejected && solver.Step() == 1);
    for (int i = 0; i < committed.Size(); ++i)
      Require(committed[i] == solver.State()[i]);
    ams::AMSDestroyExecutor(executor);
    ams::AMSFinalize();
  } catch (...) {
    ams::AMSDestroyExecutor(executor);
    ams::AMSFinalize();
    throw;
  }
  return 0;
}
