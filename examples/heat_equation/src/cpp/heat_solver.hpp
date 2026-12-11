// Copyright 2026 Lawrence Livermore National Security, LLC and other
// AMSLib Project Developers
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * Store the heat simulation and compute numerical next-step temperature changes.
 * There is one temperature at each mesh vertex; outside temperatures are fixed
 * at zero. A proposed change is applied only when Commit is called.
 */

#pragma once

#include <memory>
#include <string>

#include "mfem/field_sampling.hpp"
#include "mfem/mesh.hpp"

namespace heat
{
/// Heat settings: a constant spreading coefficient and a stationary source.
struct Configuration {
  /// Positive coefficient controlling heat spreading.
  double conductivity = 1.0;
  /// Heating mode: none, constant, or gaussian.
  std::string source = "none";
};

/// Return the selected heating function of position.
/// none returns 0, constant returns 1, and gaussian peaks at 10 at (0.5, 0.5).
ams::examples::ScalarField SourceField(const std::string& mode);

/// A numerical heat solver with current temperatures, time, and solve count.
/// The supported problem is 2D with constant conductivity and backward Euler steps.
class HeatSolver
{
  Configuration configuration_;
  double dt_;
  int step_ = 0;
  int solves_ = 0;
  std::unique_ptr<mfem::Mesh> mesh_;
  mfem::H1_FECollection collection_{1, 2};
  mfem::FiniteElementSpace space_;
  mfem::GridFunction state_;
  mfem::Array<int> essential_;
  mfem::ConstantCoefficient conductivity_;
  mfem::FunctionCoefficient source_;
  mfem::BilinearForm mass_;
  mfem::BilinearForm stiffness_;
  mfem::LinearForm load_;
  std::unique_ptr<mfem::SparseMatrix> system_;

public:
  /// Create a heat state with a smooth warm spot centered at (0.3, 0.3).
  /// mesh is a file path, or empty for a unit square with cells square cells per side.
  /// Apply refinements, set time step dt, and prepare the configured numerical solver.
  HeatSolver(const std::string& mesh,
             int cells,
             int refinements,
             double dt,
             const Configuration& configuration);
  /// Compute and return next temperature minus current temperature at each point.
  /// Keep temperatures and time unchanged; increment the numerical solve counter.
  mfem::Vector ReferenceIncrement();
  /// Add a finite, correctly sized increment and advance time by one step.
  /// Outside values stay zero. Reject invalid changes before replacing the state.
  void Commit(const mfem::Vector& increment);
  /// Return the mesh describing the temperature points and elements.
  const mfem::Mesh& Mesh() const { return *mesh_; }
  /// Return the MFEM representation assigning one temperature value per vertex.
  const mfem::FiniteElementSpace& Space() const { return space_; }
  /// Return the current temperatures in mesh vertex order.
  const mfem::GridFunction& State() const { return state_; }
  /// Return the selected conductivity and stationary source mode.
  const Configuration& Config() const { return configuration_; }
  /// Return the simulated time advanced by each accepted step.
  double TimeStep() const { return dt_; }
  /// Return the current simulated time: completed steps times time step.
  double Time() const { return step_ * dt_; }
  /// Return the number of applied temperature changes.
  int Step() const { return step_; }
  /// Return the number of numerical next-step solves requested so far.
  int Solves() const { return solves_; }
};
}  // namespace heat
