// Copyright 2026 Lawrence Livermore National Security, LLC and other
// AMSLib Project Developers
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * Compute heat diffusion with MFEM and apply accepted temperature changes.
 * The numerical solver supplies the answers used to teach and check the surrogate.
 */

#include "heat_solver.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>

namespace heat
{
namespace
{
/// Load only a 2D heat mesh before constructing the dimension-specific FE space.
std::unique_ptr<mfem::Mesh> LoadHeatMesh(const std::string& path,
                                         int cells,
                                         int refinements)
{
  auto mesh = ams::examples::LoadMesh(path, cells, refinements);
  if (mesh->Dimension() != 2 || mesh->SpaceDimension() != 2)
    throw std::invalid_argument(
        "The heat example requires a two-dimensional mesh");
  return mesh;
}
}  // namespace
/// Return the requested stationary heating function, rejecting unknown modes.
ams::examples::ScalarField SourceField(const std::string& mode)
{
  if (mode == "none") return [](const mfem::Vector&) { return 0.0; };
  if (mode == "constant") return [](const mfem::Vector&) { return 1.0; };
  if (mode == "gaussian")
    return [](const mfem::Vector& x) {
      return 10.0 * std::exp(-50.0 * ((x[0] - 0.5) * (x[0] - 0.5) +
                                      (x[1] - 0.5) * (x[1] - 0.5)));
    };
  throw std::invalid_argument("Source must be none, constant, or gaussian");
}

/// Initialize mesh temperatures and the backward Euler system for these settings.
HeatSolver::HeatSolver(const std::string& mesh,
                       int cells,
                       int refinements,
                       double dt,
                       const Configuration& configuration)
    : configuration_(configuration),
      dt_(dt),
      mesh_(LoadHeatMesh(mesh, cells, refinements)),
      space_(mesh_.get(), &collection_),
      state_(&space_),
      conductivity_(configuration.conductivity),
      source_(SourceField(configuration.source)),
      mass_(&space_),
      stiffness_(&space_),
      load_(&space_)
{
  if (!std::isfinite(dt) || dt <= 0.0 ||
      !std::isfinite(configuration.conductivity) ||
      configuration.conductivity <= 0.0)
    throw std::invalid_argument(
        "dt and conductivity must be finite and positive");
  ams::examples::ValidateVertexSpace(*mesh_, space_);
  mfem::Array<int> attributes(
      mesh_->bdr_attributes.Size() ? mesh_->bdr_attributes.Max() : 0);
  attributes = 1;
  space_.GetEssentialTrueDofs(attributes, essential_);
  mfem::FunctionCoefficient initial([](const mfem::Vector& x) {
    return std::exp(
        -50.0 * ((x[0] - 0.3) * (x[0] - 0.3) + (x[1] - 0.3) * (x[1] - 0.3)));
  });
  state_.ProjectCoefficient(initial);
  for (int dof : essential_)
    state_[dof] = 0.0;
  // MFEM takes ownership of the integrators passed to these forms.
  mass_.AddDomainIntegrator(std::make_unique<mfem::MassIntegrator>().release());
  stiffness_.AddDomainIntegrator(
      std::make_unique<mfem::DiffusionIntegrator>(conductivity_).release());
  load_.AddDomainIntegrator(
      std::make_unique<mfem::DomainLFIntegrator>(source_).release());
  mass_.Assemble();
  mass_.Finalize();
  stiffness_.Assemble();
  stiffness_.Finalize();
  load_.Assemble();
  system_.reset(mfem::Add(1.0, mass_.SpMat(), dt_, stiffness_.SpMat()));
  system_->EliminateBC(essential_, mfem::Operator::DIAG_ONE);
}

/// Solve the next numerical heat step and return its temperature change.
/// Count the solve, but leave the current temperatures and time untouched.
mfem::Vector HeatSolver::ReferenceIncrement()
{
  ++solves_;
  mfem::Vector rhs(state_.Size());
  mass_.Mult(state_, rhs);
  rhs.Add(dt_, load_);
  for (int dof : essential_)
    rhs[dof] = 0.0;
  mfem::Vector next(state_.Size());
  next = 0.0;
  mfem::DSmoother preconditioner;
  mfem::CGSolver solver;
  solver.SetPreconditioner(preconditioner);
  solver.SetOperator(*system_);
  solver.SetRelTol(1e-12);
  solver.SetAbsTol(1e-14);
  solver.SetMaxIter(500);
  solver.SetPrintLevel(0);
  solver.Mult(rhs, next);
  if (!solver.GetConverged()) throw std::runtime_error("Heat CG solve failed");
  mfem::Vector residual(next.Size());
  system_->Mult(next, residual);
  residual -= rhs;
  if (!std::isfinite(residual.Norml2()) ||
      residual.Norml2() > 1e-10 * rhs.Norml2() + 1e-13)
    throw std::runtime_error("Heat solve residual exceeds tolerance");
  next -= state_;
  return next;
}

/// Apply a finite temperature change, enforce zero outside values, and advance time.
void HeatSolver::Commit(const mfem::Vector& increment)
{
  if (increment.Size() != state_.Size() ||
      step_ == std::numeric_limits<int>::max() ||
      !std::isfinite((step_ + 1) * dt_))
    throw std::invalid_argument("Invalid heat increment or next time");
  mfem::Vector next(state_);
  for (int i = 0; i < increment.Size(); ++i) {
    if (!std::isfinite(increment[i]) ||
        !std::isfinite(state_[i] + increment[i]))
      throw std::invalid_argument("Heat increment produces a nonfinite state");
    next[i] += increment[i];
  }
  for (int dof : essential_)
    next[dof] = 0.0;
  state_ = next;
  ++step_;
}
}  // namespace heat
