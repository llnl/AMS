// Copyright 2026 Lawrence Livermore National Security, LLC and other
// AMSLib Project Developers
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * Ask AMS for a temperature change, check it, and apply it once.
 * A surrogate is a learned predictor used in place of the numerical solver.
 * A candidate holds a proposed change before it is applied to the simulation.
 */

#pragma once

#include <optional>

#include "AMS.h"
#include "heat_features.hpp"

namespace heat
{
/// A proposed temperature change tied to the current simulation step.
struct Candidate {
  /// Owned change; empty after application.
  std::optional<mfem::Vector> increment;
  /// Step whose current temperatures produced this proposal.
  int step;
  /// True if AMS used the learned model to answer.
  bool used_surrogate;
};
/// Return an owned CPU vector from a proposed AMS output array.
/// Require shape [nodes, 1], contiguous floating values, and no NaN/infinity.
mfem::Vector ValidateIncrement(ams::AMSTensor& tensor, int nodes);
/// Ask executor for the next change using the current solver/features graph.
/// AMS can answer with the model or call the supplied numerical solver function.
/// Return a validated candidate whose used_surrogate field identifies a model
/// answer; leave current temperatures and time unchanged.
Candidate Evaluate(HeatSolver& solver,
                   HeatFeatures& features,
                   ams::AMSExecutor executor);
/// Apply candidate once and clear its stored change.
/// Reject a consumed candidate or one proposed for a different simulation step.
void Commit(HeatSolver& solver, Candidate& candidate);
}  // namespace heat
