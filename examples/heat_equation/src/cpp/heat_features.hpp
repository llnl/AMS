// Copyright 2026 Lawrence Livermore National Security, LLC and other
// AMSLib Project Developers
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * Describe the current heat state as input arrays for AMS.
 * Features are the values a model receives: positions, temperatures, material
 * properties, heating, boundary flags, connection geometry, and time.
 */

#pragma once

#include "AMSGraph.hpp"
#include "heat_solver.hpp"

namespace heat
{
/// Version label for the heat columns and destination-minus-source edge direction.
inline constexpr const char* FeatureContract = "heat_edges_src_to_dst_v2";

/// A reusable heat input graph with fixed mesh, source, and boundary values.
/// Build updates its current temperatures and time before model evaluation.
class HeatFeatures
{
  ams::AMSHomogeneousGraph graph_;

public:
  /// Allocate the input arrays once and fill mesh, source, and boundary values.
  explicit HeatFeatures(const HeatSolver& solver);
  /// Update temperatures and time and return the cached heat input graph.
  /// Node columns: x, y, temperature, conductivity, source, boundary, fixed flag.
  /// Edge columns: dx, dy, length, conductivity. Global values: time step, time.
  /// Use the same mesh and stationary configuration supplied to the constructor.
  /// The reference is valid while this object lives. Each Build updates the same
  /// arrays; finish using the current inputs before calling Build again.
  const ams::AMSHomogeneousGraph& Build(const HeatSolver& solver);
};
/// Copy temperature changes into an owned CPU double array with shape [N, 1].
/// This becomes the numerical answer recorded by AMS as node delta_u.
ams::AMSTensor IncrementTensor(const mfem::Vector& increment);
}  // namespace heat
