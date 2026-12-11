// Copyright 2026 Lawrence Livermore National Security, LLC and other
// AMSLib Project Developers
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * Evaluate a position-dependent scalar function at every mesh vertex.
 * For example, a heat source can be sampled to produce one input value per point.
 */

#pragma once

#include <functional>
#include <vector>

#include "mfem.hpp"

namespace ams::examples
{
/// A caller-provided function taking a position vector and returning one number.
using ScalarField = std::function<mfem::real_t(const mfem::Vector&)>;
/// Return field(position) for every vertex, in mesh vertex order.
/// mesh supplies the coordinates; field supplies the quantity to sample.
/// The returned vector owns its float values.
std::vector<float> SampleVertices(const mfem::Mesh& mesh,
                                  const ScalarField& field);
}  // namespace ams::examples
