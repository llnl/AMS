// Copyright 2026 Lawrence Livermore National Security, LLC and other
// AMSLib Project Developers
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * Convert a scalar function of position into values at mesh points.
 */

#include "mfem/field_sampling.hpp"

namespace ams::examples
{
/// Evaluate field at each mesh vertex and return an owned vector of float values.
std::vector<float> SampleVertices(const mfem::Mesh& mesh,
                                  const ScalarField& field)
{
  std::vector<float> values(mesh.GetNV());
  mfem::Vector point(mesh.SpaceDimension());
  for (int vertex = 0; vertex < mesh.GetNV(); ++vertex) {
    for (int axis = 0; axis < point.Size(); ++axis)
      point[axis] = mesh.GetVertex(vertex)[axis];
    values[vertex] = static_cast<float>(field(point));
  }
  return values;
}
}  // namespace ams::examples
