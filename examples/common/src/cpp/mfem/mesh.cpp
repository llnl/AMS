// Copyright 2026 Lawrence Livermore National Security, LLC and other
// AMSLib Project Developers
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * Load meshes and map their numerical values to mesh vertices.
 * MFEM supplies the mesh representation; these functions prepare it for graph inputs.
 */

#include "mfem/mesh.hpp"

#include <stdexcept>

namespace ams::examples
{
/// Return a mesh read from path or generated on the unit square, then refined.
std::unique_ptr<mfem::Mesh> LoadMesh(const std::string& path,
                                     int cells,
                                     int refinements)
{
  if (cells < 2 || refinements < 0)
    throw std::invalid_argument("Mesh cells must be >= 2 and refinement >= 0");
  auto mesh = path.empty()
                  ? std::make_unique<mfem::Mesh>(mfem::Mesh::MakeCartesian2D(
                        cells, cells, mfem::Element::TRIANGLE, true, 1.0, 1.0))
                  : std::make_unique<mfem::Mesh>(path.c_str(), 1, 1);
  for (int level = 0; level < refinements; ++level)
    mesh->UniformRefinement();
  return mesh;
}

/// Reject meshes/spaces that cannot be represented by one scalar per vertex.
void ValidateP1Space(const mfem::Mesh& mesh,
                     const mfem::FiniteElementSpace& space)
{
  const auto* collection = space.FEColl();
  if (space.GetMesh() != &mesh || mesh.Dimension() != 2 ||
      mesh.SpaceDimension() != 2 || space.GetVDim() != 1 ||
      collection->GetOrder() != 1 ||
      dynamic_cast<const mfem::H1_FECollection*>(collection) == nullptr ||
      space.GetTrueVSize() != mesh.GetNV()) {
    throw std::invalid_argument("Requires serial scalar 2D H1/P1 vertex graph");
  }
#ifdef MFEM_USE_MPI
  if (dynamic_cast<const mfem::ParFiniteElementSpace*>(&space) != nullptr)
    throw std::invalid_argument(
        "Parallel finite element spaces are unsupported");
#endif
  for (int vertex = 0; vertex < mesh.GetNV(); ++vertex) {
    mfem::Array<int> dofs;
    space.GetVertexDofs(vertex, dofs);
    if (dofs.Size() != 1 || dofs[0] != vertex)
      throw std::invalid_argument("Requires vertex-to-DOF identity");
  }
}

/// Return true at vertices fixed by the selected boundary attribute markers.
std::vector<bool> EssentialVertexMask(const mfem::FiniteElementSpace& space,
                                      const mfem::Array<int>& attributes)
{
  ValidateP1Space(*space.GetMesh(), space);
  mfem::Array<int> essential;
  space.GetEssentialTrueDofs(attributes, essential);
  std::vector<bool> mask(space.GetMesh()->GetNV(), false);
  for (int dof : essential)
    mask[dof] = true;
  return mask;
}
}  // namespace ams::examples
