// Copyright 2026 Lawrence Livermore National Security, LLC and other
// AMSLib Project Developers
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * Create and inspect MFEM meshes for vertex-based surrogate inputs.
 * A mesh describes points and elements representing the simulated domain.
 * The helpers below return meshes and fixed-value flags; they do not solve physics.
 */

#pragma once

#include <memory>
#include <string>
#include <vector>

#include "mfem.hpp"

namespace ams::examples
{
/// Read the mesh at path, or create a triangulated unit square if path is empty.
/// cells is the number of square cells per side for a generated mesh (at least 2).
/// Apply refinements uniform refinements, then return the owned mesh.
std::unique_ptr<mfem::Mesh> LoadMesh(const std::string& path,
                                     int cells = 8,
                                     int refinements = 0);
/// Check that mesh and space represent one scalar value per vertex in 2D.
/// The supported MFEM H1/P1 space interpolates values linearly between vertices.
/// Reject other spaces or a value ordering that does not match vertex ordering.
void ValidateP1Space(const mfem::Mesh& mesh,
                     const mfem::FiniteElementSpace& space);
/// Return one flag per vertex: true where the caller fixes the value.
/// attributes marks the chosen boundary labels; attribute i uses entry i-1.
/// Check the supported space before mapping fixed degrees of freedom to vertices.
std::vector<bool> EssentialVertexMask(const mfem::FiniteElementSpace& space,
                                      const mfem::Array<int>& attributes);
}  // namespace ams::examples
