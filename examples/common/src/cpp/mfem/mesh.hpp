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
/// refinements is the number of times to split every element into smaller pieces.
/// Return the resulting mesh with its storage owned by the caller.
std::unique_ptr<mfem::Mesh> LoadMesh(const std::string& path,
                                     int cells = 8,
                                     int refinements = 0);
/// Check that the solver stores one number, such as temperature, per mesh point.
/// space describes these numerical values and how they vary between points.
/// Require point indices to match value indices; return normally on success or
/// throw std::invalid_argument if the mesh or numerical representation is unsupported.
/// MFEM calls the supported representation scalar order-one H1: linear on
/// segments/triangles/tetrahedra, multilinear on quadrilaterals/hexahedra.
/// Support serial 1D/2D/3D meshes with one main element shape, straight geometry,
/// matching whole-element connections, and up to three coordinate components.
void ValidateVertexSpace(const mfem::Mesh& mesh,
                         const mfem::FiniteElementSpace& space);
/// Return one flag per vertex: true where the caller fixes the value.
/// attributes selects outside boundary labels; label i uses entry i-1.
/// A nonzero entry selects that label. The result has one entry per mesh point.
/// Check the supported space before mapping fixed degrees of freedom to vertices.
std::vector<bool> EssentialVertexMask(const mfem::FiniteElementSpace& space,
                                      const mfem::Array<int>& attributes);
}  // namespace ams::examples
