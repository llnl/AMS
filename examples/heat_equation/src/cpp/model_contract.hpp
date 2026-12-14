// Copyright 2026 Lawrence Livermore National Security, LLC and other
// AMSLib Project Developers
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * Check that an exported model describes the heat inputs this simulation supplies.
 * The contract is a version label for the physical columns and edge direction.
 */

#pragma once

#include <torch/script.h>

#include <stdexcept>
#include <string>

#include "heat_features.hpp"

namespace heat
{
/// Read the TorchScript file at path and check its saved AMS metadata.
/// Require the supported heat_feature_contract label; reject missing or different
/// labels before running a simulation. This checks the format, not model accuracy.
inline void RequireModelContract(const std::string& path)
{
  auto model = torch::jit::load(path, torch::Device(torch::kCPU));
  if (!model.find_method("get_ams_info"))
    throw std::invalid_argument("Model lacks AMS metadata");
  const auto metadata = model.run_method("get_ams_info").toGenericDict();
  for (const auto& entry : metadata) {
    if (entry.key().toStringRef() == "heat_feature_contract" &&
        entry.value().toStringRef() == FeatureContract)
      return;
  }
  throw std::invalid_argument("Model must declare heat_edges_src_to_dst_v2");
}
}  // namespace heat
