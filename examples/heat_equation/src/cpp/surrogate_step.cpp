// Copyright 2026 Lawrence Livermore National Security, LLC and other
// AMSLib Project Developers
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * Run AMS graph predictions and validate temperature changes before applying them.
 * With no model selected, AMS calls the numerical solver for the change.
 * AMS also records the inputs and answers when recording is enabled.
 */

#include "surrogate_step.hpp"

#include <cmath>
#include <stdexcept>

#include "AMSTorchInterop.hpp"

namespace heat
{
/// Check the output shape/type and finite values, then return an owned CPU copy.
mfem::Vector ValidateIncrement(ams::AMSTensor& tensor, int nodes)
{
  if (tensor.dim() != 2 || tensor.shape()[0] != nodes ||
      tensor.shape()[1] != 1 || !tensor.contiguous() ||
      (tensor.dtype() != ams::AMS_SINGLE && tensor.dtype() != ams::AMS_DOUBLE))
    throw std::invalid_argument("delta_u must be contiguous floating [N,1]");
  // The copy owns its storage; validation and MFEM commits always run on CPU.
  auto host = ams::fromTorchCopy(ams::toTorchView(tensor).to(torch::kCPU));
  mfem::Vector increment(nodes);
  for (int i = 0; i < nodes; ++i) {
    increment[i] = host.dtype() == ams::AMS_SINGLE
                       ? static_cast<double>(host.data<float>()[i])
                       : host.data<double>()[i];
    if (!std::isfinite(increment[i]))
      throw std::invalid_argument("Nonfinite delta_u");
  }
  return increment;
}

/// Return a checked AMS answer for the current step without advancing the state.
Candidate Evaluate(HeatSolver& solver,
                   HeatFeatures& features,
                   ams::AMSExecutor executor)
{
  const auto& graph = features.Build(solver);
  ams::AMSHomogeneousGraphFields outputs;
  bool callback_invoked = false;
  ams::HomogeneousGraphDomainFn callback =
      [&](const ams::AMSHomogeneousGraph&,
          ams::AMSHomogeneousGraphFields& fields) {
        callback_invoked = true;
        fields.node_fields.insert("delta_u",
                                  IncrementTensor(solver.ReferenceIncrement()));
      };
  ams::AMSExecute(executor, callback, graph, outputs);
  auto* field = outputs.node_fields.find("delta_u");
  if (!field) throw std::invalid_argument("Missing delta_u output");
  return {ValidateIncrement(*field, solver.State().Size()),
          solver.Step(),
          !callback_invoked};
}

/// Apply a current, unused candidate and mark it consumed after success.
void Commit(HeatSolver& solver, Candidate& candidate)
{
  if (!candidate.increment || candidate.step != solver.Step())
    throw std::invalid_argument("Consumed or stale candidate");
  solver.Commit(*candidate.increment);
  candidate.increment.reset();
}
}  // namespace heat
