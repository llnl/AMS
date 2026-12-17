// Copyright 2026 Lawrence Livermore National Security, LLC and other
// AMSLib Project Developers
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

/**
 * The heat_equation command: run a numerical simulation, record training examples,
 * or run a learned temperature predictor through AMS. Each completed run writes
 * mesh.mesh, solution.gf, and summary.json in a new output directory.
 */

#include <filesystem>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>

#include "model_contract.hpp"
#include "surrogate_step.hpp"

/// Read command options, initialize the selected simulation, and advance its steps.
/// reference asks AMS to compute changes with the numerical solver; export-data
/// records its inputs and answers through AMS; surrogate uses the trained model
/// to predict temperature changes. Return 0 on success, 2 for invalid command
/// syntax, and 1 for a failed run.
int main(int argc, char** argv)
{
  const char* mode = "reference";
  const char* mesh = "";
  const char* output = "heat-run";
  const char* model = "";
  const char* source = "none";
  int cells = 8, refinements = 0, steps = 20;
  double dt = 0.01, conductivity = 1.0;
  mfem::OptionsParser parser(argc, argv);
  parser.AddOption(&mode,
                   "-mode",
                   "--mode",
                   "reference: run the numerical heat solver; "
                   "export-data: record training examples; "
                   "surrogate: predict temperature changes with a trained "
                   "model");
  parser.AddOption(&mesh,
                   "-m",
                   "--mesh",
                   "MFEM mesh file; empty uses a unit square");
  parser.AddOption(&cells, "-c", "--cells", "Cartesian cells per axis");
  parser.AddOption(&refinements, "-r", "--refine", "Uniform refinement levels");
  parser.AddOption(&steps, "-n", "--num-steps", "Positive number of timesteps");
  parser.AddOption(&dt, "-dt", "--time-step", "Positive timestep");
  parser.AddOption(&conductivity,
                   "-k",
                   "--conductivity",
                   "Constant conductivity");
  parser.AddOption(&source,
                   "-s",
                   "--source-mode",
                   "none, constant, or gaussian");
  parser.AddOption(&output, "-out", "--output-dir", "New output directory");
  parser.AddOption(&model, "-model", "--model", "AMS TorchScript model");
  parser.Parse();
  if (!parser.Good()) {
    parser.PrintUsage(std::cerr);
    return 2;
  }
  try {
    const std::string selected(mode);
    if (steps <= 0 || (selected != "reference" && selected != "export-data" &&
                       selected != "surrogate"))
      throw std::invalid_argument("Invalid mode or number of steps");
    if (selected == "surrogate") heat::RequireModelContract(model);
    if (std::filesystem::exists(output))
      throw std::invalid_argument("Output directory already exists");
    heat::HeatSolver solver(
        mesh, cells, refinements, dt, {conductivity, source});
    heat::HeatFeatures features(solver);
    std::filesystem::create_directories(output);
    /// Start AMS so it can manage model registration, execution, and recording.
    ams::AMSInit();
    try {
      if (selected == "export-data")
        ams::AMSConfigureFSDatabase(ams::AMS_JSON, output);
      /// An empty model path makes AMS call the numerical heat solver.
      /// Only export-data records the solver's inputs and temperature changes.
      const auto abstract =
          ams::AMSRegisterAbstractModel("heat",
                                        0.0,
                                        selected == "surrogate" ? model : "",
                                        selected == "export-data");
      /// Create the AMS execution handle used to submit this task's input graphs.
      const auto executor = ams::AMSCreateExecutor(abstract, 0, 1);
      int surrogate_steps = 0;
      try {
        for (int step = 0; step < steps; ++step) {
          auto candidate = heat::Evaluate(solver, features, executor);
          // Surrogate mode must receive a model prediction before applying it.
          if (selected == "surrogate" && !candidate.used_surrogate)
            throw std::runtime_error(
                "Surrogate mode invoked the numerical solver");
          surrogate_steps += candidate.used_surrogate ? 1 : 0;
          heat::Commit(solver, candidate);
        }
      } catch (...) {
        ams::AMSDestroyExecutor(executor);
        throw;
      }
      ams::AMSDestroyExecutor(executor);
      std::ofstream state(std::filesystem::path(output) / "solution.gf");
      state.precision(17);
      solver.State().Save(state);
      std::ofstream saved_mesh(std::filesystem::path(output) / "mesh.mesh");
      saved_mesh.precision(17);
      solver.Mesh().Print(saved_mesh);
      nlohmann::json summary = {{"feature_contract", heat::FeatureContract},
                                {"steps", solver.Step()},
                                {"time", solver.Time()},
                                {"dt", dt},
                                {"conductivity", conductivity},
                                {"source_mode", source},
                                {"surrogate_steps", surrogate_steps},
                                {"physics_solves", solver.Solves()}};
      std::ofstream report(std::filesystem::path(output) / "summary.json");
      report << summary.dump(2) << '\n';
      if (!state || !saved_mesh || !report)
        throw std::runtime_error("Could not save outputs");
      std::cout << summary.dump() << '\n';
      ams::AMSFinalize();
    } catch (...) {
      ams::AMSFinalize();
      throw;
    }
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  return 0;
}
