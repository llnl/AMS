# Heat simulation and AMS predictions

The program represents one temperature per mesh vertex. At each step it asks AMS for a temperature change and applies it. AMS calls the numerical heat solver when no model is selected, or uses the trained model to predict the change. Shared mesh operations come from examples/common.

| File or directory | What it does |
| --- | --- |
| [main.cpp](main.cpp) | Implements heat_equation options, selects reference/recording/surrogate mode, checks that surrogate steps use the model before applying them, advances steps, and writes final files. |
| [heat_solver.hpp](heat_solver.hpp) | Declares heat settings and HeatSolver, which stores temperatures, time, and numerical solve count. |
| [heat_solver.cpp](heat_solver.cpp) | Checks that the input mesh is 2D before constructing the finite-element space, initializes the warm spot, computes numerical next-step changes, and applies accepted changes with zero outside temperatures. |
| [heat_features.hpp](heat_features.hpp) | Declares the heat input-format label, cached input graph, and temperature-change array conversion. |
| [heat_features.cpp](heat_features.cpp) | Creates the heat input arrays once, then refreshes only the temperatures and current time before each evaluation. |
| [model_contract.hpp](model_contract.hpp) | Checks that an exported model declares the supported heat input columns and edge convention. |
| [surrogate_step.hpp](surrogate_step.hpp) | Declares a proposed step (Candidate), prediction validation, evaluation, and one-time application. |
| [surrogate_step.cpp](surrogate_step.cpp) | Asks AMS for a change, checks its shape and finite values, copies it to CPU, reports whether AMS used the model, and applies a candidate once. |

`HeatFeatures` keeps one graph for a fixed mesh and heat configuration. Its
`Build` method returns a reference to that graph after updating the current
temperatures and time. Each call uses the same arrays; finish the evaluation
before updating them for another step. Connectivity shares the storage created
by the common mesh helper and keeps it alive after that helper is destroyed.
