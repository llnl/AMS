# Learn to use AMS with examples

AMS (Autonomous MultiScale Library) connects a scientific simulation to a learned
prediction model. Such a model is called a **surrogate**: it estimates a result
that the simulation would otherwise compute with a numerical solver. Training
means showing the model recorded inputs and solver answers, then adjusting its
predictions to reduce their error.

Start with the [heat equation example](heat_equation/README.md). It walks through
recording temperatures, training a predictor, checking its error, and running it
inside a C++ simulation. No previous knowledge of surrogate models is needed.

| Directory | What you will find |
| --- | --- |
| [heat_equation/](heat_equation/README.md) | A complete example of learning how temperature changes on a two-dimensional mesh. |
| [ideal_gas/](ideal_gas/README.md) | An example of applying AMS to individual gas-property calculations. |
| [common/](common/README.md) | Mesh, data, model, training, and export tools used to implement examples. Read this when adapting an example to another physics problem. |

Each example has its own setup instructions. The heat example's Python tools are
installed separately from the AMS library and its AMSWorkflow package.
