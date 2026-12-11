# How the heat example is implemented

The C++ program owns the current temperatures and runs a simulation. The Python package records solver examples, trains the predictor, checks its error, and exports it for C++.

| File or directory | What it does |
| --- | --- |
| [cpp/](cpp/README.md) | Heat physics, heat input columns, and AMS prediction execution. |
| [python/](python/README.md) | Heat-specific data rules, model wrapper, and user commands. |
