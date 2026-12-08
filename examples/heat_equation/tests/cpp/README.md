# Check heat steps in C++

The heat_physics_and_commit CTest test is built when BUILD_TESTING=ON. It checks that AMS returns the numerical heat solver's answer when no model or recording is selected, and that computing a proposed change and applying it are separate operations.

| File or directory | What it does |
| --- | --- |
| [test_heat.cpp](test_heat.cpp) | Compares AMS's numerical answer with a direct heat solve, checks that evaluation leaves temperatures and time unchanged, and tests heat input columns, single application, rejected outputs, and finite values. Also checks that a new step refreshes temperatures and time in the same buffers while preserving static inputs. |

```bash
ctest --test-dir examples/heat_equation/build --output-on-failure -R '^heat_physics_and_commit$'
```
