# Check the heat workflow

These checks verify numerical heat steps, data formats, model boundaries, and Python/C++ agreement. They require the installed dependencies; run numerical checks in a compute-node allocation.

| File or directory | What it does |
| --- | --- |
| [cpp/](cpp/README.md) | Reference solver and accepted/rejected step checks. |
| [python/](python/README.md) | Artificial data and prediction-wrapper checks. |
| [integration/](integration/README.md) | A fresh recording/training/export/C++ run on CPU and GPU, with run instructions. |
