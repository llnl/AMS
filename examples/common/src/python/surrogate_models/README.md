# Predict from connected mesh points

A MeshGraphNet combines values at each point with information from connected neighbors. The shared core handles learned internal summaries; a physics wrapper names the inputs and outputs.

| File or directory | What it does |
| --- | --- |
| [__init__.py](__init__.py) | Identifies the surrogate_models package. |
| [mgn.py](mgn.py) | MLP transforms rows, ProcessorBlock updates neighboring summaries, and MGNCore predicts an output row per point. |
