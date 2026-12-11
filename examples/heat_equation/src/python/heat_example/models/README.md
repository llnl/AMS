# The heat prediction model

The model predicts next-step temperature changes at mesh points. It uses the common graph network and adds the heat-specific rescaling, output label, and fixed-boundary behavior.

| File or directory | What it does |
| --- | --- |
| [__init__.py](__init__.py) | Identifies the heat_example.models package. |
| [heat_mgn.py](heat_mgn.py) | HeatMGN predicts physical changes; build_checkpoint_model reloads saved weights; normalized_mse measures error at free-temperature points. |
