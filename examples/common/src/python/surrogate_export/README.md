# Save a model for C++

Export packages a learned calculation and its weights in a TorchScript file, which AMS can load without importing the original Python source.

| File or directory | What it does |
| --- | --- |
| [__init__.py](__init__.py) | Identifies the surrogate_export package. |
| [torchscript.py](torchscript.py) | AMSGraphModel attaches processor/type/application labels; export_model writes and verifies a new model file. |
