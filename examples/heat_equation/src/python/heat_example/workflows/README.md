# Implement the user commands

Each command has a main function that reads its options and runs one task. See the heat docs directory for usage and expected output files.

| File or directory | What it does |
| --- | --- |
| [__init__.py](__init__.py) | Identifies the workflow package. |
| [generate.py](generate.py) | Checks all requested meshes before a heat solve, records each simulation's inputs and numerical answers, and saves mesh copies with an inventory of the trajectories, generation settings and mesh sizes/shapes. |
| [train.py](train.py) | heat-train prepares recorded heat steps, validates user learning controls, defines temperature-change error and validation measurements, and saves heat checkpoint metadata. It uses the common loop to update weights, select the lowest validation error, and record completed updates and learning settings. |
| [evaluate.py](evaluate.py) | heat-evaluate compares one-step predictions with recorded answers and writes error metrics; also supplies helpers used during training. |
| [export.py](export.py) | heat-export turns the selected checkpoint into a TorchScript model AMS can run from C++. |
