# The heat prediction model

The model predicts next-step temperature changes at mesh points. It uses the common graph network and adds the heat-specific rescaling, output label, and fixed-boundary behavior.

| File or directory | What it does |
| --- | --- |
| [__init__.py](__init__.py) | Identifies the heat_example.models package. |
| [heat_mgn.py](heat_mgn.py) | HeatMGN predicts temperature changes; build_checkpoint_model reloads current and older saved models; normalized_mse measures error at points whose temperatures are free to change. |

`HeatMGN` uses `num_message_passing_layers` to select the number of rounds of
information exchange between connected points (two by default). Each round
updates connections, collects incoming connection information, and updates
points. The [common model documentation](../../../../../common/src/python/surrogate_models/README.md)
explains these rounds and the learned functions inside them.

`mlp_hidden_dims` selects the intermediate widths of the model's smaller
learned functions. The default is one layer as wide as `latent_feature_dim`; an empty
list uses direct transformations. `latent_layer_norm` optionally rescales the
outputs of internal encoders and update functions across each row's entries.
It is disabled by default and requires at least two entries per summary.
Heat input rescaling, conversion back to physical temperature changes, and
fixed-temperature behavior apply with every architecture.

`build_checkpoint_model` reconstructs a model from the dictionary saved in
`checkpoint_best.pt`. Older checkpoints use `latent_dim` for the internal
summary width, `blocks` for the round count, and
`core.processor_blocks` in weight names. The loader translates these names
without changing the saved dictionary or predictions. It requires all expected
weights and rejects duplicate names, extra weights, and incompatible shapes.
New checkpoints store all four architecture settings. Older checkpoints that
omit MLP settings use the original defaults, so no manual conversion is needed.
Use the existing `heat-evaluate` and `heat-export` commands with either checkpoint
format; see the [training guide](../../../../docs/train_model.md).
