# Predict from connected mesh points

A MeshGraphNet combines values at each point with information from connected neighbors. The shared core handles learned internal summaries; a physics wrapper names the inputs and outputs.

`latent_feature_dim` counts the learned features in each point and connection
summary. Encoders create summaries of this width, each message-passing layer
maintains that width, and the decoder receives those summaries to predict
outputs. The internal features have no fixed physical meaning.

| File or directory | What it does |
| --- | --- |
| [__init__.py](__init__.py) | Identifies the surrogate_models package. |
| [architecture.py](architecture.py) | resolve_mgn_architecture checks model sizes and returns complete settings for a model, report, or checkpoint; it requires no PyTorch. |
| [mgn.py](mgn.py) | MLP transforms rows of numbers, MessagePassingLayer exchanges information between connected points, and MGNCore predicts an output row per point. |

One **message-passing layer** updates each connection using its two endpoint
summaries, adds incoming connection summaries at each point, and updates each
point's summary. `MGNCore` repeats this round `num_message_passing_layers` times
(two by default), using separate learned weights for each round.

The MLPs inside these rounds are smaller learned functions. Their intermediate
layers transform rows of numbers; they do not perform additional exchanges
between points. See the [surrogate building blocks guide](../../../docs/surrogate_training.md)
for a model-construction example.

`mlp_hidden_dims` selects the intermediate widths in the point/connection
encoders, message-passing update functions, and point decoder. Omitting it uses
one intermediate layer as wide as `latent_feature_dim`; an empty list uses direct
transformations. `latent_layer_norm` optionally rescales encoder and update
outputs across each row's entries. It is disabled by default and requires
`latent_feature_dim` of at least two. The point decoder's final outputs remain
unnormalized.

`resolve_mgn_architecture` returns a dictionary containing `latent_feature_dim`,
`num_message_passing_layers`, `mlp_hidden_dims`, and `latent_layer_norm`.
It fills in omitted settings and rejects invalid sizes. A training command can
call it before reading data or creating output files. `MGNCore` uses the same
checks when creating a model, so these settings apply to other physics examples.
