# Predict from connected mesh points

A MeshGraphNet combines values at each point with information from connected neighbors. The shared core handles learned internal summaries; a physics wrapper names the inputs and outputs.

| File or directory | What it does |
| --- | --- |
| [__init__.py](__init__.py) | Identifies the surrogate_models package. |
| [mgn.py](mgn.py) | MLP transforms rows of numbers, MessagePassingLayer exchanges information between connected points, and MGNCore predicts an output row per point. |

One **message-passing layer** updates each connection using its two endpoint
summaries, adds incoming connection summaries at each point, and updates each
point's summary. `MGNCore` repeats this round `num_message_passing_layers` times
(two by default), using separate learned weights for each round.

The MLPs inside these rounds are smaller learned functions. Their intermediate
layers transform rows of numbers; they do not perform additional exchanges
between points. See the [surrogate building blocks guide](../../../docs/surrogate_training.md)
for a model-construction example.
