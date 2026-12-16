# Copyright 2026 Lawrence Livermore National Security, LLC and other
# AMSLib Project Developers
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Describe the size and information-exchange rounds of a graph predictor.

Architecture settings choose how many numbers the model keeps in each
internal summary, how often connected points exchange information, and
the sizes of the smaller learned functions. This module checks those
settings and returns a dictionary suitable for a training report or
checkpoint. It does not create a model or require PyTorch.
"""


def resolve_mgn_architecture(
    latent_feature_dim: int,
    num_message_passing_layers: int = 2,
    *,
    mlp_hidden_dims=None,
    latent_layer_norm: bool = False,
):
    """Return complete, checked MeshGraphNet architecture settings.

    latent_feature_dim counts the learned features in each point/connection
    summary. These internal numbers have no fixed physical meaning.
    num_message_passing_layers counts neighbor-information exchange rounds.
    Both must be positive integers. mlp_hidden_dims is one positive width
    or a list of positive widths for intermediate MLP layers; an empty list
    selects direct input-to-output transformations. Omitting it selects
    one intermediate layer with latent_feature_dim numbers.

    latent_layer_norm optionally rescales encoder and update-function outputs
    across each row's entries. It requires at least two entries per summary.
    The returned dictionary includes all four settings and a separate list
    of MLP widths, leaving the caller's list unchanged.
    """
    for name, value in (
        ("latent_feature_dim", latent_feature_dim),
        ("num_message_passing_layers", num_message_passing_layers),
    ):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer")

    if mlp_hidden_dims is None:
        mlp_hidden_dims = [latent_feature_dim]
    elif type(mlp_hidden_dims) is int:
        mlp_hidden_dims = [mlp_hidden_dims]
    elif not isinstance(mlp_hidden_dims, list):
        raise TypeError("mlp_hidden_dims must be an integer or list of integers")
    for index, width in enumerate(mlp_hidden_dims):
        if type(width) is not int or width <= 0:
            raise ValueError(f"mlp_hidden_dims[{index}] must be a positive integer")

    if not isinstance(latent_layer_norm, bool):
        raise TypeError("latent_layer_norm must be a boolean")
    if latent_layer_norm and latent_feature_dim < 2:
        raise ValueError("latent_layer_norm requires latent_feature_dim of at least two")

    return {
        "latent_feature_dim": latent_feature_dim,
        "num_message_passing_layers": num_message_passing_layers,
        "mlp_hidden_dims": list(mlp_hidden_dims),
        "latent_layer_norm": latent_layer_norm,
    }
