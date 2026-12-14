# Copyright 2026 Lawrence Livermore National Security, LLC and other
# AMSLib Project Developers
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Predict the next temperature change at each mesh point.

HeatMGN wraps the shared graph predictor with heat input/output meanings.
It rescales the input numbers, obtains learned predictions, converts them
back to physical temperature changes, and keeps fixed-temperature points
unchanged. This file also reconstructs saved models and measures error.
"""

from typing import Dict

import torch
from heat_example.data.contract import FEATURE_CONTRACT
from surrogate_models.mgn import MGNCore
from torch import Tensor, nn


class HeatMGN(nn.Module):
    """A learned heat predictor that returns one temperature change per point.

    The input graph contains the current temperatures and mesh information.
    The output dictionary has a node:delta_u array. Add those changes to
    current temperatures to obtain a proposed next simulation state.
    """

    def __init__(self, normalization, latent_dim=64, blocks=2):
        """Create a heat predictor using saved input/output averages and scales.

        normalization contains the statistics computed from training data.
        latent_dim selects the width of internal learned summaries; blocks
        selects the number of neighbor-information exchange rounds.
        """
        super().__init__()
        # Point inputs: x, y, temperature, conductivity, source,
        # outside-boundary flag, and fixed-temperature flag.
        num_node_features = 7
        # Connection inputs: x/y displacement, length, and average conductivity.
        num_edge_features = 4
        # Simulation inputs: time-step size and current time.
        num_global_features = 2
        # Prediction: one temperature change per point.
        num_node_outputs = 1
        self.core = MGNCore(
            node_dim=num_node_features,
            edge_dim=num_edge_features,
            global_dim=num_global_features,
            output_dim=num_node_outputs,
            latent_dim=latent_dim,
            num_processor_blocks=blocks,
        )
        for kind in ["node", "edge", "global", "target"]:
            for field in ["mean", "std"]:
                self.register_buffer(f"{kind}_{field}", torch.tensor(normalization[kind][field], dtype=torch.float32))
        self.register_buffer("node_mask", torch.tensor(normalization["node"]["normalize_mask"], dtype=torch.bool))

    def forward(self, graph: Dict[str, Tensor]) -> Dict[str, Tensor]:
        """Return physical temperature changes from this graph's current inputs.

        Return node:delta_u with shape [N,1]: one value for each of N points.
        Changes at fixed-temperature points are zero. The caller's graph
        arrays and the current simulation temperatures are not modified.
        """
        raw = graph["node_features"]
        nodes = torch.where(self.node_mask, (raw - self.node_mean) / self.node_std, raw)
        edges = (graph["edge_features"] - self.edge_mean) / self.edge_std
        globals_ = (graph["global_features"] - self.global_mean) / self.global_std
        normalized = self.core(nodes, graph["edge_index"], edges, globals_)
        delta = self.target_mean + self.target_std * normalized
        return {"node:delta_u": delta * (raw[:, 6:7] == 0).to(delta.dtype)}


def build_checkpoint_model(checkpoint):
    """Reconstruct a heat predictor from a saved training checkpoint.

    checkpoint is the dictionary loaded from checkpoint_best.pt. It
    contains the model settings, learned weights, and normalization.
    Return a ready-to-use HeatMGN after checking the input-format label
    and loading all expected weights.
    """
    if checkpoint.get("format_version") != 1 or checkpoint.get("feature_contract") != FEATURE_CONTRACT:
        raise ValueError("Requires a new directed-edge heat checkpoint")
    model = HeatMGN(checkpoint["normalization"], **checkpoint["architecture"])
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return model


def normalized_mse(prediction, target, nodes, scale):
    """Return the average squared prediction error at non-fixed points.

    prediction and target each contain one temperature change per point.
    nodes contains the point inputs, including the fixed-boundary flag.
    Divide errors by the temperature-change scale before squaring and
    averaging. The scalar result is the training loss; smaller is better.
    """
    free = nodes[:, 6] == 0
    if prediction.shape != target.shape or target.ndim != 2 or target.shape[1] != 1 or not free.any():
        raise ValueError("Invalid heat loss inputs")
    return (((prediction - target)[free] / scale) ** 2).mean()
