# Copyright 2026 Lawrence Livermore National Security, LLC and other
# AMSLib Project Developers
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Compute the averages and scales used by the heat model's inputs and output.

Normalization expresses a number relative to its typical training value:
subtract its average and divide by its spread. The model uses these
rescaled numbers internally and returns physical temperature changes.
Fixed-temperature boundary flags remain zero/one indicators.
"""

import numpy as np
from surrogate_data.statistics import RunningStatistics

from .contract import DIRICHLET_CHANNEL, FEATURE_CONTRACT


def compute_normalization(corpus):
    """Summarize the training group's heat inputs and temperature changes.

    corpus is an opened Corpus. Return a dictionary of averages, scales,
    and rescaling flags. Summarize all point and connection rows, one
    graph-wide row per step, and only non-fixed points for temperature
    changes. Validation and test examples are not included.
    """
    node, edge, global_, target = [RunningStatistics(n) for n in [7, 4, 2, 1]]
    for graph, delta in corpus.cases("train"):
        node.update(graph["node_features"])
        edge.update(graph["edge_features"])
        global_.update(graph["global_features"])
        target.update(delta[graph["node_features"][:, DIRICHLET_CHANNEL] == 0])
    return {
        "feature_contract": FEATURE_CONTRACT,
        "train_digest": corpus.split_digest("train"),
        "node": node.result([True] * 5 + [False] * 2),
        "edge": edge.result(),
        "global": global_.result(),
        "target": target.result(),
    }


def require_normalization(normalization, corpus):
    """Check that saved averages/scales match this corpus's training group.

    normalization is the saved statistics dictionary; corpus is an opened
    Corpus. Check the data fingerprint, column counts, finite positive
    scales, and preserved boundary flags. Return no value; raise
    ValueError when the supplied statistics cannot be used.
    """
    if normalization.get("feature_contract") != FEATURE_CONTRACT or normalization.get(
        "train_digest"
    ) != corpus.split_digest("train"):
        raise ValueError("Normalization does not match training data")
    for kind, dimensions in [("node", 7), ("edge", 4), ("global", 2), ("target", 1)]:
        mean = np.asarray(normalization[kind]["mean"])
        std = np.asarray(normalization[kind]["std"])
        if (
            mean.shape != (dimensions,)
            or std.shape != (dimensions,)
            or not np.isfinite(mean).all()
            or not np.isfinite(std).all()
            or np.any(std <= 0)
        ):
            raise ValueError("Invalid normalization statistics")
    if normalization["node"]["normalize_mask"] != [True] * 5 + [False] * 2:
        raise ValueError("Heat normalization must preserve binary channels")
