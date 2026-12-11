# Copyright 2026 Lawrence Livermore National Security, LLC and other
# AMSLib Project Developers
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Measure a learned model's error against recorded heat-solver answers.

The heat-evaluate command predicts a single temperature change from each
recorded input. It compares predictions with the numerical answers and
writes error measurements. It does not adjust the model's learned weights
or advance a simulation using its own previous predictions.
"""

import argparse
import json
from pathlib import Path

import torch
from heat_example.data.corpus import Corpus
from heat_example.data.normalization import require_normalization
from heat_example.models.heat_mgn import build_checkpoint_model, normalized_mse
from surrogate_training.device import graph_to_device, resolve_device


def tensor_case(graph, target):
    """Convert one NumPy input/answer pair into PyTorch arrays.

    graph contains the input tables and target contains temperature
    changes. Return the same pair as PyTorch tensors, using float32 for
    physical numbers and int64 for point-connection indices.
    """
    tensors = {
        name: torch.from_numpy(value).to(torch.int64 if name == "edge_index" else torch.float32)
        for name, value in graph.items()
    }
    return tensors, torch.from_numpy(target).float()


def evaluate(model, cases, scale, device):
    """Return average one-step errors for the supplied recorded examples.

    model predicts node:delta_u; cases supplies PyTorch graph/answer pairs.
    scale is the training temperature-change scale and device is the
    selected processor. Return case count, average normalized error,
    zero-change baseline error, their ratio, and physical point error.
    Put the model in prediction mode; do not adjust its weights.
    """
    model.eval()
    losses, baselines, rmses = [], [], []
    with torch.no_grad():
        for graph, target in cases:
            graph = graph_to_device(graph, device)
            target = target.to(device)
            prediction = model(graph)["node:delta_u"]
            loss = normalized_mse(prediction, target, graph["node_features"], scale)
            baseline = normalized_mse(torch.zeros_like(target), target, graph["node_features"], scale)
            free = graph["node_features"][:, 6] == 0
            losses.append(loss.item())
            baselines.append(baseline.item())
            rmses.append(((prediction - target)[free] ** 2).mean().sqrt().item())
    if not losses or not all(torch.isfinite(torch.tensor(losses + baselines + rmses))):
        raise ValueError("Empty or nonfinite evaluation")
    mse, baseline = sum(losses) / len(losses), sum(baselines) / len(baselines)
    return {
        "cases": len(losses),
        "normalized_mse": mse,
        "zero_increment_mse": baseline,
        "quality_ratio": mse / baseline if baseline > 0 else None,
        "mean_case_free_dof_rmse": sum(rmses) / len(rmses),
    }


def main():
    """Load a checkpoint, evaluate a selected data group, and write error JSON.

    --checkpoint selects saved weights, --corpus supplies numerical
    examples, --split selects train/validation/test, --device selects the
    processor, and --output names the error report.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--split", choices=["train", "validation", "test"], default="validation")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    device = resolve_device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    corpus = Corpus(args.corpus)
    require_normalization(checkpoint["normalization"], corpus)
    model = build_checkpoint_model(checkpoint).to(device)
    cases = [tensor_case(*case) for case in corpus.cases(args.split)]
    metrics = evaluate(model, cases, checkpoint["normalization"]["target"]["std"][0], device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
