# Copyright 2026 Lawrence Livermore National Security, LLC and other
# AMSLib Project Developers
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Teach a heat predictor using recorded numerical-solver answers.

The heat-train command repeatedly predicts a recorded temperature change,
measures its error, and adjusts the model's learned numbers (weights).
It also measures error on separate validation examples and saves the
model with the lowest validation error as checkpoint_best.pt.
An optional validation error target stops learning when that error is reached;
otherwise learning continues to the maximum number of updates.
"""

import argparse
import json
import math
from pathlib import Path

import torch
from heat_example.data.contract import FEATURE_CONTRACT
from heat_example.data.corpus import Corpus
from heat_example.data.normalization import compute_normalization, require_normalization
from heat_example.models.heat_mgn import HeatMGN, normalized_mse
from heat_example.workflows.evaluate import evaluate, tensor_case
from surrogate_models.architecture import resolve_mgn_architecture
from surrogate_training.device import graph_to_device, resolve_device


def train(args):
    """Learn from the training examples and save the best validation model.

    args contains the selected corpus, new output directory, processor,
    maximum update count, validation interval, internal model width,
    message-passing round count, MLP widths, latent-normalization setting,
    random seed, and optional target_val_mse. Check the architecture before
    reading data or creating output files. The target is a finite, nonnegative
    normalized validation mean squared error. Stop at a validation check
    whose error is at or below the target, or after max_steps updates.
    Write checkpoint_best.pt, normalization.json, and training_report.json,
    including the actual update count and whether the target was reached.
    A seed initializes the model and sample order; each update adjusts the
    weights using one recorded step.
    """
    if args.max_steps <= 0 or args.val_frequency <= 0:
        raise ValueError("Steps and validation frequency must be positive")
    architecture = resolve_mgn_architecture(
        args.latent_feature_dim,
        args.num_message_passing_layers,
        mlp_hidden_dims=args.mlp_hidden_dims,
        latent_layer_norm=args.latent_layer_norm,
    )
    if args.target_val_mse is not None and (not math.isfinite(args.target_val_mse) or args.target_val_mse < 0):
        raise ValueError("Target validation MSE must be finite and nonnegative")
    device = resolve_device(args.device)
    corpus = Corpus(args.corpus)
    normalization = json.loads(args.normalization.read_text()) if args.normalization else compute_normalization(corpus)
    require_normalization(normalization, corpus)
    train_cases = [tensor_case(*case) for case in corpus.cases("train")]
    validation = [tensor_case(*case) for case in corpus.cases("validation")]
    if not train_cases or not validation:
        raise ValueError("Training and validation splits must be nonempty")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    model = HeatMGN(normalization, **architecture).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-6)
    generator = torch.Generator().manual_seed(args.seed)
    scale = normalization["target"]["std"][0]
    history, training_losses = [], []
    best = float("inf")
    target_reached = False
    order, position = [], 0
    for step in range(1, args.max_steps + 1):
        if position == len(order):
            order = torch.randperm(len(train_cases), generator=generator).tolist()
            position = 0
        graph, target = train_cases[order[position]]
        position += 1
        graph = graph_to_device(graph, device)
        target = target.to(device)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        prediction = model(graph)["node:delta_u"]
        loss = normalized_mse(prediction, target, graph["node_features"], scale)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        training_losses.append(loss.item())
        if step % args.val_frequency == 0 or step == args.max_steps:
            metrics = evaluate(model, validation, scale, device)
            history.append({"step": step, **metrics})
            if metrics["normalized_mse"] < best:
                best = metrics["normalized_mse"]
                torch.save(
                    {
                        "format_version": 1,
                        "feature_contract": FEATURE_CONTRACT,
                        "step": step,
                        "best_val_mse": best,
                        "architecture": architecture,
                        "normalization": normalization,
                        "model_state_dict": {
                            key: value.detach().cpu().clone() for key, value in model.state_dict().items()
                        },
                    },
                    args.output_dir / "checkpoint_best.pt",
                )
            if args.target_val_mse is not None and metrics["normalized_mse"] <= args.target_val_mse:
                target_reached = True
                break
    (args.output_dir / "normalization.json").write_text(json.dumps(normalization, indent=2) + "\n")
    (args.output_dir / "training_report.json").write_text(
        json.dumps(
            {
                "seed": args.seed,
                "device": str(device),
                "updates": len(training_losses),
                "max_steps": args.max_steps,
                "target_val_mse": args.target_val_mse,
                "target_reached": target_reached,
                "architecture": architecture,
                "training_losses": training_losses,
                "validation": history,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


def main():
    """Read heat-train options and start learning from the chosen corpus.

    --corpus supplies the recorded examples, --output-dir names a new run,
    and --device selects CPU or GPU. --target-val-mse optionally sets a
    normalized validation error target; --max-steps limits learning updates.
    --latent-feature-dim sets the number of features in each internal summary.
    --num-message-passing-layers sets neighbor-information exchange rounds;
    --mlp-hidden-dims sets the intermediate widths of the learned functions.
    --latent-layer-norm optionally rescales internal summaries. Other options
    choose the validation interval, model width, and random seed.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--normalization", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-steps", type=int, default=500, help="Maximum number of weight updates")
    parser.add_argument("--val-frequency", type=int, default=25, help="Number of updates between validation checks")
    parser.add_argument(
        "--target-val-mse",
        type=float,
        help="Stop when normalized validation mean squared error reaches this finite, nonnegative value or lower",
    )
    parser.add_argument(
        "--latent-feature-dim",
        "--latent-dim",
        dest="latent_feature_dim",
        type=int,
        default=64,
        help="Number of features in each internal point and connection summary",
    )
    parser.add_argument(
        "--num-message-passing-layers",
        type=int,
        default=2,
        help="Number of neighbor-information exchange rounds (positive integer)",
    )
    parser.add_argument(
        "--mlp-hidden-dims",
        type=int,
        nargs="*",
        metavar="WIDTH",
        help="Intermediate MLP widths; omitted: one layer as wide as --latent-feature-dim; no widths: direct transformations",
    )
    parser.add_argument(
        "--latent-layer-norm",
        action="store_true",
        help="Rescale internal summaries across their entries (requires --latent-feature-dim of at least two)",
    )
    parser.add_argument("--seed", type=int, default=42)
    train(parser.parse_args())


if __name__ == "__main__":
    main()
