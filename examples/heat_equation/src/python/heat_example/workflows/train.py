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
from surrogate_training.loop import fit
from surrogate_training.reporting import write_json_report
from surrogate_training.settings import OptimizerSettings, TrainingSettings


def train(args):
    """Prepare heat cases, learn temperature changes, and save the selected model.

    args supplies corpus/output paths, hardware, model settings, learning
    limits, learning rate, weight decay, gradient clipping, and an optional
    normalized validation MSE target. Check settings
    and data before creating a new output directory. Heat defines input
    preparation, loss, validation metrics, and checkpoint metadata; the common
    loop shuffles cases, updates weights, schedules checks, and selects the
    lowest validation error. Save checkpoint_best.pt, normalization.json,
    and training_report.json with the existing heat format.
    """
    architecture = resolve_mgn_architecture(
        args.latent_feature_dim,
        args.num_message_passing_layers,
        mlp_hidden_dims=args.mlp_hidden_dims,
        latent_layer_norm=args.latent_layer_norm,
    )
    if args.target_val_mse is not None and (not math.isfinite(args.target_val_mse) or args.target_val_mse < 0):
        raise ValueError("Target validation MSE must be finite and nonnegative")
    optimizer_settings = OptimizerSettings(learning_rate=args.learning_rate, weight_decay=args.weight_decay)
    settings = TrainingSettings(
        max_steps=args.max_steps,
        validation_frequency=args.val_frequency,
        seed=args.seed,
        target_validation_score=args.target_val_mse,
        gradient_clip_norm=args.gradient_clip_norm,
    )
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
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=optimizer_settings.learning_rate, weight_decay=optimizer_settings.weight_decay
    )
    scale = normalization["target"]["std"][0]

    def loss_fn(current_model, case):
        """Return normalized temperature-change error for one recorded heat step.

        Prepare the input graph and numerical answer on the selected hardware.
        The scalar loss uses only points whose temperatures are free to change.
        """
        graph, target = case
        graph = graph_to_device(graph, device)
        target = target.to(device)
        prediction = current_model(graph)["node:delta_u"]
        return normalized_mse(prediction, target, graph["node_features"], scale)

    def validate_fn(current_model):
        """Measure this model's heat prediction errors on the validation group."""
        return evaluate(current_model, validation, scale, device)

    def save_best(state_dict, step, metrics):
        """Save improved weights with heat settings and input/output statistics.

        state_dict is the common loop's CPU snapshot, step is its update
        number, and metrics contains the measured heat validation errors.
        The selected checkpoint remains usable by heat-evaluate and heat-export.
        """
        torch.save(
            {
                "format_version": 1,
                "feature_contract": FEATURE_CONTRACT,
                "step": step,
                "best_val_mse": metrics["normalized_mse"],
                "architecture": architecture,
                "normalization": normalization,
                "model_state_dict": state_dict,
            },
            args.output_dir / "checkpoint_best.pt",
        )

    result = fit(
        model,
        optimizer,
        train_cases,
        settings=settings,
        loss_fn=loss_fn,
        validate_fn=validate_fn,
        selection_metric="normalized_mse",
        save_best=save_best,
    )
    write_json_report(args.output_dir / "normalization.json", normalization)
    write_json_report(
        args.output_dir / "training_report.json",
        {
            "seed": args.seed,
            "device": str(device),
            "max_steps": args.max_steps,
            "target_val_mse": args.target_val_mse,
            "architecture": architecture,
            "learning_rate": optimizer_settings.learning_rate,
            "weight_decay": optimizer_settings.weight_decay,
            "gradient_clip_norm": settings.gradient_clip_norm,
            **result.to_report(),
        },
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
    --learning-rate and --weight-decay control AdamW weight updates.
    --gradient-clip-norm sets a gradient-size limit; --no-gradient-clipping
    disables that limit.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    training_defaults = TrainingSettings()
    optimizer_defaults = OptimizerSettings()
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--normalization", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--max-steps", type=int, default=training_defaults.max_steps, help="Maximum number of weight updates"
    )
    parser.add_argument(
        "--val-frequency",
        type=int,
        default=training_defaults.validation_frequency,
        help="Number of updates between validation checks",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=optimizer_defaults.learning_rate,
        help="Scale of AdamW weight updates (finite positive value)",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=optimizer_defaults.weight_decay,
        help="Strength of AdamW weight decay (finite nonnegative value; zero disables decay)",
    )
    gradient_options = parser.add_mutually_exclusive_group()
    gradient_options.add_argument(
        "--gradient-clip-norm",
        type=float,
        help="Maximum combined L2 norm of weight gradients before each update (finite positive value)",
    )
    gradient_options.add_argument(
        "--no-gradient-clipping",
        dest="gradient_clip_norm",
        action="store_const",
        const=None,
        help="Disable the gradient-size limit",
    )
    parser.set_defaults(gradient_clip_norm=training_defaults.gradient_clip_norm)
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
    parser.add_argument("--seed", type=int, default=training_defaults.seed)
    train(parser.parse_args())


if __name__ == "__main__":
    main()
