# Copyright 2026 Lawrence Livermore National Security, LLC and other
# AMSLib Project Developers
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Adjust a model's weights and select its best validation predictions.

An application supplies recorded examples and functions that calculate
training loss, measure validation predictions, and optionally save improved
weights. This loop chooses example order, performs weight updates, schedules
checks, and records results. It assumes no graph layout or physical quantity.
"""

import math
from dataclasses import dataclass

import torch

from .settings import TrainingSettings


@dataclass
class TrainingResult:
    """Measurements and selected weights from a completed training run.

    training_losses records one scalar error per update. validation holds
    each check's update number and application-supplied metrics.
    best_model_state contains detached CPU copies of the weights and buffers
    at best_step; later updates cannot change those saved values.
    best_validation_score is the selected metric's lowest measured value.
    target_reached says whether a check met the requested stopping target.
    """

    training_losses: list[float]
    validation: list[dict]
    best_model_state: dict
    best_step: int
    best_validation_score: float
    target_reached: bool

    @property
    def updates(self) -> int:
        """Return the number of completed weight updates."""
        return len(self.training_losses)

    def to_report(self) -> dict:
        """Return measurements and stopping status ready for a JSON report.

        Include updates, target_reached, training_losses, and validation.
        Model weights are kept separately. The application adds its settings,
        metric meanings, and any physical labels before writing the report.
        """
        return {
            "updates": self.updates,
            "target_reached": self.target_reached,
            "training_losses": list(self.training_losses),
            "validation": [dict(measurement) for measurement in self.validation],
        }


def fit(
    model,
    optimizer,
    training_cases,
    *,
    settings: TrainingSettings,
    loss_fn,
    validate_fn,
    selection_metric: str,
    save_best=None,
) -> TrainingResult:
    """Learn from recorded cases and return measurements plus selected weights.

    model and optimizer are PyTorch objects created by the application.
    training_cases is a nonempty indexable collection. Shuffle its indices
    with settings.seed and use each case once before starting a new order.

    loss_fn(model, case) returns one finite scalar PyTorch loss connected to
    model weights. It supplies the case's input/answer meanings and prepares
    arrays on the model's hardware. validate_fn(model) returns a dictionary
    of measurements on separate validation cases. Call it in prediction mode
    with gradient calculations disabled; selection_metric names its finite
    score to minimize.

    On strict improvement, copy weights and buffers to CPU and optionally
    call save_best(state_dict, step, metrics). The application supplies the
    checkpoint's format and physical metadata. Equal scores keep the earlier
    model. Stop at a scheduled check that meets target_validation_score or
    after max_steps updates. The returned best weights are separate from
    model, which retains its last updated weights. Inputs are not modified
    by the loop; the application functions control their use.
    """
    if not len(training_cases):
        raise ValueError("Training cases must be nonempty")
    generator = torch.Generator().manual_seed(settings.seed)
    training_losses, validation = [], []
    best_score, best_step, best_state = float("inf"), 0, {}
    target_reached = False
    order, position = [], 0
    for step in range(1, settings.max_steps + 1):
        if position == len(order):
            order = torch.randperm(len(training_cases), generator=generator).tolist()
            position = 0
        case = training_cases[order[position]]
        position += 1
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model, case)
        if loss.ndim != 0 or not torch.isfinite(loss):
            raise ValueError("Training loss must be a finite scalar")
        loss.backward()
        if settings.gradient_clip_norm is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), settings.gradient_clip_norm, error_if_nonfinite=True)
        optimizer.step()
        training_losses.append(loss.item())
        if settings.should_validate(step):
            model.eval()
            with torch.no_grad():
                metrics = dict(validate_fn(model))
            if selection_metric not in metrics:
                raise ValueError(f"Validation metrics are missing {selection_metric}")
            score = float(metrics[selection_metric])
            if not math.isfinite(score):
                raise ValueError("Selected validation score must be finite")
            validation.append({**metrics, "step": step})
            if score < best_score:
                best_score, best_step = score, step
                best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
                if save_best is not None:
                    save_best(best_state, step, metrics)
            if settings.target_validation_score is not None and score <= settings.target_validation_score:
                target_reached = True
                break
    return TrainingResult(
        training_losses=training_losses,
        validation=validation,
        best_model_state=best_state,
        best_step=best_step,
        best_validation_score=best_score,
        target_reached=target_reached,
    )
