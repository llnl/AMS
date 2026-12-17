# Copyright 2026 Lawrence Livermore National Security, LLC and other
# AMSLib Project Developers
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Choose learning controls, update limits, and validation timing.

One update adjusts learned weights using one recorded example. A validation
check measures predictions on separate examples without changing weights.
These settings describe those actions without assuming a physics problem
or requiring PyTorch.
"""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class OptimizerSettings:
    """Choose learning rate and weight decay for an application's optimizer.

    learning_rate controls the scale of changes to learned weights.
    weight_decay controls how strongly the optimizer shrinks weights;
    zero disables decay. The application chooses the optimizer, such as
    PyTorch AdamW, and passes these settings when constructing it.
    These are configurable defaults, independent of the physics example.
    """

    learning_rate: float = 1e-3
    weight_decay: float = 1e-6

    def __post_init__(self):
        """Reject invalid optimizer controls before model or output creation."""
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("Learning rate must be finite and positive")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("Weight decay must be finite and nonnegative")


@dataclass(frozen=True)
class TrainingSettings:
    """Limits and scheduling for a run that minimizes a validation score.

    max_steps limits weight updates; validation_frequency sets the number
    of updates between checks. The last update is always checked. seed
    selects the shuffled case order. The application initializes its model
    separately, normally with the same seed.

    target_validation_score optionally stops learning when the selected
    score is at or below it. Its meaning and units come from the example;
    it may be negative. gradient_clip_norm limits the combined size of
    weight gradients before each update; None disables that limit.
    """

    max_steps: int = 500
    validation_frequency: int = 25
    seed: int = 42
    target_validation_score: float | None = None
    gradient_clip_norm: float | None = 1.0

    def __post_init__(self):
        """Reject invalid limits and nonfinite targets before a run starts."""
        for name, value in (("max_steps", self.max_steps), ("validation_frequency", self.validation_frequency)):
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.seed) is not int:
            raise ValueError("seed must be an integer")
        if self.target_validation_score is not None and not math.isfinite(self.target_validation_score):
            raise ValueError("Target validation score must be finite")
        if self.gradient_clip_norm is not None and (
            not math.isfinite(self.gradient_clip_norm) or self.gradient_clip_norm <= 0
        ):
            raise ValueError("Gradient clipping norm must be finite and positive")

    def should_validate(self, step: int) -> bool:
        """Report whether completed update ``step`` needs a validation check.

        The loop supplies update numbers from one through max_steps. Check
        every validation_frequency updates and at the final update.
        """
        return step % self.validation_frequency == 0 or step == self.max_steps
