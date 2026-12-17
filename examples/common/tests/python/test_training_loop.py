# Copyright 2026 Lawrence Livermore National Security, LLC and other
# AMSLib Project Developers
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Check reusable training with a tiny predictor of two made-up quantities.

The model has no heat or graph-specific inputs. Real weight updates check
sampling, stopping, validation mode, and selected snapshots. Controlled
validation scores make checkpoint selection predictable. Run these tests
in a compute-node allocation with PyTorch installed.
"""

import json
import subprocess
import sys
import unittest
from unittest.mock import patch

import torch

from surrogate_training.loop import fit
from surrogate_training.settings import TrainingSettings


class TrainingLoopTests(unittest.TestCase):
    """Check training mechanics independently of any particular physics model."""

    def setUp(self):
        """Prepare two-output test cases, a small model, and event records."""
        torch.manual_seed(42)
        num_inputs = 2
        num_outputs = 2
        self.model = torch.nn.Linear(num_inputs, num_outputs)
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=0.1)
        self.cases = [
            (index, torch.tensor([[1.0, index + 1.0]]), torch.tensor([[0.5, -0.5]]))
            for index in range(3)
        ]
        self.seen, self.saved = [], []

    def loss_fn(self, model, case):
        """Return error for two test outputs and record the sampled case number."""
        self.assertTrue(model.training)
        self.assertTrue(torch.is_grad_enabled())
        index, inputs, target = case
        self.seen.append(index)
        return ((model(inputs) - target) ** 2).mean()

    def save_best(self, state_dict, step, metrics):
        """Keep selected snapshots so tests can inspect their values and lifetime."""
        self.saved.append((state_dict, step, dict(metrics)))

    def run_training(self, scores, **settings):
        """Train with known validation scores under the supplied loop settings."""
        measurements = iter(scores)

        def validate_fn(model):
            """Return a known test score without calculating gradients."""
            self.assertFalse(model.training)
            self.assertFalse(torch.is_grad_enabled())
            return {"velocity_error": next(measurements), "cases": len(self.cases)}

        return fit(
            self.model,
            self.optimizer,
            self.cases,
            settings=TrainingSettings(**settings),
            loss_fn=self.loss_fn,
            validate_fn=validate_fn,
            selection_metric="velocity_error",
            save_best=self.save_best,
        )

    def test_each_case_once_per_order_and_reproducibility(self):
        """Use every case before reshuffling and reproduce case order with a seed."""
        self.run_training([0.4], max_steps=7, validation_frequency=7, seed=17)
        first_order = list(self.seen)
        for offset in (0, 3):
            self.assertEqual(set(first_order[offset : offset + 3]), {0, 1, 2})
        self.seen.clear()
        self.run_training([0.4], max_steps=7, validation_frequency=7, seed=17)
        self.assertEqual(self.seen, first_order)

    def test_target_stopping_and_report(self):
        """Stop at a validation target and report real completed weight updates."""
        before = self.model.weight.detach().clone()
        result = self.run_training(
            [0.4, 0.1], max_steps=5, validation_frequency=2, target_validation_score=0.1
        )
        self.assertEqual(result.updates, 4)
        self.assertTrue(result.target_reached)
        self.assertEqual([row["step"] for row in result.validation], [2, 4])
        self.assertEqual(result.best_step, 4)
        self.assertEqual(result.best_validation_score, 0.1)
        self.assertFalse(torch.equal(before, self.model.weight))
        report = result.to_report()
        self.assertEqual(json.loads(json.dumps(report)), report)
        self.assertNotIn("best_model_state", report)

    def test_single_update_and_gradient_clipping(self):
        """Match a known scalar weight update, with and without gradient clipping."""
        for clipping, expected_weight in ((None, 0.2), (1.0, 0.1)):
            with self.subTest(clipping=clipping):
                model = torch.nn.Linear(1, 1, bias=False)
                with torch.no_grad():
                    model.weight.zero_()
                optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
                inputs, target = torch.ones(1, 1), torch.ones(1, 1)
                result = fit(
                    model, optimizer, [(inputs, target)],
                    settings=TrainingSettings(max_steps=1, gradient_clip_norm=clipping),
                    loss_fn=lambda current, case: ((current(case[0]) - case[1]) ** 2).mean(),
                    validate_fn=lambda current: {"scalar_error": 0.5},
                    selection_metric="scalar_error",
                )
                self.assertAlmostEqual(model.weight.item(), expected_weight, places=6)
                self.assertEqual(result.training_losses, [1.0])
                torch.testing.assert_close(result.best_model_state["weight"], model.weight, rtol=0, atol=0)

    def test_final_check_ties_and_snapshot_ownership(self):
        """Keep the earlier model on a tie and preserve snapshots after later updates."""
        result = self.run_training([0.1, 0.1, 0.3], max_steps=5, validation_frequency=2)
        self.assertEqual([row["step"] for row in result.validation], [2, 4, 5])
        self.assertEqual(result.best_step, 2)
        self.assertEqual(len(self.saved), 1)
        snapshot = result.best_model_state
        self.assertIs(snapshot, self.saved[0][0])
        saved_weight = snapshot["weight"].clone()
        self.assertFalse(torch.equal(snapshot["weight"], self.model.weight))
        with torch.no_grad():
            self.model.weight.add_(1.0)
        torch.testing.assert_close(snapshot["weight"], saved_weight, rtol=0, atol=0)
        self.assertEqual(snapshot["weight"].device.type, "cpu")
        self.assertFalse(snapshot["weight"].requires_grad)

    def test_final_target_and_negative_score(self):
        """Check the final update and allow a target with application-specific units."""
        result = self.run_training(
            [0.2, 0.1, -0.1],
            max_steps=5,
            validation_frequency=2,
            target_validation_score=-0.1,
            gradient_clip_norm=None,
        )
        self.assertEqual(result.updates, 5)
        self.assertTrue(result.target_reached)
        self.assertEqual(result.best_validation_score, -0.1)

    def test_missing_or_nonfinite_validation_score(self):
        """Reject invalid selection measurements before saving any weights."""
        for metrics in ({"other_metric": 0.1}, {"velocity_error": float("nan")}, {"velocity_error": float("inf")}):
            with self.subTest(metrics=metrics):
                with self.assertRaises(ValueError):
                    fit(
                        self.model, self.optimizer, self.cases,
                        settings=TrainingSettings(max_steps=1),
                        loss_fn=self.loss_fn,
                        validate_fn=lambda model: metrics,
                        selection_metric="velocity_error",
                        save_best=self.save_best,
                    )
                self.assertFalse(self.saved)

    def test_empty_cases_and_invalid_loss_do_not_update_weights(self):
        """Reject missing cases, nonfinite loss, or a vector loss before an update."""
        for cases, loss in (
            ([], torch.tensor(0.0)),
            (self.cases, torch.tensor(float("nan"))),
            (self.cases, torch.ones(2)),
        ):
            with self.subTest(cases=len(cases), loss=loss):
                with patch.object(self.optimizer, "step") as update:
                    with self.assertRaises(ValueError):
                        fit(
                            self.model, self.optimizer, cases,
                            settings=TrainingSettings(max_steps=1),
                            loss_fn=lambda model, case: loss,
                            validate_fn=lambda model: {"velocity_error": 0.1},
                            selection_metric="velocity_error",
                        )
                    update.assert_not_called()

    def test_shared_loop_imports_without_heat(self):
        """Import the common loop in a fresh process without importing heat code."""
        subprocess.run(
            [sys.executable, "-c", "import sys; import surrogate_training.loop; assert 'heat_example' not in sys.modules"],
            check=True,
        )


if __name__ == "__main__":
    unittest.main()
