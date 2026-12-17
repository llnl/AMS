# Copyright 2026 Lawrence Livermore National Security, LLC and other
# AMSLib Project Developers
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Check optimizer controls, training limits, validation timing, and JSON reports.

These configuration and file-format tests require no PyTorch, training,
or numerical simulation. Run locally with Python's unittest discovery.
"""

import json
import tempfile
import unittest
from pathlib import Path

from surrogate_training.reporting import write_json_report
from surrogate_training.settings import OptimizerSettings, TrainingSettings


class OptimizerSettingsTests(unittest.TestCase):
    """Check configurable learning rate and weight decay without PyTorch."""

    def test_defaults_and_disabled_decay(self):
        """Preserve current heat defaults and allow positive rates with zero decay."""
        defaults = OptimizerSettings()
        self.assertEqual(defaults.learning_rate, 1e-3)
        self.assertEqual(defaults.weight_decay, 1e-6)
        custom = OptimizerSettings(learning_rate=0.005, weight_decay=0.0)
        self.assertEqual(custom.learning_rate, 0.005)
        self.assertEqual(custom.weight_decay, 0.0)

    def test_invalid_optimizer_controls(self):
        """Reject nonpositive rates, negative decay, and nonfinite controls."""
        for value in (0.0, -1.0, float("nan"), float("inf"), -float("inf")):
            with self.subTest(learning_rate=value):
                with self.assertRaisesRegex(ValueError, "Learning rate"):
                    OptimizerSettings(learning_rate=value)
        for value in (-1.0, float("nan"), float("inf"), -float("inf")):
            with self.subTest(weight_decay=value):
                with self.assertRaisesRegex(ValueError, "Weight decay"):
                    OptimizerSettings(weight_decay=value)


class TrainingSettingsTests(unittest.TestCase):
    """Check the controls shared by different examples' training runs."""

    def test_validation_schedule_and_final_update(self):
        """Check periodic validation and a final check between intervals."""
        for frequency, expected in ((2, [2, 4, 5]), (5, [5]), (10, [5])):
            with self.subTest(frequency=frequency):
                settings = TrainingSettings(max_steps=5, validation_frequency=frequency)
                actual = [step for step in range(1, settings.max_steps + 1) if settings.should_validate(step)]
                self.assertEqual(actual, expected)

    def test_defaults_and_optional_controls(self):
        """Keep the heat defaults and accept other examples' finite score targets."""
        settings = TrainingSettings()
        self.assertEqual(settings.max_steps, 500)
        self.assertEqual(settings.validation_frequency, 25)
        self.assertEqual(settings.seed, 42)
        self.assertIsNone(settings.target_validation_score)
        self.assertEqual(settings.gradient_clip_norm, 1.0)
        custom = TrainingSettings(target_validation_score=-0.5, gradient_clip_norm=None)
        self.assertEqual(custom.target_validation_score, -0.5)
        self.assertIsNone(custom.gradient_clip_norm)

    def test_invalid_limits_and_seed(self):
        """Reject nonpositive or noninteger limits before a training run."""
        for name in ("max_steps", "validation_frequency"):
            for value in (0, -1, 2.5, True):
                with self.subTest(setting=name, value=value):
                    with self.assertRaisesRegex(ValueError, name):
                        TrainingSettings(**{name: value})
        for value in (True, 2.5, "42"):
            with self.subTest(seed=value):
                with self.assertRaisesRegex(ValueError, "seed"):
                    TrainingSettings(seed=value)

    def test_nonfinite_target_and_invalid_gradient_limit(self):
        """Reject nonfinite stopping targets and invalid gradient clipping sizes."""
        for value in (float("nan"), float("inf"), -float("inf")):
            with self.subTest(target=value):
                with self.assertRaisesRegex(ValueError, "Target validation score"):
                    TrainingSettings(target_validation_score=value)
        for value in (0.0, -1.0, float("nan"), float("inf")):
            with self.subTest(limit=value):
                with self.assertRaisesRegex(ValueError, "Gradient clipping norm"):
                    TrainingSettings(gradient_clip_norm=value)


class ReportingTests(unittest.TestCase):
    """Check readable reports and rejection before file contents are changed."""

    def test_json_report_contents_and_newline(self):
        """Write selected measurements and recover them unchanged from JSON."""
        report = {"updates": 2, "validation": [{"step": 2, "velocity_error": 0.1}], "target": None}
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "report.json"
            write_json_report(output, report)
            self.assertEqual(json.loads(output.read_text()), report)
            self.assertTrue(output.read_text().endswith("\n"))

    def test_invalid_report_preserves_existing_file(self):
        """Reject nonfinite or unsupported values before replacing a report."""
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "report.json"
            output.write_text("previous report\n")
            for value in (float("nan"), float("inf"), object()):
                with self.subTest(value=value):
                    with self.assertRaises((TypeError, ValueError)):
                        write_json_report(output, {"score": value})
                    self.assertEqual(output.read_text(), "previous report\n")


if __name__ == "__main__":
    unittest.main()
