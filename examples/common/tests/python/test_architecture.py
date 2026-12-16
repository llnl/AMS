# Copyright 2026 Lawrence Livermore National Security, LLC and other
# AMSLib Project Developers
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Check graph-model settings without constructing or training a model.

These configuration tests verify defaults, explicit MLP widths, and invalid
settings. They can run locally without PyTorch or a compute-node allocation.
Run with Python's unittest discovery.
"""

import json
import unittest

from surrogate_models.architecture import resolve_mgn_architecture


class ArchitectureTests(unittest.TestCase):
    """Check architecture settings shared by different physics examples."""

    def test_defaults_and_serialization(self):
        """Keep original settings and record explicit defaults in JSON."""
        expected = {
            "latent_feature_dim": 8,
            "num_message_passing_layers": 2,
            "mlp_hidden_dims": [8],
            "latent_layer_norm": False,
        }
        architecture = resolve_mgn_architecture(latent_feature_dim=8)
        self.assertEqual(architecture, expected)
        self.assertEqual(json.loads(json.dumps(architecture)), expected)

    def test_explicit_widths_and_list_ownership(self):
        """Accept one width, several widths, or no intermediate MLP layers.

        The returned settings own their width list, so changing that list
        cannot change the caller's original settings.
        """
        for widths, expected in ((6, [6]), ([12, 6], [12, 6]), ([], [])):
            with self.subTest(widths=widths):
                architecture = resolve_mgn_architecture(8, 4, mlp_hidden_dims=widths, latent_layer_norm=True)
                self.assertEqual(architecture["mlp_hidden_dims"], expected)
                self.assertEqual(architecture["num_message_passing_layers"], 4)
                self.assertTrue(architecture["latent_layer_norm"])
                if isinstance(widths, list):
                    architecture["mlp_hidden_dims"].append(2)
                    self.assertEqual(widths, expected)

    def test_invalid_summary_widths_and_round_counts(self):
        """Reject nonpositive or noninteger sizes, including boolean values."""
        for name in ("latent_feature_dim", "num_message_passing_layers"):
            for value in (0, -1, 2.5, True, "2"):
                with self.subTest(setting=name, value=value):
                    settings = {"latent_feature_dim": 8, name: value}
                    with self.assertRaisesRegex(ValueError, name):
                        resolve_mgn_architecture(**settings)

    def test_invalid_mlp_widths(self):
        """Reject invalid intermediate widths and unsupported width containers."""
        for widths in (0, -1, [8, 0], [8, -1], [8, 2.5], [True]):
            with self.subTest(widths=widths):
                with self.assertRaisesRegex(ValueError, "mlp_hidden_dims"):
                    resolve_mgn_architecture(8, mlp_hidden_dims=widths)
        for widths in (True, 2.5, "8", (8,)):
            with self.subTest(widths=widths):
                with self.assertRaisesRegex(TypeError, "mlp_hidden_dims"):
                    resolve_mgn_architecture(8, mlp_hidden_dims=widths)

    def test_latent_normalization_requirements(self):
        """Allow one-entry summaries only when latent normalization is disabled."""
        self.assertEqual(resolve_mgn_architecture(1)["latent_feature_dim"], 1)
        with self.assertRaisesRegex(ValueError, "at least two"):
            resolve_mgn_architecture(1, latent_layer_norm=True)
        for value in (None, 0, 1, "true"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(TypeError, "latent_layer_norm"):
                    resolve_mgn_architecture(8, latent_layer_norm=value)


if __name__ == "__main__":
    unittest.main()
