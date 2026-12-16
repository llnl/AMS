# Copyright 2026 Lawrence Livermore National Security, LLC and other
# AMSLib Project Developers
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Check the shared mesh, data, and model helpers with small made-up inputs.

These tests report whether saved arrays can be read, mesh identifiers and
statistics remain correct, and an exported predictor returns the same
values after loading. The velocity-named model is a test fixture, not a
trained physical simulation. Run with Python's unittest discovery.
"""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from mfem_tools import mesh_identity, read_mesh, structured_mesh, write_mesh
from surrogate_data.jsondb import read_tensor
from surrogate_data.statistics import RunningStatistics
from surrogate_export.torchscript import export_model
from surrogate_models.mgn import MGNCore
from surrogate_training.device import resolve_device


class DifferentPhysicsModel(torch.nn.Module):
    """A tiny graph predictor with two outputs per point for export tests."""

    def __init__(self, *, mlp_hidden_dims=None, latent_layer_norm=False):
        """Create a model with different input/output widths and optional MLP settings."""
        super().__init__()
        num_node_features = 3  # Arbitrary test inputs at each point.
        num_edge_features = 2  # Arbitrary test inputs for each connection.
        num_global_features = 1  # One input shared by the test graph.
        num_node_outputs = 2  # Two predicted test values per point.
        latent_feature_dim = 8  # Width of the small model's internal summaries.
        num_message_passing_layers = 3  # Neighbor-information exchange rounds.
        self.core = MGNCore(
            node_dim=num_node_features,
            edge_dim=num_edge_features,
            global_dim=num_global_features,
            output_dim=num_node_outputs,
            latent_feature_dim=latent_feature_dim,
            num_message_passing_layers=num_message_passing_layers,
            mlp_hidden_dims=mlp_hidden_dims,
            latent_layer_norm=latent_layer_norm,
        )

    def forward(self, graph: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Return two test numbers per point under the name node:velocity."""
        return {
            "node:velocity": self.core(
                graph["node_features"], graph["edge_index"], graph["edge_features"], graph["global_features"]
            )
        }


class CommonTests(unittest.TestCase):
    """Group checks for helpers that can be used outside the heat example."""

    def test_statistics_and_mesh(self):
        """Check column averages, constant-column scaling, mesh writing, and identity."""
        stats = RunningStatistics(2)
        values = np.array([[1.0, 5.0], [3.0, 5.0], [7.0, 5.0]])
        stats.update(values[:1])
        stats.update(values[1:])
        np.testing.assert_allclose(stats.result()["mean"], values.mean(axis=0))
        self.assertEqual(stats.result()["std"][1], 1.0)
        mesh = structured_mesh("triangle", 3)
        with tempfile.TemporaryDirectory() as directory:
            write_mesh(Path(directory) / "grid.mesh", mesh)
            self.assertEqual(
                mesh_identity(mesh), mesh_identity(read_mesh(Path(directory) / "grid.mesh"))
            )

    def test_numpy_reader_is_independent_and_rejects_corruption(self):
        """Check array loading, incomplete-file rejection, and restricted file paths.

        Also verify that the data reader can be imported without loading the
        PyTorch model library.
        """
        subprocess.run(
            [sys.executable, "-c", "import sys; import surrogate_data.jsondb; assert 'torch' not in sys.modules"],
            check=True,
            cwd="/tmp",
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "tensor.bin").write_bytes(np.arange(3, dtype="<f4").tobytes())
            specification = {"path": "tensor.bin", "dtype": "float32", "shape": [3], "byte_size": 12}
            np.testing.assert_array_equal(read_tensor(root, specification), [0, 1, 2])
            with self.assertRaises(ValueError):
                read_tensor(root, {**specification, "byte_size": 4})
            with self.assertRaises(ValueError):
                read_tensor(root, {**specification, "path": "../tensor.bin"})

    def test_other_dimensions_and_export_reload(self):
        """Check that another model shape can be exported and loaded unchanged.

        Compare predictions and labels before/after loading, including loading
        the saved file in a separate Python process. Use the default MLP,
        direct transformations, and two intermediate layers with normalization.
        """
        torch.manual_seed(7)
        graph = {
            "node_features": torch.randn(3, 3),
            "edge_features": torch.randn(4, 2),
            "edge_index": torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]]),
            "global_features": torch.tensor([0.1]),
        }
        for widths, normalize in ((None, False), ([], False), ([12, 6], True)):
            with self.subTest(widths=widths, normalize=normalize):
                model = DifferentPhysicsModel(mlp_hidden_dims=widths, latent_layer_norm=normalize).eval()
                expected = model(graph)["node:velocity"]
                self.assertEqual(expected.shape, (3, 2))
                with tempfile.TemporaryDirectory() as directory:
                    output = Path(directory) / "model.pt"
                    export_model(model, output, resolve_device("cpu"), {"application": "velocity-test"})
                    model = torch.jit.load(str(output))
                    torch.testing.assert_close(model(graph)["node:velocity"], expected)
                    self.assertEqual(model.get_ams_info()["application"], "velocity-test")
                    subprocess.run(
                        [
                            sys.executable,
                            "-c",
                            "import sys, torch; m=torch.jit.load(sys.argv[1]); assert m.get_ams_info()['application']=='velocity-test'",
                            str(output),
                        ],
                        check=True,
                        cwd="/tmp",
                    )

    def test_explicit_defaults_preserve_initial_weights(self):
        """Create identical default models from implicit and explicit MLP settings."""
        torch.manual_seed(7)
        implicit = DifferentPhysicsModel()
        torch.manual_seed(7)
        explicit = DifferentPhysicsModel(mlp_hidden_dims=[8], latent_layer_norm=False)
        self.assertEqual(list(implicit.state_dict()), list(explicit.state_dict()))
        for name, weight in implicit.state_dict().items():
            torch.testing.assert_close(weight, explicit.state_dict()[name], rtol=0, atol=0)

    def test_invalid_device(self):
        """Check that an unknown processor name is rejected."""
        with self.assertRaises(ValueError):
            resolve_device("invalid")


if __name__ == "__main__":
    unittest.main()
