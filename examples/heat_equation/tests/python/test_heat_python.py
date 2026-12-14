# Copyright 2026 Lawrence Livermore National Security, LLC and other
# AMSLib Project Developers
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Check heat data handling and prediction rules with a tiny artificial dataset.

The recorded answers here are chosen test values, not temperatures from
a numerical simulation. They let tests recognize whether normalization
uses the correct data group, fixed points stay unchanged, and file changes
are detected. Tiny training runs with controlled validation scores check
error targets, update limits, and saved reports. Run with unittest discovery.
"""
import json
import shutil
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from heat_example.data.contract import FEATURE_CONTRACT
from heat_example.data.corpus import Corpus
from heat_example.data.normalization import compute_normalization
from heat_example.models.heat_mgn import HeatMGN, normalized_mse
from heat_example.workflows import train as training_workflow
from surrogate_data.jsondb import manifest_digest


def make_corpus(root):
    """Write three tiny made-up recordings under ``root`` for the tests.

    Create train, validation, and test groups with deliberately different
    temperature changes. Each graph has two fixed points and one free
    point; each group has its own test mesh identifier.
    """
    rows = []
    for split, value in [("train", 0.1), ("validation", 10.0), ("test", 20.0)]:
        directory = root / split
        directory.mkdir()
        nodes = np.array([[0, 0, 0, 1, 0, 1, 1], [0.5, 0.5, 0.2, 1, 0, 0, 0], [1, 1, 0, 1, 0, 1, 1]], dtype="<f4")
        arrays = {
            "node_features": nodes,
            "edge_index": np.array([[0, 1, 1, 2], [1, 0, 2, 1]], dtype="<i8"),
            "edge_features": np.array(
                [[0.5, 0.5, 2**-0.5, 1], [-0.5, -0.5, 2**-0.5, 1], [0.5, 0.5, 2**-0.5, 1], [-0.5, -0.5, 2**-0.5, 1]],
                dtype="<f4",
            ),
            "global_features": np.array([0.01, 0], dtype="<f4"),
            "delta_u": np.array([[0], [value], [0]], dtype="<f8"),
        }
        specifications = {}
        for name, array in arrays.items():
            (directory / f"{name}.bin").write_bytes(array.tobytes())
            specifications[name] = {
                "path": f"{name}.bin",
                "dtype": str(array.dtype),
                "shape": list(array.shape),
                "byte_size": array.nbytes,
            }
        target = specifications.pop("delta_u")
        manifest = {
            "format_version": 1,
            "endianness": "little",
            "cases": [{"tensors": specifications, "outputs": {"node": {"delta_u": target}}}],
        }
        (directory / "heat.json").write_text(json.dumps(manifest))
        rows.append(
            {
                "id": split,
                "split": split,
                "path": split,
                "manifest": "heat.json",
                "mesh_id": split,
                "payload_digest": manifest_digest(directory, manifest),
            }
        )
    (root / "dataset_index.json").write_text(
        json.dumps({"format_version": 1, "feature_contract": FEATURE_CONTRACT, "trajectories": rows})
    )


def training_arguments(corpus, output, target):
    """Select a tiny CPU training run for checking validation stopping behavior.

    Use five updates with checks at updates two, four, and five. target is
    the requested normalized validation MSE, or None to use all updates.
    """
    return Namespace(
        corpus=corpus,
        output_dir=output,
        normalization=None,
        device="cpu",
        max_steps=5,
        val_frequency=2,
        target_val_mse=target,
        latent_dim=8,
        seed=42,
    )


class HeatTests(unittest.TestCase):
    """Check heat inputs, saved data, model rules, and training error targets."""

    def test_training_target_cli(self):
        """Check that command options accept an optional numeric error target."""
        for target in (None, 0.0, 0.01):
            with self.subTest(target=target):
                arguments = ["heat-train", "--corpus", "corpus", "--output-dir", "run"]
                if target is not None:
                    arguments.extend(["--target-val-mse", str(target)])
                with patch("sys.argv", arguments), patch.object(training_workflow, "train") as run:
                    training_workflow.main()
                self.assertEqual(run.call_args.args[0].target_val_mse, target)

    def test_training_target_rejects_invalid_values(self):
        """Reject negative or nonfinite targets before creating run files."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for target in (-1.0, float("nan"), float("inf"), -float("inf")):
                with self.subTest(target=target):
                    args = training_arguments(root / "missing-corpus", root / "run", target)
                    with self.assertRaisesRegex(ValueError, "Target validation MSE must be finite and nonnegative"):
                        training_workflow.train(args)
                    self.assertFalse(args.output_dir.exists())

    def test_training_target_and_update_limit(self):
        """Check target stopping and saved checkpoints with known validation scores.

        Perform real weight updates on the tiny corpus. Supply validation
        scores to check early stopping, an unreached target, no target,
        reaching the target on the final update, and a zero-error target.
        """
        scenarios = [
            ("reached", 0.1, [0.4, 0.1], 4, True),
            ("unreached", 0.1, [0.2, 0.4, 0.3], 5, False),
            ("no_target", None, [0.4, 0.1, 0.05], 5, False),
            ("final_update", 0.1, [0.4, 0.3, 0.1], 5, True),
            ("zero_target", 0.0, [0.0], 2, True),
        ]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            corpus = root / "corpus"
            corpus.mkdir()
            make_corpus(corpus)
            for name, target, scores, updates, reached in scenarios:
                with self.subTest(scenario=name):
                    args = training_arguments(corpus, root / name, target)
                    measurements = [{"normalized_mse": score} for score in scores]
                    with patch.object(training_workflow, "evaluate", side_effect=measurements) as validation:
                        training_workflow.train(args)
                    report = json.loads((args.output_dir / "training_report.json").read_text())
                    self.assertEqual(report["updates"], updates)
                    self.assertEqual(report["max_steps"], args.max_steps)
                    self.assertEqual(report["target_val_mse"], target)
                    self.assertEqual(report["target_reached"], reached)
                    self.assertEqual(len(report["training_losses"]), updates)
                    self.assertEqual(validation.call_count, len(scores))
                    self.assertEqual(report["validation"][-1]["step"], updates)
                    best = min(report["validation"], key=lambda measurement: measurement["normalized_mse"])
                    checkpoint = torch.load(
                        args.output_dir / "checkpoint_best.pt", map_location="cpu", weights_only=True
                    )
                    self.assertEqual(checkpoint["step"], best["step"])
                    self.assertEqual(checkpoint["best_val_mse"], best["normalized_mse"])
                    self.assertTrue((args.output_dir / "normalization.json").is_file())

    def test_normalization_uses_train_only_and_relocation(self):
        """Check train-only statistics and reading after a dataset directory moves.

        Also change a saved answer and check that the data reader detects it.
        """
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "original"
            root.mkdir()
            make_corpus(root)
            corpus = Corpus(root)
            normalization = compute_normalization(corpus)
            self.assertAlmostEqual(normalization["target"]["mean"][0], 0.1)
            self.assertEqual(normalization["node"]["normalize_mask"][-2:], [False, False])
            relocated = Path(temporary) / "relocated"
            shutil.copytree(root, relocated)
            self.assertEqual(Corpus(relocated).split_digest("train"), corpus.split_digest("train"))
            (relocated / "train/delta_u.bin").write_bytes(bytes(24))
            with self.assertRaises(ValueError):
                Corpus(relocated)

    def test_split_leakage_and_contract(self):
        """Check rejection of shared meshes across groups and unknown input labels."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            make_corpus(root)
            path = root / "dataset_index.json"
            index = json.loads(path.read_text())
            index["trajectories"][1]["mesh_id"] = "train"
            path.write_text(json.dumps(index))
            with self.assertRaises(ValueError):
                Corpus(root)
            index["feature_contract"] = "historical"
            path.write_text(json.dumps(index))
            with self.assertRaises(ValueError):
                Corpus(root)

    def test_boundary_mask_gradient_and_input_ownership(self):
        """Check that fixed points stay unchanged and input arrays are preserved.

        Also verify that a prediction error can reach the learned weights
        during training, while normalization statistics remain fixed.
        """
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            make_corpus(root)
            corpus = Corpus(root)
            normalization = compute_normalization(corpus)
            graph, target = next(corpus.cases("train"))
            graph = {name: torch.from_numpy(value) for name, value in graph.items()}
            original = {name: value.clone() for name, value in graph.items()}
            model = HeatMGN(normalization, 8)
            prediction = model(graph)["node:delta_u"]
            self.assertEqual(prediction[0].item(), 0)
            self.assertEqual(prediction[2].item(), 0)
            loss = normalized_mse(prediction, torch.from_numpy(target).float(), graph["node_features"], 1.0)
            loss.backward()
            self.assertTrue(
                any(parameter.grad is not None and parameter.grad.abs().sum() > 0 for parameter in model.parameters())
            )
            for name, value in graph.items():
                torch.testing.assert_close(value, original[name])
            self.assertTrue(all(not value.requires_grad for value in model.buffers()))


if __name__ == "__main__":
    unittest.main()
