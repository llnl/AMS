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
Checkpoint tests check that saved models using older names still predict
the same temperature changes and can be saved as TorchScript programs.
"""
import io
import json
import shutil
import tempfile
import unittest
from argparse import Namespace
from contextlib import redirect_stderr
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from heat_example.data.contract import FEATURE_CONTRACT
from heat_example.data.corpus import Corpus
from heat_example.data.normalization import compute_normalization
from heat_example.models.heat_mgn import HeatMGN, build_checkpoint_model, normalized_mse
from heat_example.workflows import train as training_workflow
from surrogate_data.jsondb import manifest_digest
from surrogate_export.torchscript import export_model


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
        latent_feature_dim=8,
        num_message_passing_layers=2,
        mlp_hidden_dims=None,
        latent_layer_norm=False,
        seed=42,
        learning_rate=1e-3,
        weight_decay=1e-6,
        gradient_clip_norm=1.0,
    )


class HeatTests(unittest.TestCase):
    """Check heat inputs, saved data, model rules, and training error targets."""

    def test_training_controls_cli(self):
        """Read default/custom learning controls and an explicit clipping disable flag."""
        scenarios = [
            ([], 1e-3, 1e-6, 1.0),
            (["--learning-rate", "0.005", "--weight-decay", "0.02", "--gradient-clip-norm", "0.5"], 0.005, 0.02, 0.5),
            (["--weight-decay", "0", "--no-gradient-clipping"], 1e-3, 0.0, None),
        ]
        for options, rate, decay, clipping in scenarios:
            with self.subTest(options=options):
                arguments = ["heat-train", "--corpus", "corpus", "--output-dir", "run", *options]
                with patch("sys.argv", arguments), patch.object(training_workflow, "train") as run:
                    training_workflow.main()
                args = run.call_args.args[0]
                self.assertEqual(args.learning_rate, rate)
                self.assertEqual(args.weight_decay, decay)
                self.assertEqual(args.gradient_clip_norm, clipping)

    def test_training_controls_conflicting_clipping_flags(self):
        """Reject a gradient-size limit combined with the flag that disables it."""
        arguments = [
            "heat-train",
            "--corpus",
            "corpus",
            "--output-dir",
            "run",
            "--gradient-clip-norm",
            "0.5",
            "--no-gradient-clipping",
        ]
        with patch("sys.argv", arguments), patch.object(training_workflow, "train") as run:
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                training_workflow.main()
            self.assertEqual(error.exception.code, 2)
            run.assert_not_called()

    def test_training_controls_rejected_before_data_or_outputs(self):
        """Reject invalid controls before choosing hardware, reading data, or writing files."""
        invalid = {
            "learning_rate": (0.0, -1.0, float("nan"), float("inf")),
            "weight_decay": (-1.0, float("nan"), float("inf")),
            "gradient_clip_norm": (0.0, -1.0, float("nan"), float("inf")),
        }
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name, values in invalid.items():
                for value in values:
                    with self.subTest(setting=name, value=value):
                        args = training_arguments(root / "missing-corpus", root / "run", None)
                        setattr(args, name, value)
                        with patch.object(training_workflow, "resolve_device") as device:
                            with self.assertRaises(ValueError):
                                training_workflow.train(args)
                            device.assert_not_called()
                        self.assertFalse(args.output_dir.exists())

    def test_training_controls_forwarded_and_reported(self):
        """Use custom optimizer/gradient controls and save their resolved report values."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            corpus = root / "corpus"
            corpus.mkdir()
            make_corpus(corpus)
            for index, (rate, decay, clipping) in enumerate(((0.005, 0.0, 0.5), (0.01, 0.02, None))):
                with self.subTest(rate=rate, decay=decay, clipping=clipping):
                    args = training_arguments(corpus, root / f"run_{index}", None)
                    args.max_steps = 2
                    args.val_frequency = 1
                    args.learning_rate = rate
                    args.weight_decay = decay
                    args.gradient_clip_norm = clipping
                    with patch.object(training_workflow.torch.optim, "AdamW", wraps=torch.optim.AdamW) as make_optimizer:
                        with patch.object(training_workflow, "fit", wraps=training_workflow.fit) as run_loop:
                            training_workflow.train(args)
                    self.assertEqual(make_optimizer.call_args.kwargs["lr"], rate)
                    self.assertEqual(make_optimizer.call_args.kwargs["weight_decay"], decay)
                    self.assertEqual(run_loop.call_args.kwargs["settings"].gradient_clip_norm, clipping)
                    report = json.loads((args.output_dir / "training_report.json").read_text())
                    self.assertEqual(report["learning_rate"], rate)
                    self.assertEqual(report["weight_decay"], decay)
                    self.assertEqual(report["gradient_clip_norm"], clipping)

    def test_architecture_cli(self):
        """Read defaults, custom sizes, and an empty list of intermediate widths."""
        scenarios = [
            ([], 64, 2, None, False),
            (
                [
                    "--latent-feature-dim",
                    "8",
                    "--num-message-passing-layers",
                    "4",
                    "--mlp-hidden-dims",
                    "12",
                    "6",
                    "--latent-layer-norm",
                ],
                8,
                4,
                [12, 6],
                True,
            ),
            (["--mlp-hidden-dims", "--seed", "7"], 64, 2, [], False),
            (["--latent-dim", "16"], 16, 2, None, False),
        ]
        for options, width, rounds, hidden, normalize in scenarios:
            with self.subTest(options=options):
                arguments = ["heat-train", "--corpus", "corpus", "--output-dir", "run", *options]
                with patch("sys.argv", arguments), patch.object(training_workflow, "train") as run:
                    training_workflow.main()
                args = run.call_args.args[0]
                self.assertEqual(args.latent_feature_dim, width)
                self.assertEqual(args.num_message_passing_layers, rounds)
                self.assertEqual(args.mlp_hidden_dims, hidden)
                self.assertEqual(args.latent_layer_norm, normalize)

    def test_architecture_rejected_before_data_or_outputs(self):
        """Reject invalid model settings before selecting hardware or reading data."""
        invalid = [
            {"latent_feature_dim": 0},
            {"num_message_passing_layers": 0},
            {"num_message_passing_layers": -1},
            {"mlp_hidden_dims": [8, 0]},
            {"mlp_hidden_dims": [-1]},
            {"latent_feature_dim": 1, "latent_layer_norm": True},
        ]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for settings in invalid:
                with self.subTest(settings=settings):
                    args = training_arguments(root / "missing-corpus", root / "run", None)
                    for name, value in settings.items():
                        setattr(args, name, value)
                    with patch.object(training_workflow, "resolve_device") as device:
                        with self.assertRaises(ValueError):
                            training_workflow.train(args)
                        device.assert_not_called()
                    self.assertFalse(args.output_dir.exists())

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
                    self.assertEqual(report["learning_rate"], args.learning_rate)
                    self.assertEqual(report["weight_decay"], args.weight_decay)
                    self.assertEqual(report["gradient_clip_norm"], args.gradient_clip_norm)
                    self.assertEqual(len(report["training_losses"]), updates)
                    self.assertEqual(validation.call_count, len(scores))
                    self.assertEqual(report["validation"][-1]["step"], updates)
                    best = min(report["validation"], key=lambda measurement: measurement["normalized_mse"])
                    checkpoint = torch.load(
                        args.output_dir / "checkpoint_best.pt", map_location="cpu", weights_only=True
                    )
                    self.assertEqual(checkpoint["step"], best["step"])
                    self.assertEqual(checkpoint["best_val_mse"], best["normalized_mse"])
                    expected_architecture = {
                        "latent_feature_dim": args.latent_feature_dim,
                        "num_message_passing_layers": 2,
                        "mlp_hidden_dims": [args.latent_feature_dim],
                        "latent_layer_norm": False,
                    }
                    self.assertEqual(report["architecture"], expected_architecture)
                    self.assertEqual(checkpoint["architecture"], expected_architecture)
                    self.assertFalse(any("processor_blocks" in key for key in checkpoint["model_state_dict"]))
                    self.assertTrue((args.output_dir / "normalization.json").is_file())

    def test_training_custom_architecture_saved_and_evaluated(self):
        """Train a tiny custom model, then reload and evaluate its saved checkpoint."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            corpus_path = root / "corpus"
            corpus_path.mkdir()
            make_corpus(corpus_path)
            args = training_arguments(corpus_path, root / "run", None)
            args.max_steps = 2
            args.val_frequency = 1
            args.num_message_passing_layers = 3
            args.mlp_hidden_dims = [12, 6]
            args.latent_layer_norm = True
            training_workflow.train(args)
            report = json.loads((args.output_dir / "training_report.json").read_text())
            checkpoint = torch.load(args.output_dir / "checkpoint_best.pt", map_location="cpu", weights_only=True)
            expected_architecture = {
                "latent_feature_dim": 8,
                "num_message_passing_layers": 3,
                "mlp_hidden_dims": [12, 6],
                "latent_layer_norm": True,
            }
            self.assertEqual(report["architecture"], expected_architecture)
            self.assertEqual(checkpoint["architecture"], expected_architecture)
            model = build_checkpoint_model(checkpoint).eval()
            cases = [training_workflow.tensor_case(*case) for case in Corpus(corpus_path).cases("validation")]
            metrics = training_workflow.evaluate(
                model, cases, checkpoint["normalization"]["target"]["std"][0], torch.device("cpu")
            )
            self.assertEqual(metrics["normalized_mse"], checkpoint["best_val_mse"])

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


class CheckpointTests(unittest.TestCase):
    """Check current and older saved-model names without changing predictions."""

    def setUp(self):
        """Create a small untrained heat model and one artificial input graph."""
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        make_corpus(self.root)
        corpus = Corpus(self.root)
        normalization = compute_normalization(corpus)
        graph, _ = next(corpus.cases("train"))
        self.graph = {name: torch.from_numpy(value) for name, value in graph.items()}
        torch.manual_seed(42)
        self.architecture = {"latent_feature_dim": 8, "num_message_passing_layers": 3}
        self.model = HeatMGN(normalization, **self.architecture).eval()
        self.checkpoint = {
            "format_version": 1,
            "feature_contract": FEATURE_CONTRACT,
            "normalization": normalization,
            "architecture": self.architecture,
            "model_state_dict": dict(self.model.state_dict()),
        }

    def checkpoint_with_names(self, legacy_architecture=False, legacy_weights=False, *, legacy_summary_width=False):
        """Return a separate checkpoint dictionary with current or older names.

        Keep the original model's weights so predictions should agree exactly.
        Select summary-width, round-count, and weight names independently
        to check checkpoints from each stage of the example.
        """
        architecture = dict(self.architecture)
        if legacy_summary_width:
            architecture["latent_dim"] = architecture.pop("latent_feature_dim")
        if legacy_architecture:
            architecture["blocks"] = architecture.pop("num_message_passing_layers")
        weights = {
            name.replace("core.message_passing_layers.", "core.processor_blocks.") if legacy_weights else name: weight
            for name, weight in self.checkpoint["model_state_dict"].items()
        }
        return {**self.checkpoint, "architecture": architecture, "model_state_dict": weights}

    def test_checkpoint_names_and_predictions(self):
        """Load all name combinations with identical weights and predictions.

        Also check that loading leaves the supplied checkpoint unchanged and
        that a model created without a depth setting still has two rounds.
        """
        expected = self.model(self.graph)["node:delta_u"]
        for legacy_summary_width, legacy_architecture, legacy_weights in product((False, True), repeat=3):
            with self.subTest(width=legacy_summary_width, architecture=legacy_architecture, weights=legacy_weights):
                checkpoint = self.checkpoint_with_names(
                    legacy_architecture, legacy_weights, legacy_summary_width=legacy_summary_width
                )
                architecture_before = dict(checkpoint["architecture"])
                weight_references = dict(checkpoint["model_state_dict"])
                weights_before = {name: weight.clone() for name, weight in weight_references.items()}
                loaded = build_checkpoint_model(checkpoint).eval()
                self.assertEqual(len(loaded.core.message_passing_layers), 3)
                torch.testing.assert_close(loaded(self.graph)["node:delta_u"], expected, rtol=0, atol=0)
                for name, weight in loaded.state_dict().items():
                    torch.testing.assert_close(weight, self.model.state_dict()[name], rtol=0, atol=0)
                self.assertEqual(checkpoint["architecture"], architecture_before)
                self.assertEqual(list(checkpoint["model_state_dict"]), list(weights_before))
                for name, weight in weights_before.items():
                    self.assertIs(checkpoint["model_state_dict"][name], weight_references[name])
                    torch.testing.assert_close(checkpoint["model_state_dict"][name], weight, rtol=0, atol=0)
        default_model = HeatMGN(self.checkpoint["normalization"], latent_feature_dim=8)
        self.assertEqual(len(default_model.core.message_passing_layers), 2)

    def test_checkpoint_rejects_ambiguous_names(self):
        """Reject checkpoints that supply both names for the same setting or weight."""
        for legacy_name, current_name in (
            ("latent_dim", "latent_feature_dim"),
            ("blocks", "num_message_passing_layers"),
        ):
            with self.subTest(setting=legacy_name):
                checkpoint = self.checkpoint_with_names()
                checkpoint["architecture"][legacy_name] = checkpoint["architecture"][current_name]
                with self.assertRaisesRegex(ValueError, f"both {legacy_name} and {current_name}"):
                    build_checkpoint_model(checkpoint)
        for legacy_first in (False, True):
            with self.subTest(legacy_first=legacy_first):
                checkpoint = self.checkpoint_with_names()
                weights = checkpoint["model_state_dict"]
                current_name = next(name for name in weights if name.startswith("core.message_passing_layers."))
                legacy_name = current_name.replace("core.message_passing_layers.", "core.processor_blocks.")
                weights[legacy_name] = weights[current_name]
                if legacy_first:
                    checkpoint["model_state_dict"] = dict(reversed(list(weights.items())))
                with self.assertRaisesRegex(ValueError, "duplicate weight"):
                    build_checkpoint_model(checkpoint)

    def test_checkpoint_weights_remain_strict(self):
        """Reject missing, unexpected, and incorrectly shaped weights after renaming."""
        for legacy in (False, True):
            for problem in ("missing", "extra", "shape"):
                with self.subTest(legacy=legacy, problem=problem):
                    checkpoint = self.checkpoint_with_names(legacy, legacy, legacy_summary_width=legacy)
                    weights = checkpoint["model_state_dict"]
                    name = next(name for name in weights if ".edge_mlp." in name)
                    if problem == "missing":
                        del weights[name]
                    elif problem == "extra":
                        weights["unexpected.weight"] = torch.zeros(1)
                    else:
                        weights[name] = torch.zeros(1)
                    with self.assertRaises(RuntimeError):
                        build_checkpoint_model(checkpoint)

    def test_legacy_checkpoint_torchscript_reload(self):
        """Save a migrated model as TorchScript and reload identical predictions."""
        loaded = build_checkpoint_model(self.checkpoint_with_names(True, True, legacy_summary_width=True)).eval()
        output = self.root / "migrated_model.pt"
        torch.jit.save(torch.jit.script(loaded), str(output))
        reloaded = torch.jit.load(str(output))
        torch.testing.assert_close(
            reloaded(self.graph)["node:delta_u"], self.model(self.graph)["node:delta_u"], rtol=0, atol=0
        )

    def test_checkpoint_custom_architectures_and_ams_export(self):
        """Reload custom models and compare predictions from AMS-compatible exports.

        Include direct transformations, several intermediate MLP layers,
        latent normalization, and a one-entry unnormalized summary.
        """
        settings = [
            {"latent_feature_dim": 8, "num_message_passing_layers": 1, "mlp_hidden_dims": [], "latent_layer_norm": False},
            {"latent_feature_dim": 8, "num_message_passing_layers": 4, "mlp_hidden_dims": [12, 6], "latent_layer_norm": True},
            {"latent_feature_dim": 1, "num_message_passing_layers": 1, "mlp_hidden_dims": [3], "latent_layer_norm": False},
        ]
        for index, architecture in enumerate(settings):
            with self.subTest(architecture=architecture):
                model = HeatMGN(self.checkpoint["normalization"], **architecture).eval()
                checkpoint = {
                    **self.checkpoint,
                    "architecture": architecture,
                    "model_state_dict": dict(model.state_dict()),
                }
                checkpoint_path = self.root / f"checkpoint_{index}.pt"
                torch.save(checkpoint, checkpoint_path)
                loaded = build_checkpoint_model(
                    torch.load(checkpoint_path, map_location="cpu", weights_only=True)
                ).eval()
                expected = model(self.graph)["node:delta_u"]
                self.assertEqual(len(loaded.core.message_passing_layers), architecture["num_message_passing_layers"])
                encoder_widths = [
                    layer.out_features for layer in loaded.core.node_encoder.layers if isinstance(layer, torch.nn.Linear)
                ]
                self.assertEqual(encoder_widths, architecture["mlp_hidden_dims"] + [architecture["latent_feature_dim"]])
                self.assertEqual(
                    any(isinstance(layer, torch.nn.LayerNorm) for layer in loaded.core.node_encoder.layers),
                    architecture["latent_layer_norm"],
                )
                self.assertFalse(any(isinstance(layer, torch.nn.LayerNorm) for layer in loaded.core.node_decoder.layers))
                torch.testing.assert_close(loaded(self.graph)["node:delta_u"], expected, rtol=0, atol=0)
                self.assertTrue(torch.isfinite(expected).all())
                self.assertEqual(expected[0].item(), 0)
                self.assertEqual(expected[2].item(), 0)
                output = self.root / f"model_{index}.pt"
                export_model(loaded, output, torch.device("cpu"), {"heat_feature_contract": FEATURE_CONTRACT})
                reloaded = torch.jit.load(str(output))
                torch.testing.assert_close(reloaded(self.graph)["node:delta_u"], expected)
                self.assertEqual(reloaded.get_ams_info()["heat_feature_contract"], FEATURE_CONTRACT)


if __name__ == "__main__":
    unittest.main()
