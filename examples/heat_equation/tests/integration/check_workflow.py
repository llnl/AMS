# Copyright 2026 Lawrence Livermore National Security, LLC and other
# AMSLib Project Developers
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Check the full heat workflow using an actual numerical solver and learned model.

This compute-node script creates fresh recordings, trains a small model,
evaluates it, exports it, and runs it through C++ AMS. It compares one C++
prediction with the same saved model's Python prediction, and checks that
reference mode returns numerical answers without training files and that
invalid model outputs are rejected. Run it with the compiled heat binary,
baseline configuration, a new output directory, and a CPU/GPU selection.
"""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

import torch
from heat_example.data.contract import FEATURE_CONTRACT
from heat_example.data.corpus import Corpus
from heat_example.workflows.evaluate import tensor_case
from surrogate_data.jsondb import read_tensor
from surrogate_export.torchscript import export_model
from surrogate_training.device import graph_to_device, resolve_device


class InvalidModel(torch.nn.Module):
    """A deliberately unusable predictor for checking failed-output handling."""

    def forward(self, graph: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Return a not-a-number change for every point to trigger rejection."""
        return {"node:delta_u": graph["node_features"][:, :1] * float("nan")}


def command(module, *arguments):
    """Run a heat workflow command in a fresh Python process.

    module names generate/train/evaluate/export; arguments are its command
    options. Raise an error if that command reports failure.
    """
    subprocess.run(
        [sys.executable, "-m", f"heat_example.workflows.{module}", *map(str, arguments)], check=True, cwd="/tmp"
    )


def solution(path, nodes):
    """Read the final ``nodes`` temperature values from an MFEM solution file."""
    return np.asarray([float(value) for value in path.read_text().splitlines()[-nodes:]])


def main():
    """Run the full recorded-data-to-C++-prediction check on the selected processor.

    Save datasets, trained models, and reports under --output-dir. Check
    Python/C++ agreement, AMS reference answers without recording, moved datasets,
    and rejection of invalid outputs/input labels. Print success only
    after every comparison has passed.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heat-binary", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-steps", type=int, default=80, help="Number of training updates")
    parser.add_argument("--val-frequency", type=int, default=20, help="Updates between validation checks")
    parser.add_argument(
        "--latent-feature-dim",
        "--latent-dim",
        dest="latent_feature_dim",
        type=int,
        default=64,
        help="Number of features in each internal point and connection summary",
    )
    args = parser.parse_args()
    binary = args.heat_binary.resolve()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    corpus_path, run = output / "corpus", output / "training"
    command("generate", "--heat-binary", binary, "--config", args.config.resolve(), "--output-dir", corpus_path)
    command(
        "train",
        "--corpus",
        corpus_path,
        "--output-dir",
        run,
        "--device",
        args.device,
        "--max-steps",
        args.max_steps,
        "--val-frequency",
        args.val_frequency,
        "--latent-feature-dim",
        args.latent_feature_dim,
    )
    command(
        "evaluate",
        "--checkpoint",
        run / "checkpoint_best.pt",
        "--corpus",
        corpus_path,
        "--split",
        "test",
        "--device",
        args.device,
        "--output",
        output / "test_error.json",
    )
    model_path = output / "model.pt"
    command("export", "--checkpoint", run / "checkpoint_best.pt", "--output", model_path, "--device", args.device)
    corpus = Corpus(corpus_path)
    raw_graph, raw_target = next(corpus.cases("validation"))
    nodes = len(raw_graph["node_features"])
    graph, _ = tensor_case(raw_graph, raw_target)
    device = resolve_device(args.device)
    model = torch.jit.load(str(model_path), map_location=device)
    with torch.no_grad():
        delta = model(graph_to_device(graph, device))["node:delta_u"].cpu().numpy().reshape(-1)
    expected = raw_graph["node_features"][:, 2].astype(np.float64) + delta
    expected[raw_graph["node_features"][:, 6] == 1] = 0
    configuration = json.loads(args.config.read_text())
    common_arguments = [
        "--mesh",
        str(corpus_path / "validation_000.mesh"),
        "--num-steps",
        "1",
        "--time-step",
        str(configuration["dt"]),
        "--conductivity",
        str(configuration["conductivity"]),
        "--source-mode",
        configuration["source"],
    ]
    surrogate = output / "surrogate"
    subprocess.run(
        [
            str(binary),
            "--mode",
            "surrogate",
            "--model",
            str(model_path),
            "--output-dir",
            str(surrogate),
            *common_arguments,
        ],
        check=True,
    )
    np.testing.assert_allclose(solution(surrogate / "solution.gf", nodes), expected, rtol=1e-5, atol=2e-7)
    summary = json.loads((surrogate / "summary.json").read_text())
    assert summary["surrogate_steps"] == 1 and summary["physics_solves"] == 0

    reference = output / "reference"
    subprocess.run([str(binary), "--mode", "reference", "--output-dir", str(reference), *common_arguments], check=True)
    recorded = corpus.manifests["validation_000"]["cases"][0]
    exact_target = read_tensor(corpus_path / "validation_000", recorded["outputs"]["node"]["delta_u"])
    np.testing.assert_allclose(
        solution(reference / "solution.gf", nodes),
        raw_graph["node_features"][:, 2] + exact_target[:, 0],
        rtol=1e-6,
        atol=3e-8,
    )
    reference_summary = json.loads((reference / "summary.json").read_text())
    assert reference_summary["steps"] == 1
    assert reference_summary["surrogate_steps"] == 0 and reference_summary["physics_solves"] == 1
    assert {path.name for path in reference.iterdir()} == {"mesh.mesh", "solution.gf", "summary.json"}
    relocated = output / "relocated"
    shutil.copytree(corpus_path, relocated)
    assert Corpus(relocated).split_digest("train") == corpus.split_digest("train")
    command(
        "evaluate",
        "--checkpoint",
        run / "checkpoint_best.pt",
        "--corpus",
        relocated,
        "--device",
        args.device,
        "--output",
        output / "relocated_error.json",
    )

    invalid = output / "invalid.pt"
    export_model(InvalidModel(), invalid, device, {"heat_feature_contract": FEATURE_CONTRACT})
    result = subprocess.run(
        [
            str(binary),
            "--mode",
            "surrogate",
            "--model",
            str(invalid),
            "--output-dir",
            str(output / "rejected"),
            *common_arguments,
        ],
        check=False,
    )
    assert result.returncode != 0 and not (output / "rejected/summary.json").exists()
    missing_contract = output / "missing-contract.pt"
    export_model(InvalidModel(), missing_contract, device, {})
    result = subprocess.run(
        [
            str(binary),
            "--mode",
            "surrogate",
            "--model",
            str(missing_contract),
            "--output-dir",
            str(output / "missing"),
            *common_arguments,
        ],
        check=False,
    )
    assert result.returncode != 0 and not (output / "missing").exists()
    print(
        json.dumps(
            {
                "status": "passed",
                "device": str(device),
                "torch": torch.__version__,
                "backend": "rocm" if torch.version.hip else ("cuda" if device.type == "cuda" else "cpu"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
