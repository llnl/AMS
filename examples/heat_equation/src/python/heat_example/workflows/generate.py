# Copyright 2026 Lawrence Livermore National Security, LLC and other
# AMSLib Project Developers
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Record numerical heat steps to create examples for learning.

The heat-generate-data command makes meshes and runs the C++ heat solver.
It saves the current temperatures and the solver's next-step temperature
changes for every step, then lists the resulting trajectories in an
inventory. The result is a corpus that heat-train and heat-evaluate read.
"""

import argparse
import json
import subprocess
from pathlib import Path

from heat_example.data.contract import FEATURE_CONTRACT
from heat_example.data.corpus import Corpus
from mfem_tools.mesh import mesh_identity, structured_square, write_mesh
from surrogate_data.jsondb import manifest_digest, read_manifest


def generate(binary, output, configuration):
    """Create meshes, run numerical heat simulations, and save their examples.

    binary is the compiled heat_equation program; output is a new corpus
    directory. configuration specifies grid sizes per data group,
    trajectory length, time step, conductivity, and stationary source.
    Save mesh files, recordings, and dataset_index.json, then check them.
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    index = {"format_version": 1, "feature_contract": FEATURE_CONTRACT, "trajectories": []}
    for split, meshes in configuration["meshes"].items():
        for ordinal, cells in enumerate(meshes):
            identity = f"{split}_{ordinal:03d}"
            points, triangles, boundary = structured_square(cells)
            mesh = output / f"{identity}.mesh"
            write_mesh(mesh, points, triangles, boundary)
            directory = output / identity
            subprocess.run(
                [
                    str(Path(binary).resolve()),
                    "--mode",
                    "export-data",
                    "--mesh",
                    str(mesh.resolve()),
                    "--num-steps",
                    str(configuration["steps"]),
                    "--time-step",
                    str(configuration["dt"]),
                    "--conductivity",
                    str(configuration["conductivity"]),
                    "--source-mode",
                    configuration["source"],
                    "--output-dir",
                    str(directory.resolve()),
                ],
                check=True,
            )
            manifests = list(directory.glob("*_jsondb.json"))
            if len(manifests) != 1:
                raise ValueError("Expected one finalized JSONDB manifest")
            manifest = read_manifest(manifests[0])
            if len(manifest["cases"]) != configuration["steps"]:
                raise ValueError("Incomplete trajectory recording")
            index["trajectories"].append(
                {
                    "id": identity,
                    "split": split,
                    "path": identity,
                    "mesh_id": mesh_identity(points, triangles, boundary),
                    "manifest": manifests[0].name,
                    "payload_digest": manifest_digest(directory, manifest),
                }
            )
    (output / "dataset_index.json").write_text(json.dumps(index, indent=2) + "\n")
    corpus = Corpus(output)
    for split in configuration["meshes"]:
        for _ in corpus.cases(split):
            pass


def main():
    """Read heat-generate-data options and create the requested dataset.

    --heat-binary selects the solver executable, --config selects the JSON
    simulation settings, and --output-dir selects a new corpus directory.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heat-binary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    generate(args.heat_binary, args.output_dir, json.loads(args.config.read_text()))


if __name__ == "__main__":
    main()
