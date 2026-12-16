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
import math
import subprocess
from pathlib import Path

from heat_example.data.contract import FEATURE_CONTRACT
from heat_example.data.corpus import Corpus
from mfem_tools import (
    expand_mesh_specs,
    mesh_identity,
    mesh_quality,
    random_mesh,
    read_mesh,
    structured_mesh,
    write_mesh,
)
from surrogate_data.jsondb import manifest_digest, read_manifest


def _prepare_meshes(configuration, mesh_base_dir):
    """Create and check every requested mesh before starting a heat simulation.

    configuration supplies the simulation settings and train/validation/test mesh
    requests; mesh_base_dir selects the directory for relative input-file paths.
    Return a list of (MeshData, inventory-row) pairs, with names, group assignments,
    mesh fingerprints, generation settings and geometry reports.

    Reject invalid settings/meshes, dimensions or shapes outside the 2D heat
    example, and a mesh shared between data groups. This prepares geometry without
    running the heat solver or creating the output corpus directory.
    """
    if type(configuration.get("steps")) is not int or configuration["steps"] < 1:
        raise ValueError("steps must be a positive integer")
    for name in ("dt", "conductivity"):
        value = configuration.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    if configuration.get("source") not in {"none", "constant", "gaussian"}:
        raise ValueError("source must be none, constant, or gaussian")
    specifications = configuration.get("meshes")
    if not isinstance(specifications, dict) or not specifications or set(specifications) - {"train", "validation", "test"}:
        raise ValueError("meshes must name nonempty train, validation or test groups")
    prepared = []
    mesh_splits = {}
    # Validate all request syntax before generating even the first mesh.
    expanded = {split: expand_mesh_specs(meshes) for split, meshes in specifications.items()}
    for split, requests in expanded.items():
        for ordinal, request in enumerate(requests):
            kind = request["kind"]
            if kind == "structured":
                mesh = structured_mesh(request["geometry"], request["cells"])
            elif kind == "random":
                mesh = random_mesh(**{key: value for key, value in request.items() if key != "kind"})
            else:
                mesh = read_mesh(Path(mesh_base_dir) / request["path"])
                mesh.metadata = {"kind": "file", "source": request["path"]}
            if mesh.dimension != 2 or mesh.elements.geometry not in {"triangle", "quadrilateral"}:
                raise ValueError("The heat example requires 2D triangle or quadrilateral meshes")
            quality = mesh_quality(mesh, limits=request.get("quality_limits"))
            mesh_id = mesh_identity(mesh)
            previous = mesh_splits.setdefault(mesh_id, split)
            if previous != split:
                raise ValueError(f"The same mesh appears in {previous} and {split}; choose disjoint meshes/seeds")
            identity = f"{split}_{ordinal:03d}"
            row = {
                "id": identity,
                "split": split,
                "path": identity,
                "mesh_id": mesh_id,
                "generation": mesh.metadata,
                "mesh_quality": quality,
            }
            prepared.append((mesh, row))
    return prepared


def generate(binary, output, configuration, *, mesh_base_dir=None):
    """Record numerical heat inputs and answers for the requested mesh campaign.

    binary is the compiled heat program; output must name a new corpus directory;
    configuration gives mesh requests, step count, time step, conductivity and
    source. Relative mesh-file paths use mesh_base_dir, or the current directory
    when it is omitted. Check every mesh before creating output or running physics.

    Write a normalized mesh copy and recorded trajectory for each request, then
    write dataset_index.json and check that all cases can be read. Generation
    settings and mesh-quality reports accompany the inventory rows. Return None
    on success. Mesh copies make the corpus movable; its format and heat input
    columns are unchanged from the baseline.
    """
    output = Path(output)
    if output.exists():
        raise ValueError("Output directory already exists")
    prepared = _prepare_meshes(configuration, Path.cwd() if mesh_base_dir is None else mesh_base_dir)
    output.mkdir(parents=True, exist_ok=False)
    index = {"format_version": 1, "feature_contract": FEATURE_CONTRACT, "trajectories": []}
    for mesh, row in prepared:
        mesh_path = output / f"{row['id']}.mesh"
        write_mesh(mesh_path, mesh)
        directory = output / row["path"]
        subprocess.run(
            [
                str(Path(binary).resolve()),
                "--mode", "export-data",
                "--mesh", str(mesh_path.resolve()),
                "--num-steps", str(configuration["steps"]),
                "--time-step", str(configuration["dt"]),
                "--conductivity", str(configuration["conductivity"]),
                "--source-mode", configuration["source"],
                "--output-dir", str(directory.resolve()),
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
                **row,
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
    generate(
        args.heat_binary,
        args.output_dir,
        json.loads(args.config.read_text()),
        mesh_base_dir=args.config.resolve().parent,
    )


if __name__ == "__main__":
    main()
