# Copyright 2026 Lawrence Livermore National Security, LLC and other
# AMSLib Project Developers
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Open the collection of recorded heat examples used to teach a model.

A corpus is the whole dataset directory. A trajectory is the sequence of
saved time steps from one simulation. Each recorded step is a case: input
numbers plus the numerical solver's answer. The inventory assigns entire
trajectories and meshes to training, validation, or test groups.
"""

import hashlib
import json
from pathlib import Path

from surrogate_data.jsondb import manifest_digest, read_manifest, read_tensor, resolve_inside

from .contract import FEATURE_CONTRACT, validate_case


class Corpus:
    """Provide recorded heat inputs and answers from a dataset directory.

    The constructor checks its inventory and files. cases() supplies the
    steps from a named group, and split_digest() identifies that group's
    contents. The class reads numbers but does not train a model.
    """

    def __init__(self, root):
        """Open ``root`` and check its recording inventory and array contents.

        root contains dataset_index.json and trajectory subdirectories.
        Reject unknown input formats, repeated trajectory identifiers, changed
        recording contents, or a mesh shared between different data groups.
        """
        self.root = Path(root)
        self.index = json.loads((self.root / "dataset_index.json").read_text())
        if self.index.get("format_version") != 1 or self.index.get("feature_contract") != FEATURE_CONTRACT:
            raise ValueError("Requires a new directed-edge heat corpus")
        self.manifests = {}
        mesh_splits = {}
        identities = set()
        for row in self.index["trajectories"]:
            if row["split"] not in {"train", "validation", "test"} or row["id"] in identities:
                raise ValueError("Invalid split or duplicate trajectory")
            identities.add(row["id"])
            if mesh_splits.setdefault(row["mesh_id"], row["split"]) != row["split"]:
                raise ValueError("Mesh family appears in multiple splits")
            directory = resolve_inside(self.root, row["path"])
            manifest = read_manifest(resolve_inside(directory, row["manifest"]))
            if manifest_digest(directory, manifest) != row["payload_digest"]:
                raise ValueError("Corpus payload changed")
            self.manifests[row["id"]] = manifest

    def cases(self, split):
        """Yield each input graph and numerical answer in the selected group.

        split is train, validation, or test. Each yielded pair contains a
        dictionary of NumPy input arrays and a temperature-change array with
        one value per point. Validate the heat columns before yielding them.
        """
        for row in self.index["trajectories"]:
            if row["split"] != split:
                continue
            directory = resolve_inside(self.root, row["path"])
            for case in self.manifests[row["id"]]["cases"]:
                graph = {
                    name: read_tensor(directory, case["tensors"][name])
                    for name in ["node_features", "edge_index", "edge_features", "global_features"]
                }
                target = read_tensor(directory, case["outputs"]["node"]["delta_u"])
                validate_case(graph, target)
                yield graph, target

    def split_digest(self, split):
        """Return a text fingerprint of the selected group's recorded contents.

        split names a data group. The fingerprint covers trajectory names,
        mesh identifiers, and saved recording fingerprints, not absolute paths.
        It lets normalization/evaluation recognize the same training data.
        """
        rows = [
            {key: row[key] for key in ["id", "mesh_id", "payload_digest"]}
            for row in self.index["trajectories"]
            if row["split"] == split
        ]
        if not rows:
            raise ValueError(f"Empty {split} split")
        return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
