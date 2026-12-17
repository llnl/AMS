# Copyright 2026 Lawrence Livermore National Security, LLC and other
# AMSLib Project Developers
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Compute-node checks of heat mesh preflight and relative file requests.

Use tiny meshes and a mocked solver launch to check that invalid campaigns
fail before physics starts or a corpus directory is created.
"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from heat_example.workflows.generate import _prepare_meshes, generate, main
from mfem_tools import mesh_identity, structured_mesh, write_mesh


class GenerateMeshTests(unittest.TestCase):
    """Check heat restrictions, duplicate detection and supplied mesh normalization."""

    @staticmethod
    def configuration(meshes):
        """Return a two-step heat configuration with the requested mesh groups."""
        return {"meshes": meshes, "steps": 2, "dt": 0.01, "conductivity": 1.0, "source": "none"}

    def test_invalid_configuration(self):
        """Reject invalid simulation settings before any numerical mesh work."""
        for name, value in (("steps", 0), ("steps", True), ("dt", -1), ("dt", float("inf")),
                            ("conductivity", 0), ("source", "unknown"), ("meshes", {"unknown": [2]})):
            config = self.configuration({"train": [2]})
            config[name] = value
            with self.subTest(setting=name, value=value), patch("heat_example.workflows.generate.structured_mesh") as create:
                with self.assertRaises(ValueError):
                    _prepare_meshes(config, Path.cwd())
                create.assert_not_called()

    def test_configuration_cli(self):
        """Use the config file's parent for relative mesh paths, without running physics."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "campaign.json"
            configuration = self.configuration({"train": [2]})
            path.write_text(json.dumps(configuration))
            arguments = ["heat-generate-data", "--heat-binary", "unused", "--output-dir", "unused-corpus", "--config", str(path)]
            with patch("sys.argv", arguments), patch("heat_example.workflows.generate.generate") as run:
                main()
            self.assertEqual(run.call_args.args[2], configuration)
            self.assertEqual(run.call_args.kwargs["mesh_base_dir"], path.resolve().parent)

    def test_preflight_precedes_output_and_solver(self):
        """Reject duplicates and unsupported physics meshes before launching any solve."""
        cases = [{"train": [2], "test": [2]},
                 {"train": [2], "test": [{"kind": "structured", "geometry": "segment", "cells": 3}]},
                 {"train": [2], "test": [{"kind": "structured", "geometry": "hexahedron", "cells": 1}]},
                 {"train": [2], "test": [{"kind": "file", "path": "missing.mesh"}]}]
        for meshes in cases:
            with tempfile.TemporaryDirectory() as directory, patch("heat_example.workflows.generate.subprocess.run") as run:
                output = Path(directory) / "corpus"
                with self.assertRaises((ValueError, FileNotFoundError)):
                    generate("unused", output, self.configuration(meshes), mesh_base_dir=directory)
                run.assert_not_called()
                self.assertFalse(output.exists())

    def test_file_paths_and_duplicate_identity(self):
        """Resolve files against the config directory and identify equivalent generated meshes."""
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            (base / "meshes").mkdir()
            original = structured_mesh("quadrilateral", 2)
            write_mesh(base / "meshes/input.mesh", original)
            requests = {"train": [{"kind": "file", "path": "meshes/input.mesh"}]}
            prepared = _prepare_meshes(self.configuration(requests), base)
            self.assertEqual(prepared[0][1]["mesh_id"], mesh_identity(original))
            normalized = base / "copy.mesh"
            write_mesh(normalized, prepared[0][0])
            self.assertEqual(normalized.read_text(), (base / "meshes/input.mesh").read_text())
            requests["test"] = [{"kind": "structured", "geometry": "quadrilateral", "cells": 2}]
            with self.assertRaisesRegex(ValueError, "same mesh"):
                _prepare_meshes(self.configuration(requests), base)

    def test_small_campaign(self):
        """Expand two random train meshes, one validation mesh and one quadrilateral test mesh."""
        config_path = Path(__file__).resolve().parents[2] / "configurations/irregular.json"
        prepared = _prepare_meshes(json.loads(config_path.read_text()), config_path.parent)
        self.assertEqual([row["split"] for _, row in prepared], ["train", "train", "validation", "test"])
        self.assertEqual(len({row["mesh_id"] for _, row in prepared}), 4)
        self.assertEqual(prepared[-1][0].elements.geometry, "quadrilateral")


if __name__ == "__main__":
    unittest.main()
