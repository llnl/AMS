# Copyright 2026 Lawrence Livermore National Security, LLC and other
# AMSLib Project Developers
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Check campaign request syntax without generating meshes or running solvers.

These configuration-only tests can run on a login node. Numerical mesh and
workflow tests remain in the compute-node validation suite.
"""

import unittest

from mfem_tools import expand_mesh_specs


class CampaignTests(unittest.TestCase):
    """Check legacy requests, random products and explicit geometry/dimension syntax."""

    def test_expansion(self):
        """Keep request order, expand counts × seeds and retain file paths."""
        specifications = [4, {"kind": "structured", "geometry": "prism", "cells": 2},
                          {"kind": "random", "dimension": 3, "interior_points": [8, 16], "seeds": [11, 12]},
                          {"kind": "file", "path": "meshes/input.mesh"}]
        result = expand_mesh_specs(specifications)
        self.assertEqual(result[0], {"kind": "structured", "geometry": "triangle", "cells": [4, 4]})
        self.assertEqual(result[1]["cells"], [2, 2, 2])
        self.assertEqual([(item["interior_points"], item["seed"]) for item in result[2:6]], [(8, 11), (8, 12), (16, 11), (16, 12)])
        self.assertEqual(result[-1]["path"], "meshes/input.mesh")
        self.assertNotIn("seed", specifications[2])

    def test_invalid_specs(self):
        """Reject missing values, wrong axes, unknown keys and invalid seed lists."""
        cases = [[], [True], [1], [{"kind": "file"}], [{"kind": "unknown"}],
                 [{"kind": "structured", "geometry": "triangle", "cells": [2, 2, 2]}],
                 [{"kind": "structured", "geometry": "point", "cells": 2}],
                 [{"kind": "structured", "geometry": "triangle", "cells": 2, "typo": 1}],
                 [{"kind": "random", "dimension": 2, "interior_points": 8, "seeds": []}],
                 [{"kind": "random", "dimension": True, "interior_points": 8, "seeds": [1]}]]
        for specifications in cases:
            with self.subTest(specifications=specifications), self.assertRaises(ValueError):
                expand_mesh_specs(specifications)


if __name__ == "__main__":
    unittest.main()
