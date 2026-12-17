# Copyright 2026 Lawrence Livermore National Security, LLC and other
# AMSLib Project Developers
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Write readable JSON reports containing an example's training results.

The example chooses which settings, measurements, and physical labels to
include. This module writes their JSON representation without requiring
PyTorch or assigning meanings to those values.
"""

import json
from pathlib import Path


def write_json_report(output: Path, report: dict):
    """Write ``report`` as indented JSON with a final newline to ``output``.

    The destination directory must exist. An existing file is replaced;
    the calling example decides where a run may write. Reject nonfinite
    values or values JSON cannot represent before modifying the file.
    """
    contents = json.dumps(report, indent=2, allow_nan=False) + "\n"
    Path(output).write_text(contents)
