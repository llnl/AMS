# Copyright 2026 Lawrence Livermore National Security, LLC and other
# AMSLib Project Developers
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Save a learned prediction program that AMS can run from C++.

A Python model contains learned numbers and a prediction calculation.
Export writes both into a TorchScript .pt file, which C++ can load without
importing the original Python source. The saved program also describes
the number type and processor it expects, plus application labels.
"""

import os
import tempfile
from pathlib import Path
from typing import Dict

import torch
from torch import Tensor, nn


class AMSGraphModel(nn.Module):
    """Attach information AMS needs to an application's prediction model.

    The wrapper accepts the same input dictionary and returns the same
    named predictions as the wrapped model. get_ams_info() reports the
    saved program's number type, processor, and application labels.
    """

    ams_info: Dict[str, str]

    def __init__(self, model, device, metadata=None):
        """Wrap ``model`` and record its selected processor and extra labels.

        ``metadata`` is an optional dictionary of text labels supplied by the
        example, such as the name of the input format. AMS type/device labels
        are supplied here for float32 numbers on the selected processor.
        """
        super().__init__()
        self.model = model
        self.ams_info = dict(metadata or {})
        self.ams_info.update(ams_type="float32", ams_device=device.type)

    @torch.jit.export
    def get_ams_info(self) -> Dict[str, str]:
        """Return the text labels that describe this saved prediction program."""
        return self.ams_info

    def forward(self, graph: Dict[str, Tensor]) -> Dict[str, Tensor]:
        """Pass this input graph to the wrapped model and return its predictions.

        The input is a dictionary of numerical arrays. The output is a
        dictionary with application-chosen names such as node:delta_u.
        """
        return self.model(graph)


def export_model(model, output: Path, device, metadata: dict):
    """Write ``model`` to a new .pt file that AMS can load.

    ``output`` is the destination, ``device`` selects CPU or visible GPU
    zero, and ``metadata`` supplies application labels. Use a float32
    model, put it in prediction mode, save it, and check its labels after
    loading the file again. Reject an existing output file. The model is
    moved to the selected processor and left in prediction mode.
    """
    if device.type == "cuda" and device.index not in (None, 0):
        raise ValueError("AMS GPU exports require visible device zero")
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    model = model.eval().to(device=device, dtype=torch.float32)
    wrapper = AMSGraphModel(model, device, metadata)
    scripted = torch.jit.script(wrapper)
    descriptor, temporary = tempfile.mkstemp(dir=output.parent, suffix=".pt")
    os.close(descriptor)
    try:
        torch.jit.save(scripted, temporary)
        reloaded = torch.jit.load(temporary, map_location=device)
        if reloaded.get_ams_info() != wrapper.get_ams_info():
            raise ValueError("Serialized AMS metadata changed")
        os.replace(temporary, output)
    finally:
        Path(temporary).unlink(missing_ok=True)
