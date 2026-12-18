# Copyright 2026 Lawrence Livermore National Security, LLC and other
# AMSLib Project Developers
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Choose the processor that runs a model and place its input arrays there.

CPU means the main processor. CUDA names the GPU device interface used by
PyTorch; AMD ROCm installations also use that interface name. These helpers
move numbers, but do not train or evaluate a model themselves.
"""

import re

import torch


def resolve_device(value: str) -> torch.device:
    """Return the PyTorch processor selected by a user-facing name.

    Accept cpu, cuda, or cuda:N, where N selects a visible GPU starting at
    zero. Reject an invalid name or a requested GPU that is unavailable.
    The returned device object can be passed to model.to() or tensor.to().
    """
    if value == "cpu":
        return torch.device("cpu")
    if not re.fullmatch(r"cuda(?::\d+)?", value):
        raise ValueError("Device must be cpu, cuda, or cuda:N")
    if not torch.cuda.is_available():
        raise RuntimeError("Requested GPU is unavailable")
    index = 0 if ":" not in value else int(value.split(":")[1])
    if index >= torch.cuda.device_count():
        raise ValueError("Requested GPU is not visible")
    return torch.device("cuda", index)


def graph_to_device(graph, device):
    """Return a graph dictionary whose arrays are on ``device``.

    ``graph`` maps input names to PyTorch arrays. The result preserves
    those names and number types, including integer point connections.
    The input dictionary itself is not changed.
    """
    return {name: tensor.to(device) for name, tensor in graph.items()}
