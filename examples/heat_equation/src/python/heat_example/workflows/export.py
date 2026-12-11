# Copyright 2026 Lawrence Livermore National Security, LLC and other
# AMSLib Project Developers
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Convert the selected heat model into a prediction program for C++.

The heat-export command reads a training checkpoint and writes a
TorchScript .pt file. It includes the learned weights, prediction
calculation, and labels describing the heat inputs. Pass the result to
heat_equation --mode surrogate --model to run learned predictions.
"""

import argparse
from pathlib import Path

import torch
from heat_example.data.contract import FEATURE_CONTRACT
from heat_example.models.heat_mgn import build_checkpoint_model
from surrogate_export.torchscript import export_model
from surrogate_training.device import resolve_device


def main():
    """Read heat-export options and write a model file for AMS.

    --checkpoint selects the saved training model, --output names a new
    .pt file, and --device selects the processor used for C++ prediction.
    GPU exports use visible device zero.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    device = resolve_device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = build_checkpoint_model(checkpoint)
    export_model(model, args.output, device, {"heat_feature_contract": FEATURE_CONTRACT})


if __name__ == "__main__":
    main()
