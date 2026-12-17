# Copyright 2026 Lawrence Livermore National Security, LLC and other
# AMSLib Project Developers
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Shared model training, validation scheduling, reporting, and hardware selection.

settings checks run controls, loop adjusts weights, reporting writes JSON,
and device prepares calculations on CPU/GPU. Import the needed modules
explicitly; settings and reporting do not require PyTorch.
"""
