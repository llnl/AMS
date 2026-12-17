# Copyright 2026 Lawrence Livermore National Security, LLC and other
# AMSLib Project Developers
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Summarize columns of recorded numbers by their average and spread.

A model can receive position, temperature, and other quantities whose
numerical ranges differ. These summaries describe the typical values in
each column. The consuming example chooses which data to summarize and
which columns to rescale before prediction.
"""

import numpy as np


class RunningStatistics:
    """Collect averages and spreads as successive groups of rows arrive.

    Each row has the same number of columns. You can supply several groups
    with update(), then obtain one summary covering them all with result().
    """

    def __init__(self, dimensions: int):
        """Start an empty summary for ``dimensions`` columns of numbers."""
        self.count = 0
        self.mean = np.zeros(dimensions, dtype=np.float64)
        self.m2 = np.zeros(dimensions, dtype=np.float64)

    def update(self, values):
        """Include these rows in the running summary.

        ``values`` is one row or a table with the configured column count.
        This updates the counts and statistics and returns no value.
        """
        values = np.asarray(values, dtype=np.float64).reshape(-1, len(self.mean))
        count = len(values)
        if not count:
            return
        mean = values.mean(axis=0)
        delta = mean - self.mean
        total = self.count + count
        self.m2 += ((values - mean) ** 2).sum(axis=0) + delta**2 * self.count * count / total
        self.mean += delta * count / total
        self.count = total

    def result(self, normalize_mask=None) -> dict:
        """Return each column's average, spread, and rescaling flag.

        The dictionary contains mean, std, and normalize_mask lists.
        Standard deviation (std) measures how far values typically lie from
        their average. A constant column uses scale 1. Flags set to False
        also use scale 1; callers keep those columns unchanged. Reject an
        empty collection. Calling result() does not reset the collection.
        """
        if not self.count:
            raise ValueError("Cannot normalize an empty selection")
        raw_std = np.sqrt(np.maximum(self.m2 / self.count, 0.0))
        std = np.where(raw_std < 1e-8, 1.0, raw_std)
        mask = np.ones(len(self.mean), dtype=bool) if normalize_mask is None else np.asarray(normalize_mask)
        std = np.where(mask, std, 1.0)
        return {"mean": self.mean.tolist(), "std": std.tolist(), "normalize_mask": mask.tolist()}
