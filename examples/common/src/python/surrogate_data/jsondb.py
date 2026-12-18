# Copyright 2026 Lawrence Livermore National Security, LLC and other
# AMSLib Project Developers
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Read the numerical examples recorded by AMS.

AMS can save input and output arrays together with a JSON file describing
them. This format is called JSONDB. A manifest is that JSON file; it lists
recorded cases and tells the reader where each array is stored, its shape,
and its number type. A tensor is simply an array of numbers.

These helpers return NumPy arrays. They do not load or run a learned model.
"""

import base64
import hashlib
import json
import math
from pathlib import Path

import numpy as np

DTYPES = {
    name: np.dtype(code) for name, code in {"float32": "<f4", "float64": "<f8", "int32": "<i4", "int64": "<i8"}.items()
}


def resolve_inside(root: Path, relative: str) -> Path:
    """Find a file named relative to a dataset directory.

    For root=/data/run and relative=step/node_features.bin, return the
    resolved path /data/run/step/node_features.bin. Reject paths that point
    outside root, including links that lead outside it.
    """
    root = Path(root).resolve()
    path = Path(relative)
    resolved = (root / path).resolve()
    if path.is_absolute() or not resolved.is_relative_to(root):
        raise ValueError(f"Path escapes dataset directory: {relative}")
    return resolved


def read_manifest(path: Path) -> dict:
    """Read the JSON list of recorded cases from ``path``.

    Return a dictionary containing the descriptions of the recorded
    input/output arrays. Check that it uses the supported JSONDB version
    and contains at least one case; array contents are read separately.
    """
    manifest = json.loads(Path(path).read_text())
    if manifest.get("format_version") != 1 or manifest.get("endianness") != "little":
        raise ValueError("Requires little-endian JSONDB format_version=1")
    if not isinstance(manifest.get("cases"), list) or not manifest["cases"]:
        raise ValueError("JSONDB must contain cases")
    return manifest


def read_tensor(root: Path, specification: dict) -> np.ndarray:
    """Read one recorded array and return its numerical values.

    ``root`` is the recording directory. ``specification`` is the array's
    manifest entry: its number type, shape, byte count, and either a file
    path or encoded data. For shape [3, 2], the result has three rows and
    two columns. Reject missing/incomplete data, invalid descriptions,
    nonfinite numbers, and arrays larger than 1 GiB.
    """
    shape = specification["shape"]
    if not isinstance(shape, list) or not shape or any(type(n) is not int or n < 0 for n in shape):
        raise ValueError("Invalid tensor shape")
    dtype = DTYPES[specification["dtype"]]
    size = math.prod(shape) * dtype.itemsize
    if type(specification["byte_size"]) is not int or size != specification["byte_size"] or size > 1024**3:
        raise ValueError("Invalid tensor byte size (maximum 1 GiB per tensor)")
    if specification.get("encoding") == "base64":
        payload = base64.b64decode(specification["data"], validate=True)
    elif "path" in specification and "encoding" not in specification:
        path = resolve_inside(root, specification["path"])
        if path.stat().st_size != size:
            raise ValueError("Tensor file size disagrees with descriptor")
        payload = path.read_bytes()
    else:
        raise ValueError("Unsupported tensor encoding")
    if len(payload) != size:
        raise ValueError("Incomplete tensor payload")
    array = np.frombuffer(payload, dtype=dtype).reshape(shape).copy()
    if np.issubdtype(dtype, np.floating) and not np.isfinite(array).all():
        raise ValueError("Nonfinite tensor data")
    return array


def manifest_digest(root: Path, manifest: dict) -> str:
    """Return an identifier for a recording's descriptions and numbers.

    Read all arrays described by ``manifest`` under ``root`` and combine
    their contents into a SHA256 checksum, a text fingerprint. This lets
    a caller recognize changed recording contents after files are moved.
    """
    digest = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode())
    for case in manifest["cases"]:
        specifications = dict(case["tensors"])
        for association, fields in case["outputs"].items():
            for name, specification in fields.items():
                specifications[f"{association}:{name}"] = specification
        for name, specification in sorted(specifications.items()):
            digest.update(name.encode())
            digest.update(read_tensor(root, specification).tobytes())
    return digest.hexdigest()
