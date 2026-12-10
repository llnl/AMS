# Copyright 2026 Lawrence Livermore National Security, LLC and other
# AMSLib Project Developers
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Broker-independent AMS v2 wire codec. All wire values are little-endian."""

import struct
import sys

import numpy as np

HEADER = struct.Struct("<BBHQQIHH")
TENSOR = struct.Struct("<BQQ")
DTYPES = {1: np.dtype("<f4"), 2: np.dtype("<f8")}


def _layout(shape, itemsize):
    if not shape:
        raise ValueError("RMQ scalar tensors are unsupported")
    strides = []
    elements = 1
    for extent in reversed(shape):
        if not 0 <= extent <= sys.maxsize:
            raise ValueError("RMQ tensor dimension exceeds host limits")
        strides.append(elements)
        # Check for multiplication overflow before computing
        if extent > 0 and elements > sys.maxsize // extent:
            raise ValueError("RMQ tensor size exceeds host limits")
        elements *= extent
        if elements > sys.maxsize // itemsize:
            raise ValueError("RMQ tensor size exceeds host limits")
    return tuple(reversed(strides)), elements * itemsize


def _dtype_code(dtype):
    if dtype.kind != "f" or dtype.itemsize not in (4, 8):
        raise ValueError("RMQ supports only float32 and float64 tensors")
    return 1 if dtype.itemsize == 4 else 2


def _validate_bundle(tensors):
    if not 1 <= len(tensors) <= 65535:
        raise ValueError("RMQ requires 1..65535 tensors per side")
    first = tensors[0]
    for tensor in tensors:
        if not isinstance(tensor, np.ndarray):
            raise TypeError("RMQ tensors must be NumPy arrays")
        if _dtype_code(tensor.dtype) != _dtype_code(first.dtype):
            raise ValueError("RMQ requires homogeneous dtype within each side")
        _layout(tensor.shape, tensor.dtype.itemsize)
        if not tensor.flags.c_contiguous:
            raise ValueError("RMQ requires contiguous tensors")
        if tensor.ndim != first.ndim or tensor.shape[:-1] != first.shape[:-1]:
            raise ValueError("RMQ tensor shapes cannot concatenate on the last axis")


def parse_header(body):
    """Validate the first frame's header against the available buffer length."""
    if len(body) < HEADER.size:
        raise ValueError("Truncated RMQ header")
    version, hsize, reserved, rank, size, domain_size, inputs, outputs = HEADER.unpack_from(body)
    if version != 2:
        raise ValueError(f"Unsupported RMQ version {version}; expected v2 (legacy formats are unsupported)")
    if hsize != HEADER.size or reserved != 0:
        raise ValueError("Invalid RMQ header size or reserved field")
    if inputs == 0 or outputs == 0:
        raise ValueError("RMQ tensor lists must not be empty")
    if size < hsize + domain_size + (inputs + outputs) * (TENSOR.size + 16):
        raise ValueError("Inconsistent RMQ frame size")
    if size > len(body):
        raise ValueError("Truncated RMQ frame payload")
    return {
        "version": version,
        "header_size": hsize,
        "mpi_rank": rank,
        "frame_size": size,
        "domain_size": domain_size,
        "input_dim": inputs,
        "output_dim": outputs,
    }


def encode_message(domain, inputs, outputs, mpi_rank=0):
    """Encode one frame, preserving float32/float64 precision on each side."""
    inputs, outputs = tuple(inputs), tuple(outputs)
    _validate_bundle(inputs)
    _validate_bundle(outputs)
    if not isinstance(mpi_rank, int) or not 0 <= mpi_rank < 2**64:
        raise ValueError("RMQ MPI rank must fit uint64")
    domain_bytes = domain.encode("utf-8")
    if len(domain_bytes) >= 2**32:
        raise ValueError("RMQ domain length must fit uint32")
    size = HEADER.size + len(domain_bytes)
    for tensor in (*inputs, *outputs):
        size += TENSOR.size + 16 * tensor.ndim + tensor.nbytes
    # Practical limit: 512 MB for RabbitMQ compatibility (stricter than SIZE_MAX)
    MAX_FRAME_SIZE = 512 * 1024 * 1024  # 512 MB
    if size > MAX_FRAME_SIZE:
        raise ValueError(f"RMQ frame size ({size} bytes) exceeds practical limit ({MAX_FRAME_SIZE} bytes)")
    parts = [HEADER.pack(2, HEADER.size, 0, mpi_rank, size, len(domain_bytes), len(inputs), len(outputs)), domain_bytes]
    for tensor in (*inputs, *outputs):
        code = _dtype_code(tensor.dtype)
        strides, _ = _layout(tensor.shape, tensor.dtype.itemsize)
        parts.append(TENSOR.pack(code, tensor.ndim, tensor.nbytes))
        parts.append(struct.pack(f"<{tensor.ndim}Q", *tensor.shape))
        parts.append(struct.pack(f"<{tensor.ndim}Q", *strides))
        # Endian conversion only: never convert between scalar precisions.
        parts.append(tensor.astype(DTYPES[code], copy=False).tobytes(order="C"))
    return b"".join(parts)


def _parse_tensor(frame, offset):
    if len(frame) - offset < TENSOR.size:
        raise ValueError("Truncated RMQ tensor descriptor")
    code, ndim, nbytes = TENSOR.unpack_from(frame, offset)
    offset += TENSOR.size
    if code not in DTYPES:
        raise ValueError(f"Unsupported RMQ dtype code {code}")
    if ndim == 0:
        raise ValueError("RMQ scalar tensors are unsupported")
    if ndim > (len(frame) - offset) // 16:
        raise ValueError("Truncated RMQ tensor shape/stride arrays")
    shape = struct.unpack_from(f"<{ndim}Q", frame, offset)
    offset += 8 * ndim
    strides = struct.unpack_from(f"<{ndim}Q", frame, offset)
    offset += 8 * ndim
    canonical, expected_bytes = _layout(shape, DTYPES[code].itemsize)
    if nbytes != expected_bytes:
        raise ValueError("RMQ tensor payload length is inconsistent with shape and dtype")
    if any(stride > sys.maxsize for stride in strides) or (
        nbytes
        and any(
            extent > 1 and stride != expected
            for extent, stride, expected in zip(shape, strides, canonical, strict=True)
        )
    ):
        raise ValueError("RMQ tensor strides are not contiguous")
    if nbytes > len(frame) - offset:
        raise ValueError("Truncated RMQ tensor payload")
    tensor = np.frombuffer(frame[offset : offset + nbytes], dtype=DTYPES[code]).reshape(shape)
    return tensor, offset + nbytes


def _parse_frame(body):
    header = parse_header(body)
    frame = memoryview(body)[: header["frame_size"]]
    offset = HEADER.size + header["domain_size"]
    domain = bytes(frame[HEADER.size : offset]).decode("utf-8")
    bundles = []
    for count in (header["input_dim"], header["output_dim"]):
        tensors = []
        for _ in range(count):
            tensor, offset = _parse_tensor(frame, offset)
            tensors.append(tensor)
        _validate_bundle(tensors)
        bundles.append(tensors)
    if offset != len(frame):
        raise ValueError("RMQ frame contains trailing bytes")
    return header, domain, bundles


def _signature(bundles):
    # Preserve each tensor's feature dimensions and dtype across frames; row
    # counts may vary. This also prevents silently changing bundle boundaries.
    return tuple(tuple((tensor.dtype.str, tensor.shape[1:]) for tensor in side) for side in bundles)


class AMSMessage:
    """Decode v2 frames to the workflow's (domain, inputs, outputs) tuple.

    Tensors on each side concatenate along the last axis. Compatible frames
    concatenate along the first axis. No broker or pika import is required.
    """

    def __init__(self, body: bytes):
        self.body = body
        self.hsize = None
        self.mpi_rank = None
        self.domain_name_size = None
        self.domain_names = []
        self.input_dim = None
        self.output_dim = None
        self.input_dtype = None
        self.output_dtype = None

    def __repr__(self):
        return (
            f"AMSMessage(domain={self.domain_names}, mpi_rank={self.mpi_rank}, "
            f"input_dtype={self.input_dtype}, output_dtype={self.output_dtype})"
        )

    @staticmethod
    def header_format():
        return HEADER.format[1:]

    @staticmethod
    def endianness():
        return "<"

    def encode(self, num_elem, domain_name, input_dim, output_dim, dtype_byte=4, mpi_rank=0):
        """Generate a v2 debugging frame using the shared encoder."""
        if dtype_byte not in (4, 8):
            raise ValueError("RMQ supports only float32 (4 bytes) and float64 (8 bytes)")
        if num_elem < 0 or input_dim <= 0 or output_dim <= 0:
            raise ValueError("RMQ requires nonnegative rows and positive feature dimensions")
        dtype = np.dtype(f"<f{dtype_byte}")
        inputs = np.random.default_rng().random((num_elem, input_dim)).astype(dtype)
        outputs = np.random.default_rng().random((num_elem, output_dim)).astype(dtype)
        return encode_message(domain_name, [inputs], [outputs], mpi_rank)

    def decode(self):
        if not self.body:
            raise ValueError("Empty RMQ message")
        body = memoryview(self.body)
        inputs, outputs, domains = [], [], []
        first_header = None
        signature = None
        while body:
            header, domain, bundles = _parse_frame(body)
            current = (domain, header["mpi_rank"], _signature(bundles))
            if signature is not None and current != signature:
                raise ValueError("RMQ frames have incompatible domains, ranks, dtypes, or shapes")
            signature = current
            if first_header is None:
                first_header = header
            domains.append(domain)
            inputs.append(np.concatenate(bundles[0], axis=-1))
            outputs.append(np.concatenate(bundles[1], axis=-1))
            body = body[header["frame_size"] :]
        result = domains[0], np.concatenate(inputs, axis=0), np.concatenate(outputs, axis=0)
        self.hsize = first_header["header_size"]
        self.mpi_rank = first_header["mpi_rank"]
        self.domain_name_size = first_header["domain_size"]
        self.input_dim = first_header["input_dim"]
        self.output_dim = first_header["output_dim"]
        self.domain_names = domains
        self.input_dtype, self.output_dtype = result[1].dtype, result[2].dtype
        return result
