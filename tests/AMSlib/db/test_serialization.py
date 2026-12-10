"""Three focused, broker-free serialization test groups, including the C++ codec."""

import argparse
import os
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from ams.serialization import HEADER, AMSMessage, encode_message, parse_header

RANK = 2**40 + 7
DOMAIN = "physics-μ"
CODEC = None
FIXTURES = None


def arrays(input_dtype, output_dtype):
    inputs = [
        np.array([[1, -2], [3.5, 0.125]], dtype=input_dtype),
        np.array([[1.0000000000000002], [9007199254740991.0]], dtype=input_dtype),
    ]
    outputs = [np.array([[1.0000000000000002, -2.0000000000000004], [9007199254740991.0, 1e-100]], dtype=output_dtype)]
    return inputs, outputs


def run_cpp(group):
    subprocess.run([CODEC, f"[{group}]"], env={**os.environ, "AMS_SERIALIZATION_FIXTURES": str(FIXTURES)}, check=True)


def frame_with_descriptors(descriptors, input_count=1, output_count=1):
    payload = DOMAIN.encode() + b"".join(descriptors)
    return HEADER.pack(2, 28, 0, RANK, 28 + len(payload), len(DOMAIN.encode()), input_count, output_count) + payload


def descriptor(code=1, shape=(1, 1), strides=(1, 1), payload=b"\0" * 4):
    return (
        struct.pack("<BQQ", code, len(shape), len(payload))
        + struct.pack(f"<{len(shape)}Q", *shape)
        + struct.pack(f"<{len(strides)}Q", *strides)
        + payload
    )


class Interop(unittest.TestCase):
    def test_cpp_python(self):
        cases = {"float32": ("f4", "f4"), "float64": ("f8", "f8"), "mixed_sides": ("f4", "f8")}
        for name, dtypes in cases.items():
            inputs, outputs = arrays(*dtypes)
            (FIXTURES / f"{name}.python").write_bytes(encode_message(DOMAIN, inputs, outputs, RANK))
        run_cpp("interop")
        for name, dtypes in cases.items():
            with self.subTest(case=name):
                inputs, outputs = arrays(*dtypes)
                cpp = (FIXTURES / f"{name}.cpp").read_bytes()
                self.assertEqual(cpp, (FIXTURES / f"{name}.python").read_bytes())
                msg = AMSMessage(cpp)
                domain, actual_inputs, actual_outputs = msg.decode()
                self.assertEqual((domain, msg.mpi_rank), (DOMAIN, RANK))
                for actual, expected in ((actual_inputs, inputs), (actual_outputs, outputs)):
                    self.assertEqual(actual.dtype, expected[0].dtype)
                    np.testing.assert_array_equal(actual, np.concatenate(expected, axis=-1))

    def test_shapes_empty_and_concatenated_frames(self):
        inputs, outputs = arrays("f8", "f4")
        frame = encode_message(DOMAIN, inputs, outputs, RANK)
        empty = encode_message(DOMAIN, [a[:0] for a in inputs], [a[:0] for a in outputs], RANK)
        msg = AMSMessage(frame + empty + frame)
        for _ in range(2):
            domain, actual, _ = msg.decode()
            self.assertEqual(domain, DOMAIN)
            np.testing.assert_array_equal(actual, np.tile(np.concatenate(inputs, axis=-1), (2, 1)))
            self.assertEqual(len(msg.domain_names), 3)
        _, actual, _ = AMSMessage(empty).decode()
        self.assertEqual(actual.shape, (0, 3))
        self.assertEqual(actual.dtype, np.dtype("f8"))
        graph = np.arange(24, dtype="f8").reshape(2, 3, 4)
        _, actual, _ = AMSMessage(encode_message(DOMAIN, [graph], [graph])).decode()
        np.testing.assert_array_equal(graph, actual)
        # A big-endian source must still emit identical little-endian bytes.
        self.assertEqual(frame, encode_message(DOMAIN, [a.astype(">f8") for a in inputs], outputs, RANK))
        debug = AMSMessage(b"").encode(3, DOMAIN, 2, 4, 8)
        _, actual, result = AMSMessage(debug).decode()
        self.assertEqual((actual.shape, result.shape, actual.dtype), ((3, 2), (3, 4), np.dtype("f8")))


class Dtypes(unittest.TestCase):
    def test_producer_and_reader(self):
        run_cpp("dtype")
        f32 = np.ones((1, 1), dtype="f4")
        f64 = f32.astype("f8")
        for dtype in ("i4", "i8", "u4", "f2", "c8", "bool", "O", "V0"):
            with self.subTest(dtype=dtype), self.assertRaisesRegex(ValueError, "float32 and float64"):
                encode_message(DOMAIN, [f32.astype(dtype)], [f32])
        for inputs, outputs in (([f32, f64], [f32]), ([f32], [f64, f32])):
            with self.assertRaisesRegex(ValueError, "homogeneous"):
                encode_message(DOMAIN, inputs, outputs)
        for code in (0, 3, 4, 8, 255):
            with self.subTest(code=code), self.assertRaisesRegex(ValueError, "dtype code"):
                AMSMessage(frame_with_descriptors([descriptor(code), descriptor()])).decode()
        for descriptors, ni, no in (
            ([descriptor(), descriptor(2, payload=b"\0" * 8), descriptor()], 2, 1),
            ([descriptor(), descriptor(), descriptor(2, payload=b"\0" * 8)], 1, 2),
        ):
            with self.assertRaisesRegex(ValueError, "homogeneous"):
                AMSMessage(frame_with_descriptors(descriptors, ni, no)).decode()


class Parser(unittest.TestCase):
    def test_failures(self):
        run_cpp("parser")
        inputs, outputs = arrays("f4", "f8")
        frame = encode_message(DOMAIN, inputs, outputs, RANK)
        for length in range(len(frame)):
            with self.subTest(length=length), self.assertRaises(ValueError):
                AMSMessage(frame[:length]).decode()
        for version in (0, 1, 3, 12, 16):
            with self.assertRaisesRegex(ValueError, "version"):
                AMSMessage(bytes([version]) + frame[1:]).decode()
        for offset, value in ((1, 27), (2, 1), (24, 0)):
            changed = bytearray(frame)
            changed[offset] = value
            with self.assertRaises(ValueError):
                AMSMessage(changed).decode()
        invalid_domain = bytearray(frame)
        invalid_domain[HEADER.size] = 0xFF
        with self.assertRaises(UnicodeDecodeError):
            AMSMessage(invalid_domain).decode()
        for invalid in (
            descriptor(shape=(), strides=()),
            descriptor(shape=(1, 2), strides=(2, 1)),
            descriptor(shape=(2, 2), strides=(1, 2), payload=b"\0" * 16),
            descriptor(shape=(2**63, 1)),
            struct.pack("<BQQ", 1, 2**64 - 1, 4) + b"\0" * 20,
        ):
            with self.assertRaises(ValueError):
                AMSMessage(frame_with_descriptors([invalid, descriptor()])).decode()
        with self.assertRaises(ValueError):
            AMSMessage(frame_with_descriptors([descriptor(), descriptor() + b"extra"])).decode()
        # Keep frame length internally consistent but truncate the final payload.
        truncated = bytearray(frame[:-1])
        struct.pack_into("<Q", truncated, 12, len(truncated))
        with self.assertRaisesRegex(ValueError, "Truncated RMQ tensor payload"):
            AMSMessage(truncated).decode()
        for domain, rank, data in (
            ("other", RANK, inputs),
            (DOMAIN, RANK + 1, inputs),
            (DOMAIN, RANK, [a.astype("f8") for a in inputs]),
            (DOMAIN, RANK, [np.ones((2, 4), dtype="f4")]),
        ):
            with self.assertRaisesRegex(ValueError, "incompatible"):
                AMSMessage(frame + encode_message(domain, data, outputs, rank)).decode()
        for bad in ([], [np.array(1.0)], [np.ones((2, 2), dtype="f4").T]):
            with self.assertRaises(ValueError):
                encode_message(DOMAIN, bad, outputs)
        for rank in (-1, 2**64):
            with self.assertRaisesRegex(ValueError, "rank"):
                encode_message(DOMAIN, inputs, outputs, rank)
        self.assertEqual(parse_header(frame)["frame_size"], len(frame))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--codec", required=True)
    parser.add_argument("--group", choices=("interop", "dtype", "parser"), required=True)
    parser.add_argument("--fixtures", type=Path)
    args = parser.parse_args()
    CODEC = args.codec
    with tempfile.TemporaryDirectory() as temporary:
        FIXTURES = args.fixtures or Path(temporary)
        FIXTURES.mkdir(parents=True, exist_ok=True)
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(
            {"interop": Interop, "dtype": Dtypes, "parser": Parser}[args.group]
        )
        raise SystemExit(not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful())
