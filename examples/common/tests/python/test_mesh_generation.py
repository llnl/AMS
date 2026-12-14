# Copyright 2026 Lawrence Livermore National Security, LLC and other
# AMSLib Project Developers
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Compute-node checks for regular/random meshes, MFEM files and quality.

These tests create small meshes for all supported volume types and check
geometric coverage, identifiers, invalid inputs and deterministic generation.
They run without a heat solve or Python MFEM bindings. Use unittest discovery.
"""

import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np

from mfem_tools import (
    ElementBlock,
    MeshData,
    mesh_identity,
    mesh_quality,
    random_mesh,
    read_mesh,
    structured_mesh,
    write_mesh,
)


class MeshTests(unittest.TestCase):
    """Check mesh geometry, topology, storage, file round trips and reproducibility."""

    def test_all_geometries(self):
        """Cover all seven geometries, anisotropic grids, labels and MFEM round trips."""
        for geometry, counts in (("segment", [3]), ("triangle", [2, 3]), ("quadrilateral", [2, 3]),
                                 ("tetrahedron", [2, 1, 2]), ("hexahedron", [2, 1, 2]),
                                 ("prism", [2, 1, 2]), ("pyramid", [2, 1, 2])):
            with self.subTest(geometry=geometry), tempfile.TemporaryDirectory() as directory:
                mesh = structured_mesh(geometry, counts)
                report = mesh_quality(mesh)
                self.assertAlmostEqual(report["total_measure"], 1.0)
                self.assertGreater(report["min_measure"], 0)
                self.assertEqual(set(np.concatenate([block.attributes for block in mesh.boundary])), set(range(1, 2 * len(counts) + 1)))
                mesh.elements.attributes[:] = 3
                path = Path(directory) / "mesh.mesh"
                write_mesh(path, mesh)
                loaded = read_mesh(path)
                self.assertEqual(mesh_identity(mesh), mesh_identity(loaded))
                np.testing.assert_array_equal(mesh.coordinates, loaded.coordinates)
                np.testing.assert_array_equal(mesh.elements.connectivity, loaded.elements.connectivity)
                np.testing.assert_array_equal(mesh.elements.attributes, loaded.elements.attributes)
                if geometry == "prism":
                    self.assertEqual({block.geometry for block in mesh.boundary}, {"triangle", "quadrilateral"})

    def test_cartesian_bytes(self):
        """Preserve the original 2-cell triangle grid and interleaved boundary records."""
        mesh = structured_mesh("triangle", 2)
        expected = ("MFEM mesh v1.0\n\ndimension\n2\n\nelements\n8\n"
                    "1 2 0 1 4\n1 2 0 4 3\n1 2 1 2 5\n1 2 1 5 4\n"
                    "1 2 3 4 7\n1 2 3 7 6\n1 2 4 5 8\n1 2 4 8 7\n"
                    "\nboundary\n8\n1 1 0 1\n2 1 2 5\n3 1 7 6\n4 1 3 0\n"
                    "1 1 1 2\n2 1 5 8\n3 1 8 7\n4 1 6 3\n"
                    "\nvertices\n9\n2\n0 0\n0.5 0\n1 0\n0 0.5\n0.5 0.5\n1 0.5\n0 1\n0.5 1\n1 1\n")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "grid.mesh"
            write_mesh(path, mesh)
            self.assertEqual(path.read_text(), expected)

    def test_array_ownership(self):
        """Retain existing float64/int64 arrays and reject fractional vertex indices."""
        source = structured_mesh("triangle", 2)
        elements = ElementBlock("triangle", source.elements.connectivity, source.elements.attributes)
        mesh = MeshData(source.coordinates, elements, source.boundary)
        self.assertIs(mesh.coordinates, source.coordinates)
        self.assertIs(elements.connectivity, source.elements.connectivity)
        self.assertIs(elements.attributes, source.elements.attributes)
        with self.assertRaises(ValueError):
            ElementBlock("triangle", np.asarray([[0.1, 1, 2]]), np.asarray([1]))

    def test_canonical_identity(self):
        """Ignore renumbering/order/metadata while retaining coordinates, labels and edges."""
        for geometry in ("triangle", "quadrilateral", "hexahedron", "prism", "pyramid"):
            original = structured_mesh(geometry, 2)
            changed = copy.deepcopy(original)
            permutation = np.arange(len(original.coordinates))[::-1]
            ranks = np.empty(len(permutation), dtype=np.int64)
            ranks[permutation] = np.arange(len(permutation))
            changed.coordinates = changed.coordinates[permutation]
            for block in [changed.elements, *changed.boundary]:
                block.connectivity = ranks[block.connectivity[::-1]]
                block.attributes = block.attributes[::-1]
            changed.boundary.reverse()
            changed.metadata = {"seed": 1000}
            self.assertEqual(mesh_identity(original), mesh_identity(changed))
            changed.elements.attributes[0] += 1
            self.assertNotEqual(mesh_identity(original), mesh_identity(changed))
        original = structured_mesh("quadrilateral", 2)
        changed = copy.deepcopy(original)
        changed.elements.connectivity = np.roll(changed.elements.connectivity, 1, axis=1)
        self.assertEqual(mesh_identity(original), mesh_identity(changed))
        changed.elements.connectivity[0, [1, 2]] = changed.elements.connectivity[0, [2, 1]]
        self.assertNotEqual(mesh_identity(original), mesh_identity(changed))
        changed = copy.deepcopy(original)
        changed.coordinates[4, 0] += 0.01
        self.assertNotEqual(mesh_identity(original), mesh_identity(changed))
        changed = copy.deepcopy(original)
        changed.boundary[0].attributes[0] += 1
        self.assertNotEqual(mesh_identity(original), mesh_identity(changed))

    def test_simplex_metric_definitions(self):
        """Check angles, radius ratios and measures against regular simplex geometry."""
        triangle_points = np.asarray([[0, 0], [1, 0], [0.5, np.sqrt(3) / 2]])
        tetrahedron_points = np.asarray([[0, 0, 0], [1, 0, 0], [0.5, np.sqrt(3) / 2, 0],
                                        [0.5, np.sqrt(3) / 6, np.sqrt(2 / 3)]])
        cases = [
            ("triangle", triangle_points, "segment", [[0, 1], [1, 2], [2, 0]], 60, np.sqrt(3) / 4),
            ("tetrahedron", tetrahedron_points, "triangle", [[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]],
             np.degrees(np.arccos(1 / 3)), np.sqrt(2) / 12),
        ]
        for geometry, coordinates, boundary_geometry, faces, angle, measure in cases:
            elements = ElementBlock(geometry, np.asarray([np.arange(len(coordinates))]), np.asarray([1]))
            boundary = ElementBlock(boundary_geometry, np.asarray(faces), np.ones(len(faces), dtype=np.int64))
            report = mesh_quality(MeshData(coordinates, elements, [boundary]))
            with self.subTest(geometry=geometry):
                self.assertAlmostEqual(report["min_angle_degrees"], angle)
                self.assertAlmostEqual(report["max_radius_ratio"], 1.0)
                self.assertAlmostEqual(report["max_edge_ratio"], 1.0)
                self.assertAlmostEqual(report["total_measure"], measure)

    def test_reference_vertex_symmetries(self):
        """Keep quad/hex/prism/pyramid identities for rotations, but distinguish changed edges."""
        permutations = {
            "quadrilateral": [1, 2, 3, 0],
            "hexahedron": [1, 2, 3, 0, 5, 6, 7, 4],
            "prism": [1, 2, 0, 4, 5, 3],
            "pyramid": [1, 2, 3, 0, 4],
        }
        for geometry, permutation in permutations.items():
            original = structured_mesh(geometry, 1)
            rotated = copy.deepcopy(original)
            rotated.elements.connectivity = rotated.elements.connectivity[:, permutation]
            self.assertEqual(mesh_identity(original), mesh_identity(rotated))
            self.assertAlmostEqual(mesh_quality(rotated)["total_measure"], 1.0)
        original = structured_mesh("hexahedron", 1)
        changed = copy.deepcopy(original)
        changed.elements.connectivity[0, [1, 2]] = changed.elements.connectivity[0, [2, 1]]
        self.assertNotEqual(mesh_identity(original), mesh_identity(changed))

    def test_invalid_meshes(self):
        """Reject inversion, unused/repeated vertices, invalid labels and bad boundaries."""
        for failure in ("inversion", "unused", "index", "repeated", "boundary", "duplicate", "attribute", "degenerate"):
            mesh = copy.deepcopy(structured_mesh("triangle", 2))
            if failure == "inversion":
                mesh.elements.connectivity[0, [1, 2]] = mesh.elements.connectivity[0, [2, 1]]
            elif failure == "unused":
                mesh.coordinates = np.concatenate((mesh.coordinates, [[2, 2]]))
            elif failure == "index":
                mesh.elements.connectivity[0, 0] = len(mesh.coordinates)
            elif failure == "repeated":
                mesh.elements.connectivity[0, 0] = mesh.elements.connectivity[0, 1]
            elif failure == "boundary":
                mesh.boundary = []
            elif failure == "duplicate":
                mesh.elements.connectivity = np.concatenate((mesh.elements.connectivity, mesh.elements.connectivity[:1]))
                mesh.elements.attributes = np.ones(len(mesh.elements.connectivity), dtype=np.int64)
            elif failure == "attribute":
                mesh.elements.attributes[0] = 0
            else:
                mesh.coordinates[4] = mesh.coordinates[0]
            with self.subTest(failure=failure), self.assertRaises(ValueError):
                mesh_quality(mesh)
        with self.assertRaises(ValueError):
            mesh_quality(structured_mesh("quadrilateral", 2), limits={"min_angle_degrees": 10})
        with self.assertRaises(ValueError):
            mesh_quality(structured_mesh("triangle", 2), limits={"min_measure": 1})
        with self.assertRaises(ValueError):
            mesh_quality(structured_mesh("triangle", 2), limits={"max_edge_ratio": 1})

    def test_nonsimplex_and_manifold_rejections(self):
        """Reject bow-tie quads, inverted volumes, warped faces and nonmanifold edges."""
        quad = structured_mesh("quadrilateral", 1)
        quad.elements.connectivity[0, [1, 2]] = quad.elements.connectivity[0, [2, 1]]
        with self.assertRaises(ValueError):
            mesh_quality(quad)
        for geometry in ("tetrahedron", "hexahedron", "prism", "pyramid"):
            mesh = structured_mesh(geometry, 1)
            mesh.coordinates[:, 0] *= -1
            with self.subTest(geometry=geometry), self.assertRaises(ValueError):
                mesh_quality(mesh)
        warped = structured_mesh("hexahedron", 1)
        warped.coordinates[7, 2] += 0.1
        with self.assertRaisesRegex(ValueError, "planar"):
            mesh_quality(warped)
        coordinates = np.asarray([[0, 0], [1, 0], [0, 1], [1, 1], [0.5, -1]])
        elements = ElementBlock("triangle", np.asarray([[0, 1, 2], [1, 0, 4], [0, 1, 3]]), np.ones(3, dtype=np.int64))
        with self.assertRaisesRegex(ValueError, "Nonmanifold"):
            mesh_quality(MeshData(coordinates, elements, []))

    def test_reader_rejections(self):
        """Report unsupported curved/mixed files, incomplete sections and bad dimensions."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "mesh.mesh"
            write_mesh(path, structured_mesh("quadrilateral", 1))
            original = path.read_text()
            for text in (original + "nodes\n", original.replace("dimension\n2", "dimension\n3"),
                         original[:-8], original.replace("elements\n1\n1 3 0 1 3 2", "elements\n2\n1 3 0 1 3 2\n1 2 0 1 3")):
                path.write_text(text)
                with self.assertRaises(ValueError):
                    read_mesh(path)

    def test_random_meshes(self):
        """Check seeds, exact point counts, full coverage and both sampling modes in 1D/2D/3D."""
        for dimension in (1, 2, 3):
            for sampling in ("poisson_disk", "uniform"):
                with self.subTest(dimension=dimension, sampling=sampling):
                    mesh = random_mesh(dimension, 16, 11, sampling=sampling)
                    repeat = random_mesh(dimension, 16, 11, sampling=sampling)
                    other = random_mesh(dimension, 16, 12, sampling=sampling)
                    self.assertEqual(mesh_identity(mesh), mesh_identity(repeat))
                    self.assertNotEqual(mesh_identity(mesh), mesh_identity(other))
                    self.assertEqual(mesh.metadata, repeat.metadata)
                    interior = np.all((mesh.coordinates > 0) & (mesh.coordinates < 1), axis=1)
                    self.assertEqual(int(interior.sum()), 16)
                    interior_vertices = np.flatnonzero(interior)
                    clearance = 0.05 * mesh.metadata["spacing"]
                    self.assertTrue(np.all(mesh.coordinates[interior] >= clearance))
                    self.assertTrue(np.all(mesh.coordinates[interior] <= 1 - clearance))
                    if sampling == "poisson_disk":
                        distances = np.linalg.norm(mesh.coordinates[interior, None, :] - mesh.coordinates[None, :, :], axis=2)
                        distances[np.arange(16), interior_vertices] = np.inf
                        self.assertGreaterEqual(float(distances.min()), 0.6 * mesh.metadata["spacing"] - 1e-12)
                    self.assertAlmostEqual(mesh_quality(mesh)["total_measure"], 1.0)
                    self.assertLess(mesh.metadata["candidate_count"], 16001)
                    with tempfile.TemporaryDirectory() as directory:
                        path = Path(directory) / "random.mesh"
                        write_mesh(path, mesh)
                        self.assertEqual(mesh_identity(mesh), mesh_identity(read_mesh(path)))

    def test_random_exhaustion(self):
        """Fail bounded retries rather than changing point counts or relaxing quality."""
        with self.assertRaisesRegex(ValueError, "failed after 2 attempts"):
            random_mesh(2, 8, 1, separation_factor=100, max_attempts=2, max_candidates_per_point=1)
        with self.assertRaisesRegex(ValueError, "min_measure"):
            random_mesh(2, 8, 1, max_attempts=1, quality_limits={"min_measure": 10})


if __name__ == "__main__":
    unittest.main()
