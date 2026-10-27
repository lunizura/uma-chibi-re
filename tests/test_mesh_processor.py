"""
test_mesh_processor.py - Unit test suite for 3D OBJ parsing and texture processing.
Tests geometry deduplication, UV flipping, fan-triangulation, relative indexing, and PNG encoding.
"""

import unittest
from pathlib import Path
import sys
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from uma_core.mesh_processor import MeshProcessor, MeshData


class TestMeshProcessor(unittest.TestCase):

    def test_parse_standard_triangle(self):
        obj_text = """
        v 0.0 0.0 0.0
        v 1.0 0.0 0.0
        v 0.0 1.0 0.0
        vt 0.0 0.0
        vt 1.0 0.0
        vt 0.0 1.0
        vn 0.0 0.0 1.0
        f 1/1/1 2/2/1 3/3/1
        """
        mesh = MeshProcessor.parse_obj_string(obj_text, name="Triangle")
        self.assertEqual(mesh.vertex_count, 3)
        self.assertEqual(mesh.triangle_count, 1)
        self.assertEqual(mesh.indices, [0, 1, 2])
        # Check UV V-axis inversion: (0.0, 0.0) -> (0.0, 1.0); (0.0, 1.0) -> (0.0, 0.0)
        self.assertAlmostEqual(mesh.uvs[0][1], 1.0)
        self.assertAlmostEqual(mesh.uvs[2][1], 0.0)

    def test_fan_triangulation_quad(self):
        obj_text = """
        v 0.0 0.0 0.0
        v 1.0 0.0 0.0
        v 1.0 1.0 0.0
        v 0.0 1.0 0.0
        f 1 2 3 4
        """
        mesh = MeshProcessor.parse_obj_string(obj_text, name="Quad")
        self.assertEqual(mesh.vertex_count, 4)
        self.assertEqual(mesh.triangle_count, 2)
        # Triangulated into (0, 1, 2) and (0, 2, 3)
        self.assertEqual(mesh.indices, [0, 1, 2, 0, 2, 3])

    def test_relative_negative_indexing(self):
        obj_text = """
        v 0.0 0.0 0.0
        v 1.0 0.0 0.0
        v 0.5 1.0 0.0
        vt 0.1 0.2
        vt 0.3 0.4
        vt 0.5 0.6
        vn 0.0 1.0 0.0
        f -3/-3/-1 -2/-2/-1 -1/-1/-1
        """
        mesh = MeshProcessor.parse_obj_string(obj_text, name="Relative")
        self.assertEqual(mesh.vertex_count, 3)
        self.assertEqual(mesh.triangle_count, 1)
        self.assertEqual(mesh.positions[0], (0.0, 0.0, 0.0))
        self.assertEqual(mesh.positions[1], (1.0, 0.0, 0.0))
        self.assertEqual(mesh.positions[2], (0.5, 1.0, 0.0))

    def test_missing_uvs_and_normals(self):
        obj_text = """
        v 0.0 0.0 0.0
        v 1.0 0.0 0.0
        v 0.0 1.0 0.0
        f 1 2 3
        """
        mesh = MeshProcessor.parse_obj_string(obj_text, name="BareTriangle")
        self.assertEqual(mesh.vertex_count, 3)
        # Default normal is (0.0, 1.0, 0.0), default UV is (0.0, 0.0)
        self.assertEqual(mesh.normals[0], (0.0, 1.0, 0.0))
        self.assertEqual(mesh.uvs[0], (0.0, 0.0))

    def test_empty_and_comment_only(self):
        empty_mesh = MeshProcessor.parse_obj_string("", name="Empty")
        self.assertEqual(empty_mesh.vertex_count, 0)
        self.assertEqual(empty_mesh.triangle_count, 0)

        comment_mesh = MeshProcessor.parse_obj_string("# Just a comment\n# Another", name="Comment")
        self.assertEqual(comment_mesh.vertex_count, 0)

    def test_malformed_lines_and_degenerate_faces(self):
        obj_text = """
        v not_a_number 1.0 2.0
        v 1.0 2.0
        v 1.0 2.0 3.0
        f
        f 1
        f 1 1
        """
        mesh = MeshProcessor.parse_obj_string(obj_text, name="Malformed")
        # Only 1 valid vertex, degenerate faces ignored
        self.assertEqual(len(mesh.positions), 0)
        self.assertEqual(len(mesh.indices), 0)

    def test_vt_single_component_u(self):
        obj_text = """
        v 0.0 0.0 0.0
        v 1.0 0.0 0.0
        v 0.0 1.0 0.0
        vt 0.5
        vt 0.75
        vt 1.0
        f 1/1 2/2 3/3
        """
        mesh = MeshProcessor.parse_obj_string(obj_text, name="SingleU")
        self.assertEqual(mesh.vertex_count, 3)
        self.assertEqual(mesh.uvs[0], (0.5, 1.0))  # v defaults to 0.0 -> flipped to 1.0

    def test_degenerate_zero_area_triangle_filtered(self):
        obj_text = """
        v 0.0 0.0 0.0
        v 1.0 0.0 0.0
        v 0.0 1.0 0.0
        f 1 2 1
        """
        mesh = MeshProcessor.parse_obj_string(obj_text, name="DegenerateTri")
        # Vertices registered, but triangle index buffer omits degenerate triangle (1, 2, 1)
        self.assertEqual(len(mesh.indices), 0)

    def test_pil_image_to_png_bytes(self):
        img = Image.new("RGBA", (16, 16), color=(255, 0, 0, 255))
        png_data = MeshProcessor.pil_image_to_png_bytes(img)
        self.assertTrue(png_data.startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertGreater(len(png_data), 50)

    def test_pil_image_modes_and_none(self):
        # Grayscale "L" mode converts to RGBA cleanly
        gray = Image.new("L", (8, 8), color=128)
        gray_png = MeshProcessor.pil_image_to_png_bytes(gray)
        self.assertTrue(gray_png.startswith(b"\x89PNG\r\n\x1a\n"))

        # None image raises ValueError
        with self.assertRaises(ValueError):
            MeshProcessor.pil_image_to_png_bytes(None)


if __name__ == "__main__":
    unittest.main()
