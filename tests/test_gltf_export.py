"""
Unit test for glTF 2.0 binary (.glb) export.
Validates magic header, chunk sizes, and geometry buffer layouts.
"""

import json
import struct
import tempfile
import unittest
from pathlib import Path

from uma_core.gltf_exporter import GLTFBuilder


class TestGLTFExport(unittest.TestCase):

    def test_minimal_mesh_glb(self):
        builder = GLTFBuilder("Test_Chibi")

        # Create a simple 3D triangle
        positions = [
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (0.5, 1.0, 0.0),
        ]
        normals = [
            (0.0, 0.0, 1.0),
            (0.0, 0.0, 1.0),
            (0.0, 0.0, 1.0),
        ]
        uvs = [
            (0.0, 0.0),
            (1.0, 0.0),
            (0.5, 1.0),
        ]
        colors = [
            (1.0, 1.0, 1.0, 1.0),
            (1.0, 0.0, 0.0, 1.0),
            (0.0, 1.0, 0.0, 1.0),
        ]
        indices = [0, 1, 2]

        builder.add_mesh(
            positions=positions,
            indices=indices,
            normals=normals,
            uvs=uvs,
            colors=colors,
            name="TestTriangle",
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_file = Path(tmp_dir) / "test.glb"
            builder.export_glb(out_file)

            self.assertTrue(out_file.exists())
            file_bytes = out_file.read_bytes()

            # 1. Verify 12-byte glTF Header
            self.assertGreaterEqual(len(file_bytes), 20)
            magic, version, total_size = struct.unpack_from("<4sII", file_bytes, 0)
            self.assertEqual(magic, b"glTF")
            self.assertEqual(version, 2)
            self.assertEqual(total_size, len(file_bytes))

            # 2. Verify JSON chunk
            json_len, json_type = struct.unpack_from("<II", file_bytes, 12)
            self.assertEqual(json_type, 0x4E4F534A)  # 'JSON'
            json_data = file_bytes[20:20 + json_len]
            self.assertIn(b"TestTriangle", json_data)

            # 3. Verify BIN chunk
            bin_offset = 20 + json_len
            bin_len, bin_type = struct.unpack_from("<II", file_bytes, bin_offset)
            # 4. Verify buffer length matches binary chunk length exactly
            gltf_json = json.loads(json_data.decode("utf-8"))
            self.assertEqual(gltf_json["buffers"][0]["byteLength"], bin_len)

    def test_uint32_indices(self):
        builder = GLTFBuilder("Test_LargeIndex")
        positions = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)]
        indices = [0, 1, 70000]  # Exceeds 65535, requiring UNSIGNED_INT (5125)
        builder.add_mesh(positions=positions, indices=indices, name="BigMesh")

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_file = Path(tmp_dir) / "big.glb"
            builder.export_glb(out_file)
            file_bytes = out_file.read_bytes()
            json_len, _ = struct.unpack_from("<II", file_bytes, 12)
            gltf_json = json.loads(file_bytes[20:20 + json_len].decode("utf-8"))

            idx_accessor = gltf_json["accessors"][-1]
            self.assertEqual(idx_accessor["componentType"], 5125)  # UNSIGNED_INT

    def test_alpha_mode_and_material(self):
        builder = GLTFBuilder("Test_Material")
        # Dummy 1x1 PNG bytes
        png_1x1 = (
            b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
            b"\x08\x06\x00\x00\x00\x1f\x15c4\x00\x00\x00\rIDATx\x9cc`\x00\x00\x00"
            b"\x02\x00\x01H\xaf\xa4q\x00\x00\x00\x00IEND\xaeB`\x82"
        )
        mat_idx = builder.add_texture_png(png_1x1, name="EyeTex", alpha_mode="BLEND")
        self.assertEqual(mat_idx, 0)
        self.assertEqual(builder.materials[0]["alphaMode"], "BLEND")

    def test_mesh_offset(self):
        builder = GLTFBuilder("Test_Offset")
        positions = [(1.0, 2.0, 3.0)]
        indices = [0]
        offset = (10.0, 20.0, 30.0)
        builder.add_mesh(positions=positions, indices=indices, offset=offset, name="OffsetMesh")

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_file = Path(tmp_dir) / "offset.glb"
            builder.export_glb(out_file)
            file_bytes = out_file.read_bytes()
            json_len, _ = struct.unpack_from("<II", file_bytes, 12)
            gltf_json = json.loads(file_bytes[20:20 + json_len].decode("utf-8"))

            pos_acc = gltf_json["accessors"][0]
            self.assertEqual(pos_acc["min"], [11.0, 22.0, 33.0])
            self.assertEqual(pos_acc["max"], [11.0, 22.0, 33.0])

    def test_empty_positions_mesh(self):
        builder = GLTFBuilder("Test_Empty")
        builder.add_mesh(positions=[], indices=[], name="EmptyMesh")
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_file = Path(tmp_dir) / "empty.glb"
            builder.export_glb(out_file)
            self.assertTrue(out_file.exists())
            file_bytes = out_file.read_bytes()
            json_len, _ = struct.unpack_from("<II", file_bytes, 12)
            # Ensure JSON decodes cleanly with no NaN or Infinity
            gltf_json = json.loads(file_bytes[20:20 + json_len].decode("utf-8"))
            self.assertEqual(gltf_json["accessors"][0]["count"], 0)
            # Ensure glTF 2.0 schema constraint: bufferView.byteLength >= 1 and buffer.byteLength >= 1
            for bv in gltf_json["bufferViews"]:
                self.assertGreaterEqual(bv["byteLength"], 1)
            self.assertGreaterEqual(gltf_json["buffers"][0]["byteLength"], 1)

    def test_vec3_vertex_colors(self):
        builder = GLTFBuilder("Test_Vec3Color")
        positions = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)]
        colors_vec3 = [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)]
        indices = [0, 1, 2]
        builder.add_mesh(positions=positions, indices=indices, colors=colors_vec3, name="Vec3ColorMesh")

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_file = Path(tmp_dir) / "vec3_color.glb"
            builder.export_glb(out_file)
            file_bytes = out_file.read_bytes()
            json_len, _ = struct.unpack_from("<II", file_bytes, 12)
            gltf_json = json.loads(file_bytes[20:20 + json_len].decode("utf-8"))
            color_acc_idx = gltf_json["meshes"][0]["primitives"][0]["attributes"]["COLOR_0"]
            self.assertEqual(gltf_json["accessors"][color_acc_idx]["type"], "VEC3")

    def test_non_indexed_mesh(self):
        builder = GLTFBuilder("Test_NonIndexed")
        positions = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)]
        builder.add_mesh(positions=positions, indices=None, name="NonIndexedMesh")

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_file = Path(tmp_dir) / "non_indexed.glb"
            builder.export_glb(out_file)
            file_bytes = out_file.read_bytes()
            json_len, _ = struct.unpack_from("<II", file_bytes, 12)
            gltf_json = json.loads(file_bytes[20:20 + json_len].decode("utf-8"))
            self.assertNotIn("indices", gltf_json["meshes"][0]["primitives"][0])


if __name__ == "__main__":
    unittest.main()
