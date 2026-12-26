"""
Unit & integration tests for v1.2.0 skeletal rigging (m_BindPose + bone weights)
and Unity AnimationClip decoding + glTF 2.0 export.
"""

import json
import math
import shutil
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from uma_core.gltf_exporter import GLTFBuilder
from uma_core.meta_reader import AssetRecord
from uma_core.pipeline import ChibiPipeline
from uma_core.rig_extractor import (
    AnimationClipData,
    BoneNode,
    SkeletonData,
    SkinnedMeshData,
    build_bone_hash_map,
    decode_animation_clip_typetree,
    decompose_trs_mat4,
    euler_xyz_deg_to_quat_xyzw,
    eval_dense_curve,
    eval_streamed_curve,
    mat3_to_quat_xyzw,
    parse_streamed_clip,
    parse_unity_mesh_typetree,
    quat_xyzw_to_mat4,
    trs_mat4,
    unity_to_gltf_indices,
    unity_to_gltf_mat4,
    unity_to_gltf_pos,
    unity_to_gltf_rot,
    unity_to_gltf_uvs,
    verify_and_normalize_bindposes,
)


def _f32_to_u32(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(val)))[0]


def _mat4_to_unity_dict(mat: np.ndarray) -> dict:
    return {
        f"e{r}{c}": float(mat[r, c])
        for r in range(4)
        for c in range(4)
    }


def _read_glb_json_and_bin(path: Path):
    data = path.read_bytes()
    magic, ver, total_len = struct.unpack_from("<4sII", data, 0)
    assert magic == b"glTF" and ver == 2 and total_len == len(data)
    json_len, json_type = struct.unpack_from("<II", data, 12)
    assert json_type == 0x4E4F534A
    gltf = json.loads(data[20:20 + json_len].decode("utf-8"))
    bin_off = 20 + json_len
    bin_len, bin_type = struct.unpack_from("<II", data, bin_off)
    assert bin_type == 0x004E4942
    bin_blob = data[bin_off + 8:bin_off + 8 + bin_len]
    return gltf, bin_blob


class TestCoordinateConversionMath(unittest.TestCase):
    def test_unity_to_gltf_similarity_transform_exact(self):
        # Non-trivial rest & animated transforms in Unity LH Y-up
        rest_pos = (0.25, 0.50, -0.15)
        rest_rot = (0.1, 0.3, -0.2, 0.92736185)
        rest_scale = (1.0, 1.0, 1.0)
        w_rest_u = trs_mat4(rest_pos, rest_rot, rest_scale)
        ibm_u = np.linalg.inv(w_rest_u)

        anim_pos = (-0.1, 0.75, 0.4)
        anim_rot = (-0.25, 0.15, 0.4, 0.86890736)
        w_anim_u = trs_mat4(anim_pos, anim_rot, (1.0, 1.0, 1.0))

        # Convert to glTF RH Y-up
        w_rest_g = trs_mat4(unity_to_gltf_pos(rest_pos), unity_to_gltf_rot(rest_rot), rest_scale)
        ibm_g = unity_to_gltf_mat4(ibm_u)
        w_anim_g = trs_mat4(unity_to_gltf_pos(anim_pos), unity_to_gltf_rot(anim_rot), (1.0, 1.0, 1.0))

        # 1. Rest pose identity: W_gltf @ IBM_gltf == I
        np.testing.assert_allclose(w_rest_g @ ibm_g, np.eye(4), atol=1e-6)

        # 2. Skinned vertex equivalence: flip(W_anim_u @ IBM_u @ v_u) == W_anim_g @ IBM_g @ flip(v_u)
        v_u = np.array([0.3, 0.6, -0.2, 1.0])
        v_g = np.array([-0.3, 0.6, -0.2, 1.0])
        deformed_u = w_anim_u @ ibm_u @ v_u
        expected_g = np.array([-deformed_u[0], deformed_u[1], deformed_u[2], 1.0])
        actual_g = w_anim_g @ ibm_g @ v_g
        np.testing.assert_allclose(actual_g, expected_g, atol=1e-6)

    def test_zero_norm_quaternion_fallback(self):
        self.assertEqual(unity_to_gltf_rot((0.0, 0.0, 0.0, 0.0)), (0.0, 0.0, 0.0, 1.0))
        np.testing.assert_allclose(quat_xyzw_to_mat4((0.0, 0.0, 0.0, 0.0)), np.eye(4))

    def test_winding_and_uv_conversion(self):
        self.assertEqual(unity_to_gltf_indices(np.array([0, 1, 2, 3, 4, 5])), [0, 2, 1, 3, 5, 4])
        uvs = unity_to_gltf_uvs(np.array([[0.25, 0.2], [0.75, 0.8]], dtype=np.float32))
        self.assertAlmostEqual(uvs[0][0], 0.25, places=5)
        self.assertAlmostEqual(uvs[0][1], 0.8, places=5)
        self.assertAlmostEqual(uvs[1][1], 0.2, places=5)


class TestUnityMeshAndBindPoseParsing(unittest.TestCase):
    def _build_synthetic_mesh_typetree(self, align_streams: bool = True, transposed_bp: bool = False):
        # 3 vertices: stream 0 = pos(3f) + norm(3f) + uv(2f) = 32 bytes/vert;
        # stream 1 = weights(4f) + bone_indices(4u32) = 32 bytes/vert.
        vcount = 3
        s0 = bytearray()
        s1 = bytearray()
        for i in range(vcount):
            s0.extend(struct.pack("<fff", float(i), float(i) * 0.5, -0.1))
            s0.extend(struct.pack("<fff", 0.0, 0.0, 1.0))
            s0.extend(struct.pack("<ff", float(i) / 2.0, 0.25))
            s1.extend(struct.pack("<ffff", 0.75, 0.25, 0.0, 0.0))
            s1.extend(struct.pack("<IIII", 0, 1, 0, 0))

        # Test padding when stream 0 is not a multiple of 16 bytes (add 1-byte extra dummy if needed)
        raw = bytes(s0)
        if align_streams and len(raw) % 16 != 0:
            raw += b"\x00" * (16 - (len(raw) % 16))
        raw += bytes(s1)

        channels = [{"stream": 0, "offset": 0, "format": 0, "dimension": 0} for _ in range(14)]
        channels[0] = {"stream": 0, "offset": 0, "format": 0, "dimension": 3}   # Pos float32
        channels[1] = {"stream": 0, "offset": 12, "format": 0, "dimension": 3}  # Norm float32
        channels[4] = {"stream": 0, "offset": 24, "format": 0, "dimension": 2}  # UV float32
        channels[12] = {"stream": 1, "offset": 0, "format": 0, "dimension": 4}  # Weights float32
        channels[13] = {"stream": 1, "offset": 16, "format": 10, "dimension": 4}  # Indices uint32

        w0 = trs_mat4((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), (1.0, 1.0, 1.0))
        w1 = trs_mat4((0.0, 0.5, -0.02), (0.0, 0.0, 0.0, 1.0), (1.0, 1.0, 1.0))
        bp0 = np.linalg.inv(w0)
        bp1 = np.linalg.inv(w1)
        if transposed_bp:
            bp0, bp1 = bp0.T, bp1.T

        mt = {
            "m_Name": "SynthBody",
            "m_VertexData": {
                "m_VertexCount": vcount,
                "m_Channels": channels,
                "m_DataSize": raw,
            },
            "m_IndexBuffer": struct.pack("<HHH", 0, 1, 2),
            "m_IndexFormat": 0,
            "m_BindPose": [_mat4_to_unity_dict(bp0), _mat4_to_unity_dict(bp1)],
        }
        return mt, {"Root": w0, "Root/Neck": w1}

    def test_parse_skinned_mesh_and_bindpose_row_major(self):
        mt, wm = self._build_synthetic_mesh_typetree(transposed_bp=False)
        parsed = parse_unity_mesh_typetree(mt, "SynthBody")
        self.assertEqual(parsed.positions.shape, (3, 3))
        self.assertEqual(parsed.weights.shape, (3, 4))
        self.assertEqual(parsed.bone_indices.shape, (3, 4))
        np.testing.assert_allclose(parsed.weights[0], [0.75, 0.25, 0.0, 0.0], atol=1e-6)
        self.assertEqual(parsed.bone_indices[0].tolist(), [0, 1, 0, 0])

        bps, mode = verify_and_normalize_bindposes(["Root", "Root/Neck"], parsed.bindposes, wm)
        self.assertEqual(mode, "row_major")
        np.testing.assert_allclose(wm["Root/Neck"] @ bps[1], np.eye(4), atol=1e-6)

    def test_bindpose_transposed_auto_detection(self):
        mt, wm = self._build_synthetic_mesh_typetree(transposed_bp=True)
        parsed = parse_unity_mesh_typetree(mt, "SynthBody")
        bps, mode = verify_and_normalize_bindposes(["Root", "Root/Neck"], parsed.bindposes, wm)
        self.assertEqual(mode, "transposed")
        np.testing.assert_allclose(wm["Root/Neck"] @ bps[1], np.eye(4), atol=1e-6)

    def test_bindpose_validation_errors(self):
        mt, wm = self._build_synthetic_mesh_typetree()
        parsed = parse_unity_mesh_typetree(mt, "SynthBody")
        with self.assertRaises(ValueError):
            verify_and_normalize_bindposes(["Root"], parsed.bindposes, wm)
        with self.assertRaises(ValueError):
            verify_and_normalize_bindposes(["Root", "MissingBone"], parsed.bindposes, wm)
        corrupted = [np.eye(4), np.eye(4) * 5.0]
        with self.assertRaises(ValueError):
            verify_and_normalize_bindposes(["Root", "Root/Neck"], corrupted, wm)

    def test_empty_and_external_stream_edges(self):
        empty = parse_unity_mesh_typetree({"m_VertexData": {"m_VertexCount": 0, "m_Channels": [], "m_DataSize": b""}})
        self.assertEqual(len(empty.positions), 0)

        with self.assertRaises(ValueError):
            parse_unity_mesh_typetree({"m_VertexData": {"m_VertexCount": 3, "m_Channels": [], "m_DataSize": b""}})


class TestAnimationClipDecoder(unittest.TestCase):
    def test_streamed_dense_constant_combined_clip(self):
        bone_paths = ["Position/Hip", "Position/Hip/Head"]
        hmap = build_bone_hash_map(bone_paths)
        hip_hash = next(k for k, v in hmap.items() if v == "Position/Hip")
        head_hash = next(k for k, v in hmap.items() if v == "Position/Hip/Head")

        # 3 streamed channels for Hip position: x=0, y=0.25 + 0.5*t, z=0
        stream_words = [
            _f32_to_u32(0.0), 3,
            0, _f32_to_u32(0.0), _f32_to_u32(0.0), _f32_to_u32(0.0), _f32_to_u32(0.0),
            1, _f32_to_u32(0.0), _f32_to_u32(0.0), _f32_to_u32(0.5), _f32_to_u32(0.25),
            2, _f32_to_u32(0.0), _f32_to_u32(0.0), _f32_to_u32(0.0), _f32_to_u32(0.0),
        ]
        # 4 dense channels for Head rotation: slerp-like linear from identity to 90 deg Y
        q0 = [0.0, 0.0, 0.0, 1.0]
        q1 = [0.0, math.sin(math.pi / 4), 0.0, math.cos(math.pi / 4)]
        # 3 constant channels for Hip scale = (1, 1, 1)
        clip_tree = {
            "m_Name": "test_dance",
            "m_MuscleClip": {
                "m_StartTime": 0.0,
                "m_StopTime": 1.0,
                "m_Clip": {
                    "data": {
                        "m_StreamedClip": {"data": stream_words, "curveCount": 3},
                        "m_DenseClip": {
                            "m_FrameCount": 2,
                            "m_CurveCount": 4,
                            "m_SampleRate": 1.0,
                            "m_BeginTime": 0.0,
                            "m_SampleArray": q0 + q1,
                        },
                        "m_ConstantClip": {"data": [1.0, 1.0, 1.0]},
                    }
                },
            },
            "m_ClipBindingConstant": {
                "genericBindings": [
                    {"path": hip_hash, "attribute": 1},   # pos (3 -> streamed 0..2)
                    {"path": head_hash, "attribute": 2},  # rot (4 -> dense 0..3)
                    {"path": hip_hash, "attribute": 3},   # scale (3 -> const 0..2)
                ]
            },
        }

        clip = decode_animation_clip_typetree(clip_tree, hmap, fps=10, strict_hashes=True)
        self.assertEqual(clip.name, "test_dance")
        self.assertEqual(len(clip.times), 11)
        self.assertAlmostEqual(clip.tracks["Position/Hip"]["pos"][0][1], 0.25, places=5)
        self.assertAlmostEqual(clip.tracks["Position/Hip"]["pos"][-1][1], 0.75, places=5)
        self.assertEqual(clip.tracks["Position/Hip"]["scale"][0], (1.0, 1.0, 1.0))
        # Every quaternion normalized
        for q in clip.tracks["Position/Hip/Head"]["rot"]:
            self.assertAlmostEqual(math.sqrt(sum(c * c for c in q)), 1.0, places=5)

    def test_step_tangent_infinity_and_edge_cases(self):
        # Step tangent (c3=inf) should hold c0
        val = eval_streamed_curve([(0.0, float("inf"), 0.0, 0.0, 3.5)], 0.5)
        self.assertAlmostEqual(val, 3.5)
        self.assertEqual(eval_streamed_curve([], 0.5), 0.0)
        self.assertEqual(eval_dense_curve({"m_FrameCount": 0, "m_CurveCount": 0}, 0, 0.5), 0.0)
        self.assertEqual(parse_streamed_clip({"data": [], "curveCount": 0}), [])

        with self.assertRaises(ValueError):
            decode_animation_clip_typetree({}, {}, fps=0)

    def test_unmatched_bone_hash_lenient_vs_strict(self):
        clip_tree = {
            "m_Name": "partial_clip",
            "m_MuscleClip": {
                "m_StartTime": 0.0,
                "m_StopTime": 0.0,
                "m_Clip": {
                    "data": {
                        "m_StreamedClip": {"data": [], "curveCount": 0},
                        "m_DenseClip": {"m_FrameCount": 0, "m_CurveCount": 0, "m_SampleRate": 0.0, "m_BeginTime": 0.0, "m_SampleArray": []},
                        "m_ConstantClip": {"data": [1.0, 2.0, 3.0]},
                    }
                },
            },
            "m_ClipBindingConstant": {
                "genericBindings": [{"path": 0xDEADBEEF, "attribute": 1}]
            },
        }
        clip = decode_animation_clip_typetree(clip_tree, {}, fps=24, strict_hashes=False)
        self.assertEqual(clip.unmatched_bindings, 1)
        self.assertEqual(clip.tracks, {})
        self.assertEqual(clip.times, [0.0])

        with self.assertRaises(ValueError):
            decode_animation_clip_typetree(clip_tree, {}, fps=24, strict_hashes=True)

    def test_euler_and_non_transform_bindings_decoded_cleanly(self):
        hmap = build_bone_hash_map(["Position/Hip/Head"])
        head_hash = next(iter(hmap.keys()))
        clip_tree = {
            "m_Name": "euler_plus_blendshape",
            "m_MuscleClip": {
                "m_StartTime": 0.0,
                "m_StopTime": 0.5,
                "m_Clip": {
                    "data": {
                        "m_StreamedClip": {"data": [], "curveCount": 0},
                        "m_DenseClip": {
                            "m_FrameCount": 0,
                            "m_CurveCount": 0,
                            "m_SampleRate": 0.0,
                            "m_BeginTime": 0.0,
                            "m_SampleArray": [],
                        },
                        # 1 scalar blendshape weight + 3 Euler degrees (0, 90, 0)
                        "m_ConstantClip": {"data": [0.75, 0.0, 90.0, 0.0]},
                    }
                },
            },
            "m_ClipBindingConstant": {
                "genericBindings": [
                    {"path": 0x12345678, "attribute": 2, "typeID": 137},  # SMR non-Transform (1 ch)
                    {"path": head_hash, "attribute": 4, "typeID": 4},     # Transform Euler (3 ch)
                ]
            },
        }
        clip = decode_animation_clip_typetree(clip_tree, hmap, fps=10, strict_hashes=True)
        self.assertEqual(clip.unmatched_bindings, 0)
        self.assertIn("Position/Hip/Head", clip.tracks)
        q = clip.tracks["Position/Hip/Head"]["rot"][0]
        expected_q = euler_xyz_deg_to_quat_xyzw(0.0, 90.0, 0.0)
        np.testing.assert_allclose(q, expected_q, atol=1e-6)
        self.assertAlmostEqual(q[1], math.sin(math.pi / 4), places=6)
        self.assertAlmostEqual(q[3], math.cos(math.pi / 4), places=6)

    def test_bindpose_with_non_identity_smr_world(self):
        w_bone = trs_mat4((0.0, 0.55, -0.02), (0.0, 0.0, 0.0, 1.0), (1.0, 1.0, 1.0))
        w_smr = trs_mat4((0.0, 0.4964, -0.0237), (0.0, 0.0, 0.0, 1.0), (1.0, 1.0, 1.0))
        # Unity bindpose = inv(W_bone) @ W_smr
        bp = np.linalg.inv(w_bone) @ w_smr
        bps, mode = verify_and_normalize_bindposes(["Head"], [bp], {"Head": w_bone}, smr_world=w_smr)
        self.assertEqual(mode, "row_major")
        np.testing.assert_allclose(w_bone @ bps[0] @ np.linalg.inv(w_smr), np.eye(4), atol=1e-6)

        # Round-trip mat3_to_quat_xyzw & decompose_trs_mat4
        q_in = euler_xyz_deg_to_quat_xyzw(25.0, -40.0, 15.0)
        m_in = trs_mat4((0.12, -0.34, 0.56), q_in, (1.0, 1.0, 1.0))
        pos_out, q_out, scl_out = decompose_trs_mat4(m_in)
        np.testing.assert_allclose(pos_out, (0.12, -0.34, 0.56), atol=1e-6)
        np.testing.assert_allclose(scl_out, (1.0, 1.0, 1.0), atol=1e-6)
        np.testing.assert_allclose(quat_xyzw_to_mat4(q_out), quat_xyzw_to_mat4(q_in), atol=1e-6)
        np.testing.assert_allclose(
            quat_xyzw_to_mat4(mat3_to_quat_xyzw(m_in[:3, :3])),
            quat_xyzw_to_mat4(q_in),
            atol=1e-6,
        )


class TestRiggedGLTFExportAndPipeline(unittest.TestCase):
    def test_rigged_animated_glb_spec_compliance(self):
        # Build synthetic 3-bone skeleton + skinned body + rigid hair + dance clip
        w_root = trs_mat4((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), (1.0, 1.0, 1.0))
        w_neck = trs_mat4((0.0, 0.5, -0.02), (0.0, 0.0, 0.0, 1.0), (1.0, 1.0, 1.0))
        w_head = trs_mat4((0.0, 0.55, -0.02), (0.0, 0.0, 0.0, 1.0), (1.0, 1.0, 1.0))
        w_tail = trs_mat4((0.0, 0.30, -0.12), (0.0, 0.0, 0.0, 1.0), (1.0, 1.0, 1.0))

        bones = {
            "Position": BoneNode("Position", "Position", None, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), (1.0, 1.0, 1.0), w_root),
            "Position/Neck": BoneNode("Position/Neck", "Neck", "Position", (0.0, 0.5, -0.02), (0.0, 0.0, 0.0, 1.0), (1.0, 1.0, 1.0), w_neck),
            "Position/Neck/Head": BoneNode("Position/Neck/Head", "Head", "Position/Neck", (0.0, 0.05, 0.0), (0.0, 0.0, 0.0, 1.0), (1.0, 1.0, 1.0), w_head),
            "Position/Tail_Ctrl": BoneNode("Position/Tail_Ctrl", "Tail_Ctrl", "Position", (0.0, 0.30, -0.12), (0.0, 0.0, 0.0, 1.0), (1.0, 1.0, 1.0), w_tail),
        }
        skel = SkeletonData(
            bones=bones,
            root_paths=["Position"],
            smr_bone_paths=["Position", "Position/Neck"],
        )
        body_sm = SkinnedMeshData(
            name="BodyMesh",
            positions=np.array([[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [0.1, 0.5, 0.0]], dtype=np.float32),
            indices=np.array([0, 1, 2], dtype=np.int32),
            normals=np.array([[0.0, 0.0, 1.0]] * 3, dtype=np.float32),
            uvs=np.array([[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]], dtype=np.float32),
            weights=np.array([[1.0, 0.0, 0.0, 0.0], [0.5, 0.5, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]], dtype=np.float32),
            bone_indices=np.array([[0, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0]], dtype=np.int32),
            bindposes=[np.linalg.inv(w_root), np.linalg.inv(w_neck)],
            bone_paths=["Position", "Position/Neck"],
        )
        hair_obj = "v 0 0 0\nv 0.1 0 0\nv 0 0.1 0\nf 1 2 3\n"
        tail_obj = "v 0 0 0\nv 0 0.1 0\nv 0 0 -0.1\nf 1 2 3\n"
        clip = AnimationClipData(
            name="nod_loop",
            duration=0.5,
            fps=10,
            times=[0.0, 0.25, 0.5],
            tracks={
                "Position/Neck/Head": {
                    "rot": [
                        (0.0, 0.0, 0.0, 1.0),
                        (0.15, 0.0, 0.0, 0.988686),
                        (0.0, 0.0, 0.0, 1.0),
                    ]
                }
            },
        )

        pipeline = ChibiPipeline.__new__(ChibiPipeline)
        with tempfile.TemporaryDirectory() as tmp:
            out_glb = Path(tmp) / "synth_rigged.glb"
            pipeline.compile_rigged_glb(
                skeleton=skel,
                body_meshes=[body_sm],
                body_textures=[],
                output_path=out_glb,
                model_name="SynthRigged",
                hair_meshes=[("Hair", hair_obj)],
                tail_meshes=[("Tail", tail_obj)],
                clips=[clip],
            )
            gltf, _ = _read_glb_json_and_bin(out_glb)

            # 1. Scene roots must NOT include any node that is a child of another node
            all_children = set()
            for node in gltf["nodes"]:
                for ch in node.get("children", []):
                    all_children.add(ch)
            scene_roots = set(gltf["scenes"][0]["nodes"])
            self.assertEqual(scene_roots & all_children, set())

            # 2. Skinning attributes & inverseBindMatrices compliance
            self.assertEqual(len(gltf["skins"]), 1)
            skin = gltf["skins"][0]
            self.assertEqual(len(skin["joints"]), 2)
            ibm_acc = gltf["accessors"][skin["inverseBindMatrices"]]
            self.assertEqual(ibm_acc["type"], "MAT4")
            self.assertEqual(ibm_acc["count"], 2)
            # glTF 2.0 forbids bufferView.target on inverseBindMatrices
            self.assertNotIn("target", gltf["bufferViews"][ibm_acc["bufferView"]])

            body_prim = gltf["meshes"][0]["primitives"][0]
            self.assertIn("JOINTS_0", body_prim["attributes"])
            self.assertIn("WEIGHTS_0", body_prim["attributes"])
            self.assertEqual(gltf["accessors"][body_prim["attributes"]["JOINTS_0"]]["componentType"], 5123)

            # 3. Hair is parented to Head, Tail is parented to Tail_Ctrl
            node_by_name = {n["name"]: idx for idx, n in enumerate(gltf["nodes"])}
            head_children = gltf["nodes"][node_by_name["Head"]].get("children", [])
            self.assertIn(node_by_name["Hair_Hair"], head_children)
            tail_children = gltf["nodes"][node_by_name["Tail_Ctrl"]].get("children", [])
            self.assertIn(node_by_name["Tail_Tail"], tail_children)

            # 4. Animation clip present with valid min/max timestamps and no bufferView target
            self.assertEqual(len(gltf["animations"]), 1)
            anim = gltf["animations"][0]
            self.assertEqual(anim["name"], "nod_loop")
            self.assertEqual(anim["channels"][0]["target"]["node"], node_by_name["Head"])
            self.assertEqual(anim["channels"][0]["target"]["path"], "rotation")
            time_acc = gltf["accessors"][anim["samplers"][0]["input"]]
            self.assertEqual(time_acc["min"], [0.0])
            self.assertEqual(time_acc["max"], [0.5])
            self.assertNotIn("target", gltf["bufferViews"][time_acc["bufferView"]])

    def test_gltf_builder_skin_and_animation_validation_errors(self):
        b = GLTFBuilder("Errors")
        with self.assertRaises(ValueError):
            b.add_skin([], [])
        with self.assertRaises(ValueError):
            b.add_skin([0], [np.eye(4)])  # node 0 does not exist yet
        n0 = b.add_node("Root")
        with self.assertRaises(ValueError):
            b.add_animation("bad", [], [{"node": n0, "path": "translation", "values": []}])
        with self.assertRaises(ValueError):
            b.add_animation("bad", [0.0], [{"node": n0, "path": "invalid", "values": [(0, 0, 0)]}])
        with self.assertRaises(ValueError):
            b.add_animation("bad", [0.0, 1.0], [{"node": n0, "path": "translation", "values": [(0, 0, 0)]}])

    def test_resolve_animation_prefers_mini_over_shorter_full_size_path(self):
        class _FakeDB:
            def find_assets(self, pattern):
                return [
                    AssetRecord("3d", "3d/motion/event/body/type00/anm_eve_type00_dance01_loop", "a" * 32, 100, 1),
                    AssetRecord("3d", "3d/motion/mini/event/body/type00/anm_min_eve_type00_dance01_loop", "b" * 32, 100, 1),
                ]

        pipeline = ChibiPipeline.__new__(ChibiPipeline)
        pipeline.data_root = None
        chosen = pipeline.resolve_animation_record(_FakeDB(), "dance01_loop")
        self.assertEqual(
            chosen.name,
            "3d/motion/mini/event/body/type00/anm_min_eve_type00_dance01_loop",
        )
        # Explicit full non-mini path is still respected when requested verbatim
        explicit = pipeline.resolve_animation_record(
            _FakeDB(), "3d/motion/event/body/type00/anm_eve_type00_dance01_loop"
        )
        self.assertEqual(explicit.name, "3d/motion/event/body/type00/anm_eve_type00_dance01_loop")

    def test_rotated_head_and_tail_bones_keep_rigid_attachments_aligned_at_rest(self):
        # Head rotated 45 deg around X, Tail_Ctrl rotated 30 deg around Y in Unity rest pose
        q_head = euler_xyz_deg_to_quat_xyzw(45.0, 0.0, 0.0)
        q_tail = euler_xyz_deg_to_quat_xyzw(0.0, 30.0, 0.0)
        w_root = trs_mat4((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), (1.0, 1.0, 1.0))
        w_neck = trs_mat4((0.0, 0.5, -0.02), (0.0, 0.0, 0.0, 1.0), (1.0, 1.0, 1.0))
        w_head = w_neck @ trs_mat4((0.0, 0.05, 0.0), q_head, (1.0, 1.0, 1.0))
        w_tail = trs_mat4((0.0, 0.30, -0.12), q_tail, (1.0, 1.0, 1.0))

        bones = {
            "Position": BoneNode("Position", "Position", None, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), (1.0, 1.0, 1.0), w_root),
            "Position/Neck": BoneNode("Position/Neck", "Neck", "Position", (0.0, 0.5, -0.02), (0.0, 0.0, 0.0, 1.0), (1.0, 1.0, 1.0), w_neck),
            "Position/Neck/Head": BoneNode("Position/Neck/Head", "Head", "Position/Neck", (0.0, 0.05, 0.0), q_head, (1.0, 1.0, 1.0), w_head),
            "Position/Tail_Ctrl": BoneNode("Position/Tail_Ctrl", "Tail_Ctrl", "Position", (0.0, 0.30, -0.12), q_tail, (1.0, 1.0, 1.0), w_tail),
        }
        skel = SkeletonData(bones=bones, root_paths=["Position"], smr_bone_paths=["Position", "Position/Neck"])
        body_sm = SkinnedMeshData(
            name="BodyMesh",
            positions=np.array([[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [0.1, 0.5, 0.0]], dtype=np.float32),
            indices=np.array([0, 1, 2], dtype=np.int32),
            weights=np.array([[1.0, 0.0, 0.0, 0.0]] * 3, dtype=np.float32),
            bone_indices=np.array([[0, 0, 0, 0]] * 3, dtype=np.int32),
            bindposes=[np.linalg.inv(w_root), np.linalg.inv(w_neck)],
            bone_paths=["Position", "Position/Neck"],
        )
        tri_obj = "v 0 0 0\nv 0.1 0 0\nv 0 0.1 0\nf 1 2 3\n"
        pipeline = ChibiPipeline.__new__(ChibiPipeline)
        with tempfile.TemporaryDirectory() as tmp:
            out_glb = Path(tmp) / "rotated_attach.glb"
            pipeline.compile_rigged_glb(
                skeleton=skel,
                body_meshes=[body_sm],
                body_textures=[],
                output_path=out_glb,
                model_name="RotAttach",
                hair_meshes=[("Hair", tri_obj)],
                tail_meshes=[("Tail", tri_obj)],
            )
            gltf, _ = _read_glb_json_and_bin(out_glb)
            nodes = gltf["nodes"]
            parent = {}
            for i, n in enumerate(nodes):
                for ch in n.get("children", []):
                    parent[ch] = i

            def node_world(idx):
                n = nodes[idx]
                m = trs_mat4(
                    n.get("translation", [0.0, 0.0, 0.0]),
                    n.get("rotation", [0.0, 0.0, 0.0, 1.0]),
                    n.get("scale", [1.0, 1.0, 1.0]),
                )
                return node_world(parent[idx]) @ m if idx in parent else m

            by_name = {n["name"]: i for i, n in enumerate(nodes)}
            hair_w = node_world(by_name["Hair_Hair"])
            tail_w = node_world(by_name["Tail_Tail"])
            # Both Hair and Tail must sit with identity rotation at exact Neck / Tail_Ctrl world positions
            np.testing.assert_allclose(hair_w[:3, :3], np.eye(3), atol=1e-5)
            np.testing.assert_allclose(hair_w[:3, 3], unity_to_gltf_pos(w_neck[:3, 3]), atol=1e-5)
            np.testing.assert_allclose(tail_w[:3, :3], np.eye(3), atol=1e-5)
            np.testing.assert_allclose(tail_w[:3, 3], unity_to_gltf_pos(w_tail[:3, 3]), atol=1e-5)


class TestRiggedRealGameIntegration(unittest.TestCase):
    """End-to-end test on real local Umamusume game assets (skipped when game not installed)."""

    def test_real_rigged_and_animated_chibi_export(self):
        try:
            pipeline = ChibiPipeline()
            anims = pipeline.list_animations(filter_text="dance01_loop")
        except Exception as exc:
            self.skipTest(f"Skipping real-game rigged test (requires local game install): {exc}")
        if not anims:
            self.skipTest("No dance01_loop AnimationClip found in local meta DB")

        tmp_dir = Path(tempfile.mkdtemp(prefix="uma_rig_test_"))
        try:
            # Use short name 'dance01_loop' (matches README CLI) to verify mini clip resolution
            results = pipeline.extract_character(
                chara_id="1001_00",
                output_dir=tmp_dir,
                build_assembled=False,
                include_hair=True,
                include_body=True,
                include_face=True,
                include_tail=True,
                rigged=True,
                animations=["dance01_loop"],
                animation_fps=24,
            )

            self.assertIn("rigged", results)
            rig_path = results["rigged"]
            self.assertTrue(rig_path.exists())
            self.assertGreater(rig_path.stat().st_size, 50_000)

            gltf, _ = _read_glb_json_and_bin(rig_path)
            self.assertGreaterEqual(len(gltf.get("skins", [])), 1)
            self.assertGreaterEqual(len(gltf["skins"][0]["joints"]), 20)
            self.assertEqual(len(gltf.get("animations", [])), 1)
            # Must resolve chibi mini clip (not full-size character clip)
            self.assertIn("min", gltf["animations"][0]["name"].lower())
            self.assertGreaterEqual(len(gltf["animations"][0]["channels"]), 50)
            # No orphan prefab container roots (e.g., pfb_mbdy...) in scene roots
            root_names = [gltf["nodes"][i]["name"] for i in gltf["scenes"][0]["nodes"]]
            self.assertFalse(any(n.startswith("pfb_") for n in root_names), f"Orphan prefab root: {root_names}")
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def test_real_extract_rigged_bundle_works_on_hair_face_and_tail_prefabs(self):
        try:
            pipeline = ChibiPipeline()
            with pipeline.meta_db as db:
                hair_recs = [r for r in db.find_assets("%mini/head/mchr1005_00%pfb%hair%") if "cloth" not in r.name.lower()]
                face_recs = [r for r in db.find_assets("%mini/head/mchr0001_00/pfb%face0%") if "cloth" not in r.name.lower()]
                tail_recs = [r for r in db.find_assets("%mini/tail/mtail0001_00%pfb_mtail%") if "cloth" not in r.name.lower()]
        except Exception as exc:
            self.skipTest(f"Skipping real-game prefab rig test (requires local game install): {exc}")
        if not (hair_recs and face_recs and tail_recs):
            self.skipTest("Missing local hair/face/tail bundles")
        for rec in (hair_recs[0], face_recs[0], tail_recs[0]):
            if not rec.get_bundle_file(pipeline.data_root).exists():
                self.skipTest(f"Bundle not downloaded locally: {rec.name}")
            skel, meshes, _ = pipeline.extract_rigged_bundle(rec)
            self.assertGreater(len(skel.bones), 0)
            self.assertGreater(len(meshes), 0)


if __name__ == "__main__":
    unittest.main()
