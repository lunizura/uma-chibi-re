"""
rig_extractor.py - Unity Skeleton, Skinning (m_BindPose + Weights), and AnimationClip Extractor.

Extracts Transform hierarchies, SkinnedMeshRenderer bone lists, m_BindPose inverse
bind matrices, per-vertex bone weights/indices from Unity m_VertexData streams,
and decodes Unity m_MuscleClip AnimationClips (Streamed / Dense / Constant curves)
with exact Left-Handed (Unity) to Right-Handed (glTF 2.0) coordinate conversion.
"""

from __future__ import annotations

import math
import struct
import zlib
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


# Unity VertexAttributeFormat -> (byte_size, struct_code, is_normalized)
ATTR_FMT: Dict[int, Tuple[int, str, bool]] = {
    0: (4, "f", False),   # Float32
    1: (2, "e", False),   # Float16
    2: (1, "B", True),    # UNorm8
    3: (1, "b", True),    # SNorm8
    4: (2, "H", True),    # UNorm16
    5: (2, "h", True),    # SNorm16
    6: (1, "B", False),   # UInt8
    7: (1, "b", False),   # SInt8
    8: (2, "H", False),   # UInt16
    9: (2, "h", False),   # SInt16
    10: (4, "I", False),  # UInt32
    11: (4, "i", False),  # SInt32
}

# Reflection matrix M = diag(-1, 1, 1, 1) converting Unity LH Y-up <-> glTF RH Y-up
_M_FLIP_X = np.diag([-1.0, 1.0, 1.0, 1.0])


@dataclass
class BoneNode:
    """Single joint/transform in a Unity Transform hierarchy."""

    path: str
    name: str
    parent: Optional[str]
    local_pos: Tuple[float, float, float]
    local_rot: Tuple[float, float, float, float]  # xyzw
    local_scale: Tuple[float, float, float]
    rest_world: np.ndarray = field(default_factory=lambda: np.eye(4, dtype=np.float64))


@dataclass
class SkinnedMeshData:
    """Extracted Unity mesh geometry with optional skinning data (Unity space)."""

    name: str
    positions: np.ndarray  # (N, 3) float32
    indices: np.ndarray  # (M,) int32
    normals: Optional[np.ndarray] = None  # (N, 3) float32
    uvs: Optional[np.ndarray] = None  # (N, 2) float32
    weights: Optional[np.ndarray] = None  # (N, 4) float32
    bone_indices: Optional[np.ndarray] = None  # (N, 4) int32
    bindposes: List[np.ndarray] = field(default_factory=list)  # list of (4, 4) float64
    bone_paths: List[str] = field(default_factory=list)

    @property
    def is_skinned(self) -> bool:
        return (
            self.weights is not None
            and self.bone_indices is not None
            and len(self.bindposes) > 0
            and len(self.bone_paths) == len(self.bindposes)
        )


@dataclass
class SkeletonData:
    """Full Transform skeleton plus SkinnedMeshRenderer joint order."""

    bones: Dict[str, BoneNode]
    root_paths: List[str]
    smr_bone_paths: List[str]
    bindpose_mode: str = "row_major"


@dataclass
class AnimationClipData:
    """Sampled Unity AnimationClip tracks keyed by full bone path."""

    name: str
    duration: float
    fps: int
    times: List[float]
    tracks: Dict[str, Dict[str, List[Tuple[float, ...]]]]
    unmatched_bindings: int = 0


# ---------------------------------------------------------------------------
# Math & Coordinate Conversion (Unity LH Y-up <-> glTF RH Y-up)
# ---------------------------------------------------------------------------


def quat_xyzw_to_mat4(q: Sequence[float]) -> np.ndarray:
    """Converts a unit (or near-unit) quaternion (x, y, z, w) to a 4x4 rotation matrix."""
    x, y, z, w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n > 1e-8:
        x, y, z, w = x / n, y / n, z / n, w / n
    else:
        return np.eye(4, dtype=np.float64)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy), 0.0],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx), 0.0],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy), 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def mat3_to_quat_xyzw(rot3: np.ndarray) -> Tuple[float, float, float, float]:
    """Converts a 3x3 proper rotation matrix into a normalized (x, y, z, w) quaternion."""
    m = np.asarray(rot3, dtype=np.float64)
    trace = float(m[0, 0] + m[1, 1] + m[2, 2])
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        qw = 0.25 * s
        qx = (m[2, 1] - m[1, 2]) / s
        qy = (m[0, 2] - m[2, 0]) / s
        qz = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(max(1.0 + m[0, 0] - m[1, 1] - m[2, 2], 1e-12)) * 2.0
        qw = (m[2, 1] - m[1, 2]) / s
        qx = 0.25 * s
        qy = (m[0, 1] + m[1, 0]) / s
        qz = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(max(1.0 + m[1, 1] - m[0, 0] - m[2, 2], 1e-12)) * 2.0
        qw = (m[0, 2] - m[2, 0]) / s
        qx = (m[0, 1] + m[1, 0]) / s
        qy = 0.25 * s
        qz = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(max(1.0 + m[2, 2] - m[0, 0] - m[1, 1], 1e-12)) * 2.0
        qw = (m[1, 0] - m[0, 1]) / s
        qx = (m[0, 2] + m[2, 0]) / s
        qy = (m[1, 2] + m[2, 1]) / s
        qz = 0.25 * s
    norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if norm <= 1e-8:
        return (0.0, 0.0, 0.0, 1.0)
    return (float(qx / norm), float(qy / norm), float(qz / norm), float(qw / norm))


def decompose_trs_mat4(
    mat: np.ndarray,
) -> Tuple[Tuple[float, float, float], Tuple[float, float, float, float], Tuple[float, float, float]]:
    """Decomposes a 4x4 TRS affine matrix into (translation, quat_xyzw, scale)."""
    m = np.asarray(mat, dtype=np.float64)
    pos = (float(m[0, 3]), float(m[1, 3]), float(m[2, 3]))
    sx = float(np.linalg.norm(m[:3, 0]))
    sy = float(np.linalg.norm(m[:3, 1]))
    sz = float(np.linalg.norm(m[:3, 2]))
    rot3 = np.eye(3, dtype=np.float64)
    if sx > 1e-8:
        rot3[:, 0] = m[:3, 0] / sx
    if sy > 1e-8:
        rot3[:, 1] = m[:3, 1] / sy
    if sz > 1e-8:
        rot3[:, 2] = m[:3, 2] / sz
    if float(np.linalg.det(rot3)) < 0.0:
        sx = -sx
        rot3[:, 0] = -rot3[:, 0]
    quat = mat3_to_quat_xyzw(rot3)
    return pos, quat, (sx if sx != 0.0 else 1.0, sy if sy != 0.0 else 1.0, sz if sz != 0.0 else 1.0)


def euler_xyz_deg_to_quat_xyzw(rx_deg: float, ry_deg: float, rz_deg: float) -> Tuple[float, float, float, float]:
    """Converts Unity Euler angles (degrees, ZXY intrinsic = R_y @ R_x @ R_z) to unit quaternion (x, y, z, w)."""
    hx = math.radians(float(rx_deg)) * 0.5
    hy = math.radians(float(ry_deg)) * 0.5
    hz = math.radians(float(rz_deg)) * 0.5
    cx, sx = math.cos(hx), math.sin(hx)
    cy, sy = math.cos(hy), math.sin(hy)
    cz, sz = math.cos(hz), math.sin(hz)
    # q = q_y * q_x * q_z
    qx = cy * sx * cz + sy * cx * sz
    qy = sy * cx * cz - cy * sx * sz
    qz = cy * cx * sz - sy * sx * cz
    qw = cy * cx * cz + sy * sx * sz
    norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if norm <= 1e-8:
        return (0.0, 0.0, 0.0, 1.0)
    return (qx / norm, qy / norm, qz / norm, qw / norm)


def trs_mat4(
    pos: Sequence[float], quat_xyzw: Sequence[float], scale: Sequence[float]
) -> np.ndarray:
    """Composes a 4x4 T * R * S transform matrix."""
    t_mat = np.eye(4, dtype=np.float64)
    t_mat[0, 3], t_mat[1, 3], t_mat[2, 3] = float(pos[0]), float(pos[1]), float(pos[2])
    r_mat = quat_xyzw_to_mat4(quat_xyzw)
    s_mat = np.diag([float(scale[0]), float(scale[1]), float(scale[2]), 1.0])
    return t_mat @ r_mat @ s_mat


def bindpose_dict_to_mat4(bp: Dict[str, Any]) -> np.ndarray:
    """Converts a Unity Matrix4x4 typetree dict (e00..e33) into a 4x4 numpy array."""
    return np.array(
        [
            [bp["e00"], bp["e01"], bp["e02"], bp["e03"]],
            [bp["e10"], bp["e11"], bp["e12"], bp["e13"]],
            [bp["e20"], bp["e21"], bp["e22"], bp["e23"]],
            [bp["e30"], bp["e31"], bp["e32"], bp["e33"]],
        ],
        dtype=np.float64,
    )


def unity_to_gltf_pos(pos: Sequence[float]) -> Tuple[float, float, float]:
    """Mirrors X to convert Unity LH Y-up position to glTF RH Y-up."""
    return (-float(pos[0]), float(pos[1]), float(pos[2]))


def unity_to_gltf_rot(quat_xyzw: Sequence[float]) -> Tuple[float, float, float, float]:
    """Conjugates rotation by diag(-1, 1, 1): (qx, -qy, -qz, qw), normalized."""
    qx, qy, qz, qw = float(quat_xyzw[0]), -float(quat_xyzw[1]), -float(quat_xyzw[2]), float(quat_xyzw[3])
    norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if norm <= 1e-8:
        return (0.0, 0.0, 0.0, 1.0)
    return (qx / norm, qy / norm, qz / norm, qw / norm)


def unity_to_gltf_mat4(mat: np.ndarray) -> np.ndarray:
    """Applies similarity transform M_flip @ mat @ M_flip (exact for inverse bind matrices)."""
    return _M_FLIP_X @ np.asarray(mat, dtype=np.float64) @ _M_FLIP_X


def unity_to_gltf_positions(positions: np.ndarray) -> List[Tuple[float, float, float]]:
    """Converts (N, 3) Unity positions to glTF RH tuples."""
    if len(positions) == 0:
        return []
    converted = positions.astype(np.float64, copy=True)
    converted[:, 0] *= -1.0
    return [(float(p[0]), float(p[1]), float(p[2])) for p in converted]


def unity_to_gltf_normals(normals: Optional[np.ndarray]) -> Optional[List[Tuple[float, float, float]]]:
    """Converts (N, 3) Unity normals to glTF RH tuples."""
    if normals is None or len(normals) == 0:
        return None
    converted = normals.astype(np.float64, copy=True)
    converted[:, 0] *= -1.0
    return [(float(n[0]), float(n[1]), float(n[2])) for n in converted]


def unity_to_gltf_uvs(uvs: Optional[np.ndarray]) -> Optional[List[Tuple[float, float]]]:
    """Converts (N, 2) Unity UVs (bottom-left origin) to glTF UVs (top-left origin)."""
    if uvs is None or len(uvs) == 0:
        return None
    return [(float(u), 1.0 - float(v)) for u, v in uvs]


def unity_to_gltf_indices(indices: np.ndarray) -> List[int]:
    """Reverses triangle winding (i0, i1, i2) -> (i0, i2, i1) after X-mirroring."""
    idx_list = [int(i) for i in indices]
    n_tri = (len(idx_list) // 3) * 3
    out: List[int] = []
    for k in range(0, n_tri, 3):
        out.append(idx_list[k])
        out.append(idx_list[k + 2])
        out.append(idx_list[k + 1])
    return out


def build_bone_hash_map(bone_paths: Sequence[str]) -> Dict[int, str]:
    """Builds Unity CRC32 (unsigned 32-bit) path-hash -> bone-path lookup table."""
    return {zlib.crc32(p.encode("utf-8")) & 0xFFFFFFFF: p for p in bone_paths}


def u32_to_f32(u: int) -> float:
    """Reinterprets an unsigned 32-bit integer bit pattern as IEEE-754 float32."""
    return struct.unpack("<f", struct.pack("<I", u & 0xFFFFFFFF))[0]


# ---------------------------------------------------------------------------
# Unity VertexData binary parser
# ---------------------------------------------------------------------------


def compute_stream_strides(channels: Sequence[Dict[str, Any]]) -> Dict[int, int]:
    """Computes byte stride for each vertex buffer stream from Unity m_Channels."""
    strides: Dict[int, int] = {}
    for ch in channels:
        dim = int(ch.get("dimension", 0))
        if dim == 0:
            continue
        fmt = int(ch["format"])
        if fmt not in ATTR_FMT:
            raise ValueError(f"Unsupported Unity VertexAttributeFormat: {fmt}")
        sz, _, _ = ATTR_FMT[fmt]
        end = int(ch["offset"]) + sz * dim
        stream = int(ch["stream"])
        if end > strides.get(stream, 0):
            strides[stream] = end
    return strides


def read_channel_array(
    raw: bytes,
    vcount: int,
    stream_offsets: Dict[int, int],
    strides: Dict[int, int],
    ch: Dict[str, Any],
) -> Optional[np.ndarray]:
    """Extracts a single vertex attribute channel into a (vcount, dim) numpy array."""
    dim = int(ch.get("dimension", 0))
    if dim == 0:
        return None
    if vcount == 0:
        return np.zeros((0, dim), dtype=np.float32)

    stream = int(ch["stream"])
    fmt = int(ch["format"])
    if fmt not in ATTR_FMT:
        raise ValueError(f"Unsupported Unity VertexAttributeFormat: {fmt}")
    sz, code, is_norm = ATTR_FMT[fmt]
    stride = strides[stream]
    base = stream_offsets[stream] + int(ch["offset"])

    last_end = base + (vcount - 1) * stride + sz * dim
    if last_end > len(raw):
        raise ValueError(
            f"VertexData stream overrun: need {last_end} bytes, buffer has {len(raw)}"
        )

    dtype_map = {
        "f": np.dtype("<f4"),
        "e": np.dtype("<f2"),
        "B": np.dtype("u1"),
        "b": np.dtype("i1"),
        "H": np.dtype("<u2"),
        "h": np.dtype("<i2"),
        "I": np.dtype("<u4"),
        "i": np.dtype("<i4"),
    }
    dt = dtype_map[code]

    out_dtype = np.float32 if (code in ("f", "e") or is_norm) else np.int64
    out = np.zeros((vcount, dim), dtype=out_dtype)

    for v in range(vcount):
        off = base + v * stride
        vals = np.frombuffer(raw, dtype=dt, count=dim, offset=off)
        if is_norm:
            if code == "B":
                out[v] = vals.astype(np.float32) / 255.0
            elif code == "H":
                out[v] = vals.astype(np.float32) / 65535.0
            elif code == "b":
                out[v] = np.maximum(vals.astype(np.float32) / 127.0, -1.0)
            elif code == "h":
                out[v] = np.maximum(vals.astype(np.float32) / 32767.0, -1.0)
        elif code == "e":
            out[v] = vals.astype(np.float32)
        else:
            out[v] = vals

    return out


def parse_unity_mesh_typetree(mt: Dict[str, Any], name: str = "mesh") -> SkinnedMeshData:
    """Parses a Unity Mesh typetree dict including optional bone weights/indices and m_BindPose."""
    vd = mt.get("m_VertexData") or {}
    vcount = int(vd.get("m_VertexCount", 0))
    channels = vd.get("m_Channels", [])
    raw = bytes(vd.get("m_DataSize", b""))

    if vcount == 0:
        return SkinnedMeshData(
            name=name,
            positions=np.zeros((0, 3), dtype=np.float32),
            indices=np.zeros((0,), dtype=np.int32),
        )
    if len(raw) == 0:
        raise ValueError(
            f"Mesh '{name}' has empty inline m_DataSize (external m_StreamData is unsupported)"
        )

    strides = compute_stream_strides(channels)
    stream_offsets: Dict[int, int] = {}
    cur = 0
    for s in sorted(strides.keys()):
        cur = (cur + 15) & ~15
        stream_offsets[s] = cur
        cur += strides[s] * vcount

    if cur > len(raw):
        tight_offsets: Dict[int, int] = {}
        tcur = 0
        for s in sorted(strides.keys()):
            tight_offsets[s] = tcur
            tcur += strides[s] * vcount
        if tcur > len(raw):
            raise ValueError(
                f"VertexData stream overrun for '{name}': computed {tcur} bytes vs {len(raw)}"
            )
        stream_offsets = tight_offsets

    pos_arr = read_channel_array(raw, vcount, stream_offsets, strides, channels[0])
    if pos_arr is None:
        raise ValueError(f"Mesh '{name}' is missing position channel 0")
    positions = pos_arr.astype(np.float32)

    normals = None
    if len(channels) > 1:
        norm_arr = read_channel_array(raw, vcount, stream_offsets, strides, channels[1])
        if norm_arr is not None:
            normals = norm_arr.astype(np.float32)

    uvs = None
    if len(channels) > 4:
        uv_arr = read_channel_array(raw, vcount, stream_offsets, strides, channels[4])
        if uv_arr is not None:
            uvs = uv_arr.astype(np.float32)

    weights = None
    bone_indices = None
    if (
        len(channels) > 13
        and int(channels[12].get("dimension", 0)) == 4
        and int(channels[13].get("dimension", 0)) == 4
    ):
        w_arr = read_channel_array(raw, vcount, stream_offsets, strides, channels[12])
        bi_arr = read_channel_array(raw, vcount, stream_offsets, strides, channels[13])
        if w_arr is not None and bi_arr is not None:
            weights = w_arr.astype(np.float32)
            bone_indices = bi_arr.astype(np.int32)

    idx_bytes = bytes(mt.get("m_IndexBuffer", b""))
    idx_fmt = int(mt.get("m_IndexFormat", 0))
    if len(idx_bytes) == 0:
        indices = np.zeros((0,), dtype=np.int32)
    elif idx_fmt == 0:
        indices = np.frombuffer(idx_bytes, dtype="<u2").astype(np.int32)
    else:
        indices = np.frombuffer(idx_bytes, dtype="<u4").astype(np.int32)

    bindposes = [bindpose_dict_to_mat4(bp) for bp in mt.get("m_BindPose", [])]

    return SkinnedMeshData(
        name=name,
        positions=positions,
        indices=indices,
        normals=normals,
        uvs=uvs,
        weights=weights,
        bone_indices=bone_indices,
        bindposes=bindposes,
    )


def verify_and_normalize_bindposes(
    smr_bone_paths: Sequence[str],
    bindposes: Sequence[np.ndarray],
    world_mats: Dict[str, np.ndarray],
    tolerance: float = 1e-2,
    smr_world: Optional[np.ndarray] = None,
) -> Tuple[List[np.ndarray], str]:
    """
    Validates m_BindPose against rest-pose bone world matrices:
      W_bone @ B @ inv(W_smr) == I
    (reducing to W_bone @ B == I when the SkinnedMeshRenderer transform W_smr is identity).
    Automatically detects row-major vs transposed matrix storage in Unity typetrees.
    """
    if len(smr_bone_paths) != len(bindposes):
        raise ValueError(
            f"SMR bone count ({len(smr_bone_paths)}) != bindpose count ({len(bindposes)})"
        )
    if not bindposes:
        return [], "empty"

    eye = np.eye(4, dtype=np.float64)
    inv_smr = np.linalg.inv(np.asarray(smr_world, dtype=np.float64)) if smr_world is not None else eye
    max_err_as_is = 0.0
    max_err_t = 0.0
    for bone_path, bp in zip(smr_bone_paths, bindposes):
        if bone_path not in world_mats:
            raise ValueError(f"SMR bone '{bone_path}' missing from skeleton hierarchy")
        w_mat = world_mats[bone_path]
        b_mat = np.asarray(bp, dtype=np.float64)
        max_err_as_is = max(max_err_as_is, float(np.max(np.abs(w_mat @ b_mat @ inv_smr - eye))))
        max_err_t = max(max_err_t, float(np.max(np.abs(w_mat @ b_mat.T @ inv_smr - eye))))

    if max_err_as_is <= max_err_t and max_err_as_is <= tolerance:
        return [np.asarray(b, dtype=np.float64) for b in bindposes], "row_major"
    if max_err_t < max_err_as_is and max_err_t <= tolerance:
        return [np.asarray(b, dtype=np.float64).T for b in bindposes], "transposed"

    raise ValueError(
        f"BindPose identity verification failed: max|W@B@inv(W_smr) - I|={max_err_as_is:.6f}, "
        f"max|W@B.T@inv(W_smr) - I|={max_err_t:.6f} (tolerance={tolerance})"
    )


def extract_skeleton_and_meshes_from_env(
    env: Any,
) -> Tuple[SkeletonData, List[SkinnedMeshData], List[Tuple[str, Any]]]:
    """
    Extracts Transform hierarchy, SkinnedMeshRenderer bindings, skinned/static meshes,
    and Texture2D images from a loaded UnityPy environment.
    """
    gos: Dict[int, str] = {}
    transforms: Dict[int, Dict[str, Any]] = {}
    go_to_tid: Dict[int, int] = {}
    smrs: List[Dict[str, Any]] = []
    meshes_by_id: Dict[int, Tuple[str, Dict[str, Any]]] = {}
    textures: List[Tuple[str, Any]] = []

    for obj in env.objects:
        tname = obj.type.name
        if tname == "GameObject":
            t = obj.read_typetree()
            gos[obj.path_id] = t.get("m_Name", f"GO_{obj.path_id}")
        elif tname == "Transform":
            tt = obj.read_typetree()
            transforms[obj.path_id] = tt
            go_pid = tt.get("m_GameObject", {}).get("m_PathID", 0)
            if go_pid:
                go_to_tid[go_pid] = obj.path_id
        elif tname == "SkinnedMeshRenderer":
            smrs.append(obj.read_typetree())
        elif tname == "Mesh":
            mt = obj.read_typetree()
            meshes_by_id[obj.path_id] = (mt.get("m_Name", f"mesh_{obj.path_id}"), mt)
        elif tname == "Texture2D":
            t = obj.read()
            try:
                img = t.image
                if img is not None:
                    textures.append((getattr(t, "m_Name", "Texture"), img))
            except Exception:
                pass

    # Build child lists and true full-hierarchy world matrices (preserving prefab root transforms)
    children_by_tid: Dict[int, List[int]] = {tid: [] for tid in transforms}
    for tid, tr in transforms.items():
        ftid = tr["m_Father"]["m_PathID"]
        if ftid and ftid in transforms:
            children_by_tid[ftid].append(tid)

    full_world_by_tid: Dict[int, np.ndarray] = {}

    def get_full_world(tid: int, visiting: set) -> np.ndarray:
        if tid in full_world_by_tid:
            return full_world_by_tid[tid]
        if tid in visiting:
            return np.eye(4, dtype=np.float64)
        visiting.add(tid)
        tr = transforms[tid]
        pos = tr["m_LocalPosition"]
        rot = tr["m_LocalRotation"]
        scl = tr["m_LocalScale"]
        local = trs_mat4(
            (float(pos["x"]), float(pos["y"]), float(pos["z"])),
            (float(rot["x"]), float(rot["y"]), float(rot["z"]), float(rot["w"])),
            (float(scl["x"]), float(scl["y"]), float(scl["z"])),
        )
        ftid = tr["m_Father"]["m_PathID"]
        if ftid and ftid in transforms:
            w = get_full_world(ftid, visiting) @ local
        else:
            w = local
        full_world_by_tid[tid] = w
        visiting.discard(tid)
        return w

    for tid in transforms:
        get_full_world(tid, set())

    # Identify all Transform path_ids referenced as SMR bones or SMR GameObject owners
    all_smr_bone_tids = {
        b.get("m_PathID", 0)
        for smr in smrs
        for b in smr.get("m_Bones", [])
        if b.get("m_PathID", 0) in transforms
    }
    smr_owner_tids = {
        go_to_tid[smr.get("m_GameObject", {}).get("m_PathID", 0)]
        for smr in smrs
        if smr.get("m_GameObject", {}).get("m_PathID", 0) in go_to_tid
    }

    # Prefab container roots (top-level nodes with children that are NOT themselves SMR bones)
    # are stripped from Unity AnimationClip relative paths, with their transform folded into
    # direct children so rest_world matrices match Unity world space identically.
    stripped_root_tids = {
        tid
        for tid, tr in transforms.items()
        if (not tr["m_Father"]["m_PathID"] or tr["m_Father"]["m_PathID"] not in transforms)
        and len(children_by_tid.get(tid, [])) > 0
        and tid not in all_smr_bone_tids
    }

    def get_full_path(tid: int) -> str:
        parts: List[str] = []
        cur = tid
        seen = set()
        while cur and cur in transforms and cur not in seen:
            seen.add(cur)
            if cur in stripped_root_tids and parts:
                break
            tr = transforms[cur]
            parts.append(gos.get(tr["m_GameObject"]["m_PathID"], "?"))
            cur = tr["m_Father"]["m_PathID"]
        parts.reverse()
        return "/".join(parts)

    bones: Dict[str, BoneNode] = {}
    tid_to_path: Dict[int, str] = {}
    for tid, tr in transforms.items():
        path = get_full_path(tid)
        if not path:
            continue
        tid_to_path[tid] = path

        # Skip prefab root container and pure leaf SMR holder GameObjects (not joints)
        if tid in stripped_root_tids:
            continue
        if tid in smr_owner_tids and tid not in all_smr_bone_tids and not children_by_tid.get(tid):
            continue

        parent_tid = tr["m_Father"]["m_PathID"]
        if parent_tid in stripped_root_tids:
            # Fold stripped prefab root's transform into this top-level bone so local TRS reproduces full_world
            local_pos, local_rot, local_scale = decompose_trs_mat4(full_world_by_tid[tid])
            parent_path = None
        else:
            parent_path = (
                get_full_path(parent_tid)
                if (parent_tid and parent_tid in transforms and parent_tid not in stripped_root_tids)
                else None
            )
            if parent_path == path:
                parent_path = None
            pos = tr["m_LocalPosition"]
            rot = tr["m_LocalRotation"]
            scl = tr["m_LocalScale"]
            local_pos = (float(pos["x"]), float(pos["y"]), float(pos["z"]))
            local_rot = (float(rot["x"]), float(rot["y"]), float(rot["z"]), float(rot["w"]))
            local_scale = (float(scl["x"]), float(scl["y"]), float(scl["z"]))

        bones[path] = BoneNode(
            path=path,
            name=path.split("/")[-1],
            parent=parent_path,
            local_pos=local_pos,
            local_rot=local_rot,
            local_scale=local_scale,
            rest_world=full_world_by_tid[tid],
        )

    # Topological parent-first ordering and rest-world matrix verification
    ordered_bones: Dict[str, BoneNode] = {}
    world_mats: Dict[str, np.ndarray] = {}

    def visit(p: str, visiting: set) -> np.ndarray:
        if p in world_mats:
            return world_mats[p]
        if p in visiting:
            return np.eye(4, dtype=np.float64)
        visiting.add(p)
        b = bones[p]
        local = trs_mat4(b.local_pos, b.local_rot, b.local_scale)
        if b.parent and b.parent in bones:
            parent_w = visit(b.parent, visiting)
            w = parent_w @ local
        else:
            w = local
        b.rest_world = w
        world_mats[p] = w
        ordered_bones[p] = b
        visiting.discard(p)
        return w

    for p in list(bones.keys()):
        visit(p, set())

    root_paths = [p for p, b in ordered_bones.items() if b.parent is None or b.parent not in ordered_bones]

    # Parse meshes; bind SMR bone lists & validate m_BindPose against bone & SMR world matrices
    extracted_meshes: List[SkinnedMeshData] = []
    primary_smr_bones: List[str] = []
    bindpose_mode = "row_major"
    handled_mesh_ids = set()

    for smr in smrs:
        mesh_pid = smr.get("m_Mesh", {}).get("m_PathID", 0)
        if mesh_pid not in meshes_by_id:
            continue
        handled_mesh_ids.add(mesh_pid)
        m_name, mt = meshes_by_id[mesh_pid]
        parsed = parse_unity_mesh_typetree(mt, name=m_name)
        smr_bone_paths = [
            tid_to_path[b["m_PathID"]]
            for b in smr.get("m_Bones", [])
            if b.get("m_PathID") in tid_to_path and tid_to_path[b["m_PathID"]] in world_mats
        ]
        smr_go_pid = smr.get("m_GameObject", {}).get("m_PathID", 0)
        smr_tid = go_to_tid.get(smr_go_pid)
        smr_world = full_world_by_tid.get(smr_tid) if smr_tid is not None else None
        if parsed.bindposes and len(smr_bone_paths) == len(parsed.bindposes):
            norm_bps, bp_mode = verify_and_normalize_bindposes(
                smr_bone_paths, parsed.bindposes, world_mats, smr_world=smr_world
            )
            parsed.bindposes = norm_bps
            parsed.bone_paths = smr_bone_paths
            if not primary_smr_bones:
                primary_smr_bones = smr_bone_paths
                bindpose_mode = bp_mode
        extracted_meshes.append(parsed)

    for mesh_pid, (m_name, mt) in meshes_by_id.items():
        if mesh_pid not in handled_mesh_ids:
            extracted_meshes.append(parse_unity_mesh_typetree(mt, name=m_name))

    skeleton = SkeletonData(
        bones=ordered_bones,
        root_paths=root_paths,
        smr_bone_paths=primary_smr_bones,
        bindpose_mode=bindpose_mode,
    )
    return skeleton, extracted_meshes, textures


# ---------------------------------------------------------------------------
# Unity AnimationClip Streamed / Dense / Constant decoder
# ---------------------------------------------------------------------------


def parse_streamed_clip(
    streamed: Dict[str, Any],
) -> List[List[Tuple[float, float, float, float, float]]]:
    """
    Decodes Unity StreamedClip uint32 word stream into per-curve cubic Hermite
    keyframes: (time, c3, c2, c1, c0).
    """
    data = streamed.get("data", [])
    curve_count = int(streamed.get("curveCount", 0))
    keys_per_curve: List[List[Tuple[float, float, float, float, float]]] = [
        [] for _ in range(curve_count)
    ]
    i = 0
    n = len(data)
    while i + 1 < n:
        t = u32_to_f32(data[i])
        num = int(data[i + 1])
        i += 2
        for _ in range(num):
            if i + 4 >= n:
                return keys_per_curve
            idx = int(data[i])
            c3 = u32_to_f32(data[i + 1])
            c2 = u32_to_f32(data[i + 2])
            c1 = u32_to_f32(data[i + 3])
            c0 = u32_to_f32(data[i + 4])
            i += 5
            if 0 <= idx < curve_count:
                keys_per_curve[idx].append((t, c3, c2, c1, c0))
    return keys_per_curve


def eval_streamed_curve(
    keys: Sequence[Tuple[float, float, float, float, float]], t: float
) -> float:
    """Evaluates a Unity StreamedClip cubic polynomial curve at time t."""
    if not keys:
        return 0.0
    if t <= keys[0][0]:
        return keys[0][4]
    chosen = keys[0]
    for k in keys:
        if k[0] <= t + 1e-6:
            chosen = k
        else:
            break
    dt = t - chosen[0]
    if dt <= 0.0:
        return chosen[4]
    c3, c2, c1, c0 = chosen[1], chosen[2], chosen[3], chosen[4]
    if (
        math.isnan(c3)
        or math.isnan(c2)
        or math.isnan(c1)
        or math.isinf(c3)
        or math.isinf(c2)
        or math.isinf(c1)
        or abs(c3) > 1e10
        or abs(c2) > 1e10
        or abs(c1) > 1e10
    ):
        return c0
    return ((c3 * dt + c2) * dt + c1) * dt + c0


def eval_dense_curve(dense: Dict[str, Any], local_idx: int, t: float) -> float:
    """Evaluates a Unity DenseClip linearly interpolated sample array at time t."""
    fc = int(dense.get("m_FrameCount", 0))
    cc = int(dense.get("m_CurveCount", 0))
    sr = float(dense.get("m_SampleRate", 0.0))
    begin = float(dense.get("m_BeginTime", 0.0))
    arr = dense.get("m_SampleArray", [])
    if fc <= 0 or cc <= 0 or local_idx < 0 or local_idx >= cc or len(arr) < fc * cc:
        return 0.0
    f = (t - begin) * sr
    if f <= 0.0:
        return float(arr[local_idx])
    if f >= fc - 1:
        return float(arr[(fc - 1) * cc + local_idx])
    f0 = int(math.floor(f))
    frac = f - f0
    v0 = float(arr[f0 * cc + local_idx])
    v1 = float(arr[(f0 + 1) * cc + local_idx])
    return v0 + (v1 - v0) * frac


def decode_animation_clip_typetree(
    clip_tree: Dict[str, Any],
    hash_to_path: Dict[int, str],
    fps: int = 24,
    strict_hashes: bool = False,
) -> AnimationClipData:
    """
    Decodes a Unity AnimationClip typetree (Streamed + Dense + Constant channels)
    into evenly sampled bone tracks at the requested FPS.
    """
    if fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")

    name = str(clip_tree.get("m_Name", "AnimationClip"))
    mc = clip_tree.get("m_MuscleClip") or {}
    start_t = float(mc.get("m_StartTime", 0.0))
    stop_t = float(mc.get("m_StopTime", 0.0))
    dur = max(0.0, stop_t - start_t)

    cd = (mc.get("m_Clip") or {}).get("data") or {}
    streamed = cd.get("m_StreamedClip") or {"data": [], "curveCount": 0}
    dense = cd.get("m_DenseClip") or {
        "m_FrameCount": 0,
        "m_CurveCount": 0,
        "m_SampleRate": 0.0,
        "m_BeginTime": 0.0,
        "m_SampleArray": [],
    }
    const = cd.get("m_ConstantClip") or {"data": []}
    gb = (clip_tree.get("m_ClipBindingConstant") or {}).get("genericBindings", [])

    n_stream = int(streamed.get("curveCount", 0))
    n_dense = int(dense.get("m_CurveCount", 0))
    const_data = const.get("data", [])
    n_const = len(const_data)
    total_ch = n_stream + n_dense + n_const

    stream_keys = parse_streamed_clip(streamed)

    def eval_channel(ch_idx: int, t: float) -> float:
        if ch_idx < n_stream:
            return eval_streamed_curve(stream_keys[ch_idx], t)
        if ch_idx < n_stream + n_dense:
            return eval_dense_curve(dense, ch_idx - n_stream, t)
        c_idx = ch_idx - n_stream - n_dense
        if 0 <= c_idx < n_const:
            return float(const_data[c_idx])
        return 0.0

    # Unity genericBinding attribute codes for Transform (typeID == 4):
    # 1=Position(3), 2=Rotation(4), 3=Scale(3), 4=Euler(3).
    # Non-Transform bindings (e.g. BlendShape/GameObject) consume 1 scalar channel.
    transform_ch_sizes = {1: 3, 2: 4, 3: 3, 4: 3}
    bindings: List[Tuple[Optional[str], int, int, int, int]] = []
    cur = 0
    unmatched = 0
    for b in gb:
        type_id = int(b.get("typeID", 4))
        attr = int(b.get("attribute", 0))
        sz = transform_ch_sizes.get(attr, 1) if type_id == 4 else 1
        bpath = hash_to_path.get(int(b.get("path", 0)) & 0xFFFFFFFF) if type_id == 4 else None
        if type_id == 4 and bpath is None:
            unmatched += 1
        bindings.append((bpath, type_id, attr, cur, sz))
        cur += sz

    if cur != total_ch:
        raise ValueError(
            f"AnimationClip '{name}' channel count mismatch: bindings sum={cur} vs clip={total_ch}"
        )
    if strict_hashes and unmatched > 0:
        raise ValueError(
            f"AnimationClip '{name}' has {unmatched} unmatched bone path hash(es)"
        )

    if dur <= 1e-6:
        sample_times = [start_t]
        rel_times = [0.0]
    else:
        n_frames = max(2, int(round(dur * fps)) + 1)
        sample_times = [start_t + dur * (i / (n_frames - 1)) for i in range(n_frames)]
        rel_times = [t - start_t for t in sample_times]

    tracks: Dict[str, Dict[str, List[Tuple[float, ...]]]] = {}
    for bpath, type_id, attr, off, sz in bindings:
        if type_id != 4 or bpath is None or attr not in (1, 2, 3, 4):
            continue
        entry = tracks.setdefault(bpath, {})
        frames: List[Tuple[float, ...]] = []
        for t in sample_times:
            vals = [eval_channel(off + k, t) for k in range(sz)]
            if attr == 2:
                norm = math.sqrt(sum(v * v for v in vals))
                if norm <= 1e-8:
                    vals = [0.0, 0.0, 0.0, 1.0]
                else:
                    vals = [v / norm for v in vals]
                frames.append(tuple(vals))
            elif attr == 4:
                frames.append(euler_xyz_deg_to_quat_xyzw(vals[0], vals[1], vals[2]))
            else:
                frames.append(tuple(vals))
        key = {1: "pos", 2: "rot", 3: "scale", 4: "rot"}[attr]
        entry[key] = frames

    return AnimationClipData(
        name=name,
        duration=dur,
        fps=fps,
        times=rel_times,
        tracks=tracks,
        unmatched_bindings=unmatched,
    )


def extract_animation_clip_from_env(
    env: Any,
    hash_to_path: Dict[int, str],
    fps: int = 24,
    strict_hashes: bool = False,
) -> Optional[AnimationClipData]:
    """Finds and decodes the first AnimationClip object in a UnityPy environment."""
    for obj in env.objects:
        if obj.type.name == "AnimationClip":
            return decode_animation_clip_typetree(
                obj.read_typetree(),
                hash_to_path=hash_to_path,
                fps=fps,
                strict_hashes=strict_hashes,
            )
    return None
