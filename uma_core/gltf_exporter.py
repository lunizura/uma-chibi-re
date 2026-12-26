"""
glTF 2.0 Binary (.glb) Exporter for umamusume 3D assets.
Converts extracted mesh channels (positions, normals, UVs, colors, indices) and textures
into standard Khronos glTF 2.0 binary files ready for 1-click Blender import.
"""

import json
import math
import struct
from pathlib import Path
from typing import Any, Optional, Sequence, Union


class GLTFBuilder:
    """Constructs a compliant, self-contained binary glTF 2.0 (.glb) container."""

    def __init__(self, model_name: str = "Umamusume_Chibi"):
        self.model_name = model_name
        self.bin_buffer = bytearray()
        self.buffer_views = []
        self.accessors = []
        self.meshes = []
        self.nodes = []
        self._root_nodes = []
        self.skins = []
        self.animations = []
        self.materials = []
        self.images = []
        self.textures = []
        self.samplers = []

    def _pad_buffer(self, alignment: int = 4) -> None:
        """Pads the binary buffer to alignment boundary."""
        remainder = len(self.bin_buffer) % alignment
        if remainder > 0:
            self.bin_buffer.extend(b"\x00" * (alignment - remainder))

    def _add_buffer_view(self, data: bytes, target: Optional[int] = None) -> int:
        """Appends bytes to the binary chunk and creates a bufferView entry."""
        self._pad_buffer(4)
        offset = len(self.bin_buffer)
        raw_len = len(data)
        # glTF 2.0 specification requires bufferView.byteLength >= 1
        length = max(raw_len, 4) if raw_len == 0 else raw_len
        self.bin_buffer.extend(data)
        if raw_len == 0:
            self.bin_buffer.extend(b"\x00" * 4)

        view = {
            "buffer": 0,
            "byteOffset": offset,
            "byteLength": length,
        }
        if target is not None:
            view["target"] = target

        view_idx = len(self.buffer_views)
        self.buffer_views.append(view)
        return view_idx

    def add_texture_png(self, png_bytes: bytes, name: str = "Texture", alpha_mode: str = "OPAQUE") -> int:
        """Embeds a PNG texture directly into the glb binary payload."""
        view_idx = self._add_buffer_view(png_bytes)
        
        image_idx = len(self.images)
        self.images.append({
            "name": name,
            "mimeType": "image/png",
            "bufferView": view_idx,
        })

        if not self.samplers:
            self.samplers.append({
                "magFilter": 9729,  # LINEAR
                "minFilter": 9987,  # LINEAR_MIPMAP_LINEAR
                "wrapS": 10497,     # REPEAT
                "wrapT": 10497,     # REPEAT
            })

        tex_idx = len(self.textures)
        self.textures.append({
            "sampler": 0,
            "source": image_idx,
            "name": f"{name}_Texture",
        })

        mat_idx = len(self.materials)
        mat = {
            "name": f"{name}_Material",
            "pbrMetallicRoughness": {
                "baseColorTexture": {"index": tex_idx},
                "metallicFactor": 0.0,
                "roughnessFactor": 0.85,
            },
            "doubleSided": True,
        }
        if alpha_mode != "OPAQUE":
            mat["alphaMode"] = alpha_mode

        self.materials.append(mat)
        return mat_idx

    def add_node(
        self,
        name: str,
        translation: Optional[Sequence[float]] = None,
        rotation: Optional[Sequence[float]] = None,
        scale: Optional[Sequence[float]] = None,
        parent_node: Optional[int] = None,
        mesh: Optional[int] = None,
        skin: Optional[int] = None,
    ) -> int:
        """Creates a glTF scene graph node (joint, attachment, or mesh container)."""
        node: dict[str, Any] = {"name": name}
        if translation is not None:
            node["translation"] = [float(translation[0]), float(translation[1]), float(translation[2])]
        if rotation is not None:
            qx, qy, qz, qw = float(rotation[0]), float(rotation[1]), float(rotation[2]), float(rotation[3])
            n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
            if n > 1e-8:
                node["rotation"] = [qx / n, qy / n, qz / n, qw / n]
            else:
                node["rotation"] = [0.0, 0.0, 0.0, 1.0]
        if scale is not None:
            node["scale"] = [float(scale[0]), float(scale[1]), float(scale[2])]
        if mesh is not None:
            node["mesh"] = int(mesh)
        if skin is not None:
            node["skin"] = int(skin)

        node_idx = len(self.nodes)
        self.nodes.append(node)

        if parent_node is not None:
            if not (0 <= parent_node < node_idx):
                raise ValueError(f"Invalid parent_node index: {parent_node}")
            self.nodes[parent_node].setdefault("children", []).append(node_idx)
        else:
            self._root_nodes.append(node_idx)

        return node_idx

    def add_skin(
        self,
        joint_nodes: Sequence[int],
        inverse_bind_matrices: Sequence[Any],
        skeleton_root: Optional[int] = None,
        name: str = "ChibiSkeleton",
    ) -> int:
        """
        Adds a glTF 2.0 skin referencing joint node indices and 4x4 inverse bind matrices.
        Matrices are expected in standard row-major math layout and are serialized column-major
        per glTF 2.0 section 3.7.2.
        """
        if len(joint_nodes) != len(inverse_bind_matrices):
            raise ValueError(
                f"joint_nodes length ({len(joint_nodes)}) != inverse_bind_matrices length ({len(inverse_bind_matrices)})"
            )
        if not joint_nodes:
            raise ValueError("Cannot add a skin with zero joints")

        for j in joint_nodes:
            if not (0 <= int(j) < len(self.nodes)):
                raise ValueError(f"Joint node index out of range: {j}")

        ibm_bytes = bytearray()
        for mat in inverse_bind_matrices:
            # Column-major serialization: iterate column c=0..3, then row r=0..3
            for c in range(4):
                for r in range(4):
                    ibm_bytes.extend(struct.pack("<f", float(mat[r][c])))

        # Per glTF 2.0 spec, inverseBindMatrices bufferView must NOT set target
        ibm_view = self._add_buffer_view(bytes(ibm_bytes), target=None)
        ibm_acc = len(self.accessors)
        self.accessors.append({
            "bufferView": ibm_view,
            "byteOffset": 0,
            "componentType": 5126,  # FLOAT
            "count": len(inverse_bind_matrices),
            "type": "MAT4",
        })

        skin_obj: dict[str, Any] = {
            "name": name,
            "inverseBindMatrices": ibm_acc,
            "joints": [int(j) for j in joint_nodes],
        }
        if skeleton_root is not None:
            if not (0 <= int(skeleton_root) < len(self.nodes)):
                raise ValueError(f"skeleton_root index out of range: {skeleton_root}")
            skin_obj["skeleton"] = int(skeleton_root)

        skin_idx = len(self.skins)
        self.skins.append(skin_obj)
        return skin_idx

    def add_animation(
        self,
        name: str,
        times: Sequence[float],
        channels: Sequence[dict[str, Any]],
    ) -> int:
        """
        Adds a glTF 2.0 keyframe animation.

        Each entry in `channels` must provide:
          - `node`: target node index (int)
          - `path`: "translation", "rotation", or "scale"
          - `values`: sequence of len(times) tuples (3 floats for translation/scale, 4 for rotation)
          - `interpolation`: optional ("LINEAR" default, or "STEP")
        """
        if not times:
            raise ValueError("Animation times must not be empty")
        if not channels:
            raise ValueError("Animation must have at least one channel")

        t_floats = [float(t) for t in times]
        time_bytes = bytearray()
        for t in t_floats:
            time_bytes.extend(struct.pack("<f", t))

        time_view = self._add_buffer_view(bytes(time_bytes), target=None)
        time_acc = len(self.accessors)
        self.accessors.append({
            "bufferView": time_view,
            "byteOffset": 0,
            "componentType": 5126,  # FLOAT
            "count": len(t_floats),
            "type": "SCALAR",
            "min": [min(t_floats)],
            "max": [max(t_floats)],
        })

        samplers: list[dict[str, Any]] = []
        gltf_channels: list[dict[str, Any]] = []

        for ch in channels:
            node_idx = int(ch["node"])
            if not (0 <= node_idx < len(self.nodes)):
                raise ValueError(f"Animation target node out of range: {node_idx}")
            path = str(ch["path"])
            if path not in ("translation", "rotation", "scale"):
                raise ValueError(f"Unsupported animation channel path: {path}")
            vals = ch["values"]
            if len(vals) != len(t_floats):
                raise ValueError(
                    f"Channel '{path}' for node {node_idx} has {len(vals)} values, expected {len(t_floats)}"
                )

            val_bytes = bytearray()
            if path == "rotation":
                acc_type = "VEC4"
                for v in vals:
                    qx, qy, qz, qw = float(v[0]), float(v[1]), float(v[2]), float(v[3])
                    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
                    if n > 1e-8:
                        qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
                    else:
                        qx, qy, qz, qw = 0.0, 0.0, 0.0, 1.0
                    val_bytes.extend(struct.pack("<ffff", qx, qy, qz, qw))
            else:
                acc_type = "VEC3"
                for v in vals:
                    val_bytes.extend(struct.pack("<fff", float(v[0]), float(v[1]), float(v[2])))

            val_view = self._add_buffer_view(bytes(val_bytes), target=None)
            val_acc = len(self.accessors)
            self.accessors.append({
                "bufferView": val_view,
                "byteOffset": 0,
                "componentType": 5126,  # FLOAT
                "count": len(vals),
                "type": acc_type,
            })

            sampler_idx = len(samplers)
            samplers.append({
                "input": time_acc,
                "interpolation": ch.get("interpolation", "LINEAR"),
                "output": val_acc,
            })
            gltf_channels.append({
                "sampler": sampler_idx,
                "target": {
                    "node": node_idx,
                    "path": path,
                },
            })

        anim_idx = len(self.animations)
        self.animations.append({
            "name": name,
            "samplers": samplers,
            "channels": gltf_channels,
        })
        return anim_idx

    def add_mesh(
        self,
        positions: list[tuple[float, float, float]],
        indices: Optional[list[int]] = None,
        normals: Optional[list[tuple[float, float, float]]] = None,
        uvs: Optional[list[tuple[float, float]]] = None,
        colors: Optional[list[tuple[float, ...]]] = None,
        joints: Optional[Sequence[Sequence[int]]] = None,
        weights: Optional[Sequence[Sequence[float]]] = None,
        material_index: Optional[int] = None,
        name: str = "ChibiMesh",
        offset: Optional[tuple[float, float, float]] = None,
        skin_index: Optional[int] = None,
        parent_node: Optional[int] = None,
        node_translation: Optional[Sequence[float]] = None,
        node_rotation: Optional[Sequence[float]] = None,
        node_scale: Optional[Sequence[float]] = None,
    ) -> int:
        """
        Encodes a 3D submesh with positions, triangle indices, normals, UVs,
        vertex colors, and optional skeletal skinning attributes (JOINTS_0 / WEIGHTS_0).
        """
        if offset is not None:
            ox, oy, oz = offset
            positions = [(p[0] + ox, p[1] + oy, p[2] + oz) for p in positions]

        attributes = {}

        # 1. POSITIONS (Vec3, Float32)
        pos_bytes = bytearray()
        if positions:
            min_pos = [float("inf")] * 3
            max_pos = [float("-inf")] * 3
            for p in positions:
                pos_bytes.extend(struct.pack("<fff", p[0], p[1], p[2]))
                for i in range(3):
                    min_pos[i] = min(min_pos[i], p[i])
                    max_pos[i] = max(max_pos[i], p[i])
        else:
            min_pos = [0.0, 0.0, 0.0]
            max_pos = [0.0, 0.0, 0.0]

        pos_view = self._add_buffer_view(bytes(pos_bytes), target=34962)  # ARRAY_BUFFER
        pos_acc = len(self.accessors)
        self.accessors.append({
            "bufferView": pos_view,
            "byteOffset": 0,
            "componentType": 5126,  # FLOAT
            "count": len(positions),
            "type": "VEC3",
            "min": min_pos,
            "max": max_pos,
        })
        attributes["POSITION"] = pos_acc

        # 2. NORMALS (Vec3, Float32)
        if normals and len(normals) == len(positions):
            norm_bytes = bytearray()
            for n in normals:
                norm_bytes.extend(struct.pack("<fff", n[0], n[1], n[2]))
            norm_view = self._add_buffer_view(bytes(norm_bytes), target=34962)
            norm_acc = len(self.accessors)
            self.accessors.append({
                "bufferView": norm_view,
                "byteOffset": 0,
                "componentType": 5126,
                "count": len(normals),
                "type": "VEC3",
            })
            attributes["NORMAL"] = norm_acc

        # 3. TEXCOORD_0 / UVs (Vec2, Float32)
        if uvs and len(uvs) == len(positions):
            uv_bytes = bytearray()
            for uv in uvs:
                uv_bytes.extend(struct.pack("<ff", uv[0], uv[1]))
            uv_view = self._add_buffer_view(bytes(uv_bytes), target=34962)
            uv_acc = len(self.accessors)
            self.accessors.append({
                "bufferView": uv_view,
                "byteOffset": 0,
                "componentType": 5126,
                "count": len(uvs),
                "type": "VEC2",
            })
            attributes["TEXCOORD_0"] = uv_acc

        # 4. COLOR_0 (Vec3 or Vec4, Float32)
        if colors and len(colors) == len(positions):
            color_bytes = bytearray()
            is_vec4 = len(colors[0]) >= 4 if colors else True
            for c in colors:
                if is_vec4:
                    color_bytes.extend(struct.pack("<ffff", c[0], c[1], c[2], c[3]))
                else:
                    color_bytes.extend(struct.pack("<fff", c[0], c[1], c[2]))
            color_view = self._add_buffer_view(bytes(color_bytes), target=34962)
            color_acc = len(self.accessors)
            self.accessors.append({
                "bufferView": color_view,
                "byteOffset": 0,
                "componentType": 5126,
                "count": len(colors),
                "type": "VEC4" if is_vec4 else "VEC3",
            })
            attributes["COLOR_0"] = color_acc

        # 4b. JOINTS_0 (Vec4, UNSIGNED_SHORT) & WEIGHTS_0 (Vec4, FLOAT) for skinned meshes
        if joints is not None and weights is not None and len(joints) == len(positions) and len(weights) == len(positions):
            joints_bytes = bytearray()
            weights_bytes = bytearray()
            for j4, w4 in zip(joints, weights):
                j0, j1, j2, j3 = int(j4[0]), int(j4[1]), int(j4[2]), int(j4[3])
                w0, w1, w2, w3 = float(w4[0]), float(w4[1]), float(w4[2]), float(w4[3])
                w_sum = w0 + w1 + w2 + w3
                if w_sum > 1e-8:
                    w0, w1, w2, w3 = w0 / w_sum, w1 / w_sum, w2 / w_sum, w3 / w_sum
                else:
                    w0, w1, w2, w3 = 1.0, 0.0, 0.0, 0.0
                    j0, j1, j2, j3 = 0, 0, 0, 0
                joints_bytes.extend(struct.pack("<HHHH", j0, j1, j2, j3))
                weights_bytes.extend(struct.pack("<ffff", w0, w1, w2, w3))

            joints_view = self._add_buffer_view(bytes(joints_bytes), target=34962)
            joints_acc = len(self.accessors)
            self.accessors.append({
                "bufferView": joints_view,
                "byteOffset": 0,
                "componentType": 5123,  # UNSIGNED_SHORT
                "count": len(joints),
                "type": "VEC4",
            })
            attributes["JOINTS_0"] = joints_acc

            weights_view = self._add_buffer_view(bytes(weights_bytes), target=34962)
            weights_acc = len(self.accessors)
            self.accessors.append({
                "bufferView": weights_view,
                "byteOffset": 0,
                "componentType": 5126,  # FLOAT
                "count": len(weights),
                "type": "VEC4",
            })
            attributes["WEIGHTS_0"] = weights_acc

        primitive = {
            "attributes": attributes,
            "mode": 4,  # TRIANGLES
        }

        # 5. INDICES (Triangles)
        if indices is not None:
            max_idx = max(indices) if indices else 0
            use_uint32 = max_idx > 65535
            idx_bytes = bytearray()
            if use_uint32:
                for idx in indices:
                    idx_bytes.extend(struct.pack("<I", idx))
                component_type = 5125  # UNSIGNED_INT
            else:
                for idx in indices:
                    idx_bytes.extend(struct.pack("<H", idx))
                component_type = 5123  # UNSIGNED_SHORT

            idx_view = self._add_buffer_view(bytes(idx_bytes), target=34963)  # ELEMENT_ARRAY_BUFFER
            idx_acc = len(self.accessors)
            self.accessors.append({
                "bufferView": idx_view,
                "byteOffset": 0,
                "componentType": component_type,
                "count": len(indices),
                "type": "SCALAR",
            })
            primitive["indices"] = idx_acc

        if material_index is not None and 0 <= material_index < len(self.materials):
            primitive["material"] = material_index

        mesh_idx = len(self.meshes)
        self.meshes.append({
            "name": name,
            "primitives": [primitive],
        })

        return self.add_node(
            name=name,
            translation=node_translation,
            rotation=node_rotation,
            scale=node_scale,
            parent_node=parent_node,
            mesh=mesh_idx,
            skin=skin_index,
        )

    def export_glb(self, output_path: Union[str, Path]) -> Path:
        """Compiles the full binary glTF (.glb) container and saves to disk."""
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)

        # 1. Pad BIN chunk to 4-byte boundary with null bytes (0x00) first
        # glTF 2.0 requires buffer.byteLength >= 1
        if len(self.bin_buffer) == 0:
            self.bin_buffer.extend(b"\x00" * 4)
        self._pad_buffer(4)
        bin_length = len(self.bin_buffer)

        gltf_dict = {
            "asset": {
                "version": "2.0",
                "generator": "uma-chibi-pipeline (lunizura)",
            },
            "scene": 0,
            "scenes": [
                {
                    "name": self.model_name,
                    "nodes": list(self._root_nodes),
                }
            ],
            "nodes": self.nodes,
            "meshes": self.meshes,
            "accessors": self.accessors,
            "bufferViews": self.buffer_views,
            "buffers": [{"byteLength": bin_length}],
        }

        if self.skins:
            gltf_dict["skins"] = self.skins
        if self.animations:
            gltf_dict["animations"] = self.animations
        if self.materials:
            gltf_dict["materials"] = self.materials
        if self.textures:
            gltf_dict["textures"] = self.textures
        if self.images:
            gltf_dict["images"] = self.images
        if self.samplers:
            gltf_dict["samplers"] = self.samplers

        # 2. Encode JSON chunk
        json_bytes = json.dumps(gltf_dict, separators=(",", ":")).encode("utf-8")
        # Pad JSON to 4-byte boundary with spaces (0x20)
        json_remainder = len(json_bytes) % 4
        if json_remainder > 0:
            json_bytes += b" " * (4 - json_remainder)
        json_length = len(json_bytes)

        # 3. Compute Total .glb file size (12 header + 8 json header + json_len + 8 bin header + bin_len)
        total_size = 12 + 8 + json_length + 8 + bin_length

        with open(out, "wb") as f:
            # Header
            f.write(struct.pack("<4sII", b"glTF", 2, total_size))
            # JSON Chunk
            f.write(struct.pack("<II", json_length, 0x4E4F534A))  # 'JSON'
            f.write(json_bytes)
            # BIN Chunk
            f.write(struct.pack("<II", bin_length, 0x004E4942))  # 'BIN\0'
            f.write(self.bin_buffer)

        return out
