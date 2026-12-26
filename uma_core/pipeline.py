"""
pipeline.py - End-to-End Modular Umamusume Chibi 3D Asset Extraction Pipeline.

Coordinates database lookups, AES-256-CBC / 88-byte XOR decryption, UnityPy asset
deserialization, and binary glTF 2.0 generation for modular (Head, Body, Face, Tail)
3D character models with skeletal alignment and multi-material facial expression mapping.
"""

from __future__ import annotations

import io
import re
from pathlib import Path
from typing import Optional, Dict, List, Sequence, Tuple, Callable
import numpy as np
from PIL import Image
import UnityPy

from .meta_reader import MetaDatabase, AssetRecord
from .asset_decryptor import AssetDecryptor
from .mesh_processor import MeshProcessor
from .gltf_exporter import GLTFBuilder
from .rig_extractor import (
    AnimationClipData,
    SkeletonData,
    SkinnedMeshData,
    build_bone_hash_map,
    decompose_trs_mat4,
    extract_animation_clip_from_env,
    extract_skeleton_and_meshes_from_env,
    unity_to_gltf_indices,
    unity_to_gltf_mat4,
    unity_to_gltf_normals,
    unity_to_gltf_pos,
    unity_to_gltf_positions,
    unity_to_gltf_rot,
    unity_to_gltf_uvs,
)


class ChibiPipeline:
    """
    Orchestrates extraction of modular Umamusume Chibi models from local game files.
    """

    # Anatomical bone offsets derived from the Umamusume Chibi skeleton hierarchy
    ATTACHMENT_OFFSETS = {
        "body": (0.0, 0.0, 0.0),
        "hair": (0.0, 0.4963, -0.0151),  # Neck joint
        "face": (0.0, 0.4963, -0.0151),  # Neck joint
        "tail": (0.0, 0.3053, -0.1176),  # Tail_Ctrl / Hip joint
    }

    def __init__(
        self,
        meta_path: Optional[Path | str] = None,
        data_root: Optional[Path | str] = None,
    ):
        self.meta_db = MetaDatabase(meta_path=meta_path)
        if data_root:
            self.data_root = Path(data_root)
        else:
            meta_parent = self.meta_db.meta_path.parent
            if (meta_parent / "dat").exists() or meta_parent.exists():
                self.data_root = meta_parent
            else:
                self.data_root = Path(
                    r"D:\SteamLibrary\steamapps\common\UmamusumePrettyDerby\UmamusumePrettyDerby_Data\Persistent"
                )

    def extract_bundle_assets(
        self, record: AssetRecord
    ) -> Tuple[List[Tuple[str, str]], List[Tuple[str, Image.Image]]]:
        """
        Decrypts an asset bundle and extracts its constituent Mesh (OBJ strings)
        and Texture2D (PIL Images) components.
        """
        bundle_file = record.get_bundle_file(self.data_root)
        if not bundle_file.exists():
            raise FileNotFoundError(f"Asset bundle file missing on disk: {bundle_file}")

        decrypted_bytes = AssetDecryptor.decrypt_file(bundle_file, record.key)
        env = UnityPy.load(io.BytesIO(decrypted_bytes))

        meshes: List[Tuple[str, str]] = []
        textures: List[Tuple[str, Image.Image]] = []

        for obj in env.objects:
            if obj.type.name == "Mesh":
                m = obj.read()
                name = getattr(m, "m_Name", "Mesh")
                obj_str = m.export()
                if obj_str:
                    meshes.append((name, obj_str))
            elif obj.type.name == "Texture2D":
                t = obj.read()
                name = getattr(t, "m_Name", "Texture")
                try:
                    img = t.image
                    if img:
                        textures.append((name, img))
                except Exception:
                    pass

        return meshes, textures

    def extract_rigged_bundle(
        self, record: AssetRecord
    ) -> Tuple[SkeletonData, List[SkinnedMeshData], List[Tuple[str, Image.Image]]]:
        """
        Decrypts an asset bundle and extracts its full Transform skeleton,
        skinned/static Unity meshes (with m_BindPose & bone weights), and textures.
        """
        bundle_file = record.get_bundle_file(self.data_root)
        if not bundle_file.exists():
            raise FileNotFoundError(f"Asset bundle file missing on disk: {bundle_file}")

        decrypted_bytes = AssetDecryptor.decrypt_file(bundle_file, record.key)
        env = UnityPy.load(io.BytesIO(decrypted_bytes))
        return extract_skeleton_and_meshes_from_env(env)

    def extract_animation_clip(
        self,
        record: AssetRecord,
        hash_to_path: Dict[int, str],
        fps: int = 24,
    ) -> Optional[AnimationClipData]:
        """Decrypts an animation bundle and decodes its Unity AnimationClip."""
        bundle_file = record.get_bundle_file(self.data_root)
        if not bundle_file.exists():
            raise FileNotFoundError(f"Animation bundle file missing on disk: {bundle_file}")

        decrypted_bytes = AssetDecryptor.decrypt_file(bundle_file, record.key)
        env = UnityPy.load(io.BytesIO(decrypted_bytes))
        return extract_animation_clip_from_env(env, hash_to_path=hash_to_path, fps=fps)

    def list_animations(self, filter_text: Optional[str] = None) -> List[AssetRecord]:
        """Lists available in-game chibi AnimationClip asset bundles from the meta DB."""
        pattern = "%3d/motion/mini/%"
        if filter_text:
            clean = filter_text.strip()
            if any(c in clean for c in "%*?;'\""):
                raise ValueError(f"Invalid animation filter: '{filter_text}'")
            pattern = f"%3d/motion/mini/%{clean}%"
        with self.meta_db as db:
            return db.find_assets(pattern)

    def resolve_animation_record(self, db: MetaDatabase, anim_query: str) -> AssetRecord:
        """
        Resolves a user animation query (full path or short clip name such as 'dance01_loop')
        to the best matching AssetRecord, strictly prioritizing chibi ('3d/motion/mini/')
        bundles and locally present files over full-size character motions.
        """
        q = str(anim_query).strip()
        if not q or any(c in q for c in "%*?;'\""):
            raise ValueError(f"Invalid animation query: '{anim_query}'")
        anim_recs = db.find_assets(f"%{q}%")
        if not anim_recs:
            raise ValueError(f"AnimationClip '{anim_query}' not found in metadata database.")

        q_lower = q.lower()
        data_root = getattr(self, "data_root", None)

        def rank(rec: AssetRecord) -> Tuple[int, int, int, str]:
            name_l = rec.name.lower()
            is_mini = "3d/motion/mini/" in name_l
            is_motion = "3d/motion/" in name_l
            exact_full = name_l == q_lower
            exact_leaf = name_l.endswith(f"/{q_lower}")

            if exact_full:
                tier = 0
            elif is_mini and exact_leaf:
                tier = 1
            elif is_mini:
                tier = 2
            elif is_motion and exact_leaf:
                tier = 3
            elif is_motion:
                tier = 4
            else:
                tier = 5

            exists_rank = 0
            if data_root is not None:
                try:
                    exists_rank = 0 if rec.get_bundle_file(data_root).exists() else 1
                except Exception:
                    exists_rank = 1

            return (tier, exists_rank, len(rec.name), rec.name)

        return min(anim_recs, key=rank)

    def compile_rigged_glb(
        self,
        skeleton: SkeletonData,
        body_meshes: List[SkinnedMeshData],
        body_textures: List[Tuple[str, Image.Image]],
        output_path: Path,
        model_name: str,
        hair_meshes: Optional[List[Tuple[str, str]]] = None,
        hair_textures: Optional[List[Tuple[str, Image.Image]]] = None,
        face_meshes: Optional[List[Tuple[str, str]]] = None,
        face_tex_map: Optional[Dict[str, Image.Image]] = None,
        tail_meshes: Optional[List[Tuple[str, str]]] = None,
        tail_textures: Optional[List[Tuple[str, Image.Image]]] = None,
        clips: Optional[List[AnimationClipData]] = None,
    ) -> Path:
        """
        Compiles a rigged, optionally animated glTF 2.0 (.glb) with:
        - Full Transform joint hierarchy converted from Unity LH to glTF RH
        - Skinned body mesh with JOINTS_0, WEIGHTS_0, and inverseBindMatrices
        - Hair/Face/Tail submeshes rigidly parented to Head/Neck and Tail_Ctrl bones
        - Embedded Unity AnimationClips as glTF 2.0 animation tracks
        """
        builder = GLTFBuilder(model_name)

        # 1. Build bone node hierarchy in topological parent-first order
        bone_node_map: Dict[str, int] = {}
        for path, bone in skeleton.bones.items():
            parent_idx = bone_node_map.get(bone.parent) if bone.parent else None
            node_idx = builder.add_node(
                name=bone.name,
                translation=unity_to_gltf_pos(bone.local_pos),
                rotation=unity_to_gltf_rot(bone.local_rot),
                scale=bone.local_scale,
                parent_node=parent_idx,
            )
            bone_node_map[path] = node_idx

        def _resolve_skin_root(bone_paths: List[str]) -> Optional[int]:
            if bone_paths and bone_paths[0] in skeleton.bones:
                cur = bone_paths[0]
                seen = set()
                while cur not in seen:
                    seen.add(cur)
                    parent_p = skeleton.bones[cur].parent
                    if parent_p and parent_p in skeleton.bones:
                        cur = parent_p
                    else:
                        break
                if cur in bone_node_map:
                    return bone_node_map[cur]
            return (
                bone_node_map[skeleton.root_paths[0]]
                if skeleton.root_paths and skeleton.root_paths[0] in bone_node_map
                else None
            )

        # 2. Add Body mesh(es) with glTF skinning
        body_mat_idx = None
        if body_textures:
            b_diff = next(
                (img for name, img in body_textures if "diff" in name.lower()),
                body_textures[0][1],
            )
            body_mat_idx = builder.add_texture_png(
                MeshProcessor.pil_image_to_png_bytes(b_diff), name="Body_Mat"
            )

        for sm in body_meshes:
            if len(sm.positions) == 0 or len(sm.indices) == 0:
                continue
            skin_idx = None
            joints_attr = None
            weights_attr = None
            if sm.is_skinned and all(p in bone_node_map for p in sm.bone_paths):
                joint_nodes = [bone_node_map[p] for p in sm.bone_paths]
                gltf_ibms = [unity_to_gltf_mat4(bp) for bp in sm.bindposes]
                skin_idx = builder.add_skin(
                    joint_nodes=joint_nodes,
                    inverse_bind_matrices=gltf_ibms,
                    skeleton_root=_resolve_skin_root(sm.bone_paths),
                    name=f"{sm.name}_Skin",
                )
                joints_attr = sm.bone_indices.tolist()
                weights_attr = sm.weights.tolist()

            builder.add_mesh(
                positions=unity_to_gltf_positions(sm.positions),
                indices=unity_to_gltf_indices(sm.indices),
                normals=unity_to_gltf_normals(sm.normals),
                uvs=unity_to_gltf_uvs(sm.uvs),
                joints=joints_attr,
                weights=weights_attr,
                material_index=body_mat_idx,
                name=f"Body_{sm.name}",
                skin_index=skin_idx,
            )

        # 3. Resolve head/neck and tail attachment bones (compensating for any rest bone rotation)
        def _rigid_attach_trs(
            parent_rest_world: np.ndarray,
            target_world_pos: Sequence[float],
        ) -> Tuple[Tuple[float, float, float], Tuple[float, float, float, float]]:
            target_mat = np.eye(4, dtype=np.float64)
            target_mat[0, 3] = float(target_world_pos[0])
            target_mat[1, 3] = float(target_world_pos[1])
            target_mat[2, 3] = float(target_world_pos[2])
            try:
                local_mat = np.linalg.inv(parent_rest_world) @ target_mat
                loc_pos, loc_rot, _ = decompose_trs_mat4(local_mat)
            except np.linalg.LinAlgError:
                delta = target_mat[:3, 3] - parent_rest_world[:3, 3]
                loc_pos = (float(delta[0]), float(delta[1]), float(delta[2]))
                loc_rot = (0.0, 0.0, 0.0, 1.0)
            return unity_to_gltf_pos(loc_pos), unity_to_gltf_rot(loc_rot)

        head_bone_path = next((p for p in skeleton.bones if p.endswith("/Head") or p == "Head"), None)
        neck_bone_path = next((p for p in skeleton.bones if p.endswith("/Neck") or p == "Neck"), None)
        tail_bone_path = next((p for p in skeleton.bones if p.endswith("/Tail_Ctrl") or p == "Tail_Ctrl"), None)
        hip_bone_path = next((p for p in skeleton.bones if p.endswith("/Hip") or p == "Hip"), None)

        head_parent_node = None
        head_local_translation = None
        head_local_rotation = None
        head_static_offset = None
        if head_bone_path and neck_bone_path:
            # Parent to Head so head rotations move Hair & Face, offset back to Neck rest position
            head_parent_node = bone_node_map[head_bone_path]
            head_local_translation, head_local_rotation = _rigid_attach_trs(
                skeleton.bones[head_bone_path].rest_world,
                skeleton.bones[neck_bone_path].rest_world[:3, 3],
            )
        elif neck_bone_path:
            head_parent_node = bone_node_map[neck_bone_path]
            head_local_translation, head_local_rotation = _rigid_attach_trs(
                skeleton.bones[neck_bone_path].rest_world,
                skeleton.bones[neck_bone_path].rest_world[:3, 3],
            )
        else:
            head_static_offset = self.ATTACHMENT_OFFSETS["hair"]

        tail_parent_node = None
        tail_local_translation = None
        tail_local_rotation = None
        tail_static_offset = None
        if tail_bone_path:
            tail_parent_node = bone_node_map[tail_bone_path]
            tail_local_translation, tail_local_rotation = _rigid_attach_trs(
                skeleton.bones[tail_bone_path].rest_world,
                skeleton.bones[tail_bone_path].rest_world[:3, 3],
            )
        elif hip_bone_path:
            tail_parent_node = bone_node_map[hip_bone_path]
            tail_local_translation, tail_local_rotation = _rigid_attach_trs(
                skeleton.bones[hip_bone_path].rest_world,
                self.ATTACHMENT_OFFSETS["tail"],
            )
        else:
            tail_static_offset = self.ATTACHMENT_OFFSETS["tail"]

        # 4. Attach Tail
        if tail_meshes:
            tail_mat_idx = None
            if tail_textures:
                t_diff = next(
                    (img for name, img in tail_textures if "diff" in name.lower()),
                    tail_textures[0][1],
                )
                tail_mat_idx = builder.add_texture_png(
                    MeshProcessor.pil_image_to_png_bytes(t_diff), name="Tail_Mat"
                )
            for t_name, t_obj in tail_meshes:
                t_data = MeshProcessor.parse_obj_string(t_obj, name=f"Tail_{t_name}")
                if t_data.vertex_count > 0 and len(t_data.indices) > 0:
                    builder.add_mesh(
                        positions=t_data.positions,
                        indices=t_data.indices,
                        normals=t_data.normals,
                        uvs=t_data.uvs,
                        material_index=tail_mat_idx,
                        name=f"Tail_{t_name}",
                        offset=tail_static_offset,
                        parent_node=tail_parent_node,
                        node_translation=tail_local_translation,
                        node_rotation=tail_local_rotation,
                    )

        # 5. Attach Hair
        if hair_meshes:
            hair_mat_idx = None
            if hair_textures:
                h_diff = next(
                    (img for name, img in hair_textures if "diff" in name.lower()),
                    hair_textures[0][1],
                )
                hair_mat_idx = builder.add_texture_png(
                    MeshProcessor.pil_image_to_png_bytes(h_diff), name="Hair_Mat"
                )
            for h_name, h_obj in hair_meshes:
                h_data = MeshProcessor.parse_obj_string(h_obj, name=f"Hair_{h_name}")
                if h_data.vertex_count > 0 and len(h_data.indices) > 0:
                    builder.add_mesh(
                        positions=h_data.positions,
                        indices=h_data.indices,
                        normals=h_data.normals,
                        uvs=h_data.uvs,
                        material_index=hair_mat_idx,
                        name=f"Hair_{h_name}",
                        offset=head_static_offset,
                        parent_node=head_parent_node,
                        node_translation=head_local_translation,
                        node_rotation=head_local_rotation,
                    )

        # 6. Attach Face with multi-material expression mapping
        if face_meshes:
            face_mat_cache: Dict[str, Optional[int]] = {}
            face_tex_lookup = face_tex_map or {}
            for f_name, f_obj in face_meshes:
                f_data = MeshProcessor.parse_obj_string(f_obj, name=f"Face_{f_name}")
                if f_data.vertex_count == 0 or len(f_data.indices) == 0:
                    continue
                lower_f = f_name.lower()
                feat_k = "face"
                alpha_m = "OPAQUE"
                if "eye" in lower_f:
                    feat_k = "eye"
                    alpha_m = "BLEND"
                elif "mayu" in lower_f:
                    feat_k = "mayu"
                    alpha_m = "BLEND"
                elif "mouth" in lower_f:
                    feat_k = "mouth"
                    alpha_m = "BLEND"
                elif "cheek" in lower_f:
                    feat_k = "cheek"
                    alpha_m = "BLEND"

                if feat_k not in face_mat_cache:
                    tex_im = face_tex_lookup.get(feat_k)
                    if tex_im:
                        face_mat_cache[feat_k] = builder.add_texture_png(
                            MeshProcessor.pil_image_to_png_bytes(tex_im),
                            name=f"Face_{feat_k.capitalize()}",
                            alpha_mode=alpha_m,
                        )
                    else:
                        face_mat_cache[feat_k] = None

                builder.add_mesh(
                    positions=f_data.positions,
                    indices=f_data.indices,
                    normals=f_data.normals,
                    uvs=f_data.uvs,
                    material_index=face_mat_cache.get(feat_k),
                    name=f"Face_{f_name}",
                    offset=head_static_offset,
                    parent_node=head_parent_node,
                    node_translation=head_local_translation,
                    node_rotation=head_local_rotation,
                )

        # 7. Embed AnimationClips
        for clip in clips or []:
            anim_channels: List[Dict[str, object]] = []
            for bone_path, track in clip.tracks.items():
                if bone_path not in bone_node_map:
                    continue
                node_idx = bone_node_map[bone_path]
                if "pos" in track:
                    anim_channels.append({
                        "node": node_idx,
                        "path": "translation",
                        "values": [unity_to_gltf_pos(p) for p in track["pos"]],
                    })
                if "rot" in track:
                    anim_channels.append({
                        "node": node_idx,
                        "path": "rotation",
                        "values": [unity_to_gltf_rot(q) for q in track["rot"]],
                    })
                if "scale" in track:
                    anim_channels.append({
                        "node": node_idx,
                        "path": "scale",
                        "values": [tuple(float(v) for v in s) for s in track["scale"]],
                    })
            if anim_channels and clip.times:
                builder.add_animation(name=clip.name, times=clip.times, channels=anim_channels)

        return builder.export_glb(output_path)

    def compile_modular_glb(
        self,
        mesh_objs: List[Tuple[str, str]],
        textures: List[Tuple[str, Image.Image]],
        output_path: Path,
        model_name: str,
        offset: Optional[Tuple[float, float, float]] = None,
        alpha_mode: str = "OPAQUE",
    ) -> Path:
        """
        Takes raw OBJ mesh strings and PIL images and compiles a self-contained GLB.
        """
        builder = GLTFBuilder(model_name)

        # 1. Embed primary texture if available
        mat_idx = None
        if textures:
            diff_tex = next((img for name, img in textures if "diff" in name.lower()), textures[0][1])
            png_bytes = MeshProcessor.pil_image_to_png_bytes(diff_tex)
            mat_idx = builder.add_texture_png(png_bytes, name=f"{model_name}_Mat", alpha_mode=alpha_mode)

        # 2. Add each submesh
        for mesh_name, obj_str in mesh_objs:
            mesh_data = MeshProcessor.parse_obj_string(obj_str, name=mesh_name)
            if mesh_data.vertex_count > 0 and len(mesh_data.indices) > 0:
                builder.add_mesh(
                    positions=mesh_data.positions,
                    indices=mesh_data.indices,
                    normals=mesh_data.normals,
                    uvs=mesh_data.uvs,
                    material_index=mat_idx,
                    name=mesh_name,
                    offset=offset,
                )

        return builder.export_glb(output_path)

    def compile_face_glb(
        self,
        face_meshes: List[Tuple[str, str]],
        face_textures: Dict[str, Image.Image],
        output_path: Path,
        model_name: str,
        offset: Optional[Tuple[float, float, float]] = None,
    ) -> Path:
        """
        Compiles face geometry with separated materials and alpha blending for
        eyes, eyebrows, cheeks, and mouth expressions.
        """
        builder = GLTFBuilder(model_name)
        mat_cache: Dict[str, Optional[int]] = {}

        for mesh_name, obj_str in face_meshes:
            m_data = MeshProcessor.parse_obj_string(obj_str, name=mesh_name)
            if m_data.vertex_count == 0 or len(m_data.indices) == 0:
                continue

            lower_name = mesh_name.lower()
            feat_key = "face"
            alpha_mode = "OPAQUE"
            if "eye" in lower_name:
                feat_key = "eye"
                alpha_mode = "BLEND"
            elif "mayu" in lower_name:
                feat_key = "mayu"
                alpha_mode = "BLEND"
            elif "mouth" in lower_name:
                feat_key = "mouth"
                alpha_mode = "BLEND"
            elif "cheek" in lower_name:
                feat_key = "cheek"
                alpha_mode = "BLEND"

            if feat_key not in mat_cache:
                tex_img = face_textures.get(feat_key)
                if tex_img:
                    png_bytes = MeshProcessor.pil_image_to_png_bytes(tex_img)
                    mat_cache[feat_key] = builder.add_texture_png(
                        png_bytes, name=f"Face_{feat_key.capitalize()}", alpha_mode=alpha_mode
                    )
                else:
                    mat_cache[feat_key] = None

            builder.add_mesh(
                positions=m_data.positions,
                indices=m_data.indices,
                normals=m_data.normals,
                uvs=m_data.uvs,
                material_index=mat_cache.get(feat_key),
                name=mesh_name,
                offset=offset,
            )

        return builder.export_glb(output_path)

    def extract_character(
        self,
        chara_id: str,
        output_dir: Path | str,
        body_id: str = "auto",
        tail_id: str = "0001_00",
        build_assembled: bool = True,
        include_hair: bool = True,
        include_body: bool = True,
        include_face: bool = True,
        include_tail: bool = True,
        rigged: bool = False,
        animations: Optional[List[str]] = None,
        animation_fps: int = 24,
        progress_callback: Optional[Callable[[str, float], None]] = None,
    ) -> Dict[str, Path]:
        """
        Extracts a full modular chibi character set:
        - hair.glb
        - body.glb
        - face.glb (with rendered eyes, eyebrows, cheeks, and mouth)
        - tail.glb
        - assembled.glb (combined full avatar aligned to body skeleton)
        - assembled_rigged.glb (optional: full skeletal rig + in-game AnimationClips)
        """
        chara_str = str(chara_id).strip()
        # Strict allowlist: IDs flow into output paths and SQL LIKE
        # patterns, so reject separators/traversal/wildcards (audit B-L7).
        if not re.fullmatch(r"[A-Za-z0-9_-]+", chara_str):
            raise ValueError(f"Invalid character ID format: '{chara_id}'")
        for _label, _val in (("body_id", body_id), ("tail_id", tail_id)):
            if _val and _val.strip().lower() not in ("auto", "default", "none") \
                    and not re.fullmatch(r"[A-Za-z0-9_-]+", _val.strip()):
                raise ValueError(f"Invalid {_label} format: '{_val}'")

        clean_id = chara_str.lower().replace("mchr", "").replace("-", "_")
        tag_id = clean_id if "_" in clean_id else f"{clean_id}_00"
        base_num = tag_id.split("_")[0]

        # Normalize body_id
        if not body_id or body_id.strip().lower() == "auto":
            is_auto_body = True
            actual_body_id = "auto"
        else:
            is_auto_body = False
            clean_body = body_id.strip().lower().replace("mbdy", "").replace("-", "_")
            if clean_body.isdigit():
                actual_body_id = f"{int(clean_body):04d}_00"
            elif "_" in clean_body:
                b_parts = clean_body.split("_")
                prefix = f"{int(b_parts[0]):04d}" if b_parts[0].isdigit() else b_parts[0]
                actual_body_id = f"{prefix}_{b_parts[1]}"
            else:
                actual_body_id = f"{clean_body}_00"

        # Normalize tail_id
        if not tail_id or tail_id.strip().lower() in ("auto", "default", "none"):
            actual_tail_id = "0001_00"
        else:
            clean_tail = tail_id.strip().lower().replace("mtail", "").replace("-", "_")
            if clean_tail.isdigit():
                actual_tail_id = f"{int(clean_tail):04d}_00"
            elif "_" in clean_tail:
                t_parts = clean_tail.split("_")
                prefix = f"{int(t_parts[0]):04d}" if t_parts[0].isdigit() else t_parts[0]
                actual_tail_id = f"{prefix}_{t_parts[1]}"
            else:
                actual_tail_id = f"{clean_tail}_00"

        out_dir = Path(output_dir) / f"chibi_{tag_id}"
        out_dir.mkdir(parents=True, exist_ok=True)
        results: Dict[str, Path] = {}

        with self.meta_db as db:
            # Resolve body: if 'auto', pick character's signature racewear if available
            if is_auto_body:
                sig_body = [
                    r for r in db.find_assets(f"%mini/body/mbdy{tag_id}%pfb%")
                    if "cloth" not in r.name.lower()
                ]
                actual_body_id = tag_id if sig_body else "0002_00"

            # 1. HAIR
            if progress_callback:
                progress_callback(f"Resolving Hair assets for mchr{tag_id}...", 0.1)

            hair_records = [
                r for r in db.find_assets(f"%mini/head/mchr{tag_id}%pfb%hair%")
                if "cloth" not in r.name.lower()
            ]
            all_hair_mats = db.find_assets(f"%mini/head/mchr{tag_id}%materials%hair%")
            hair_mat_records = [
                r for r in all_hair_mats if "dummycreator" not in r.name.lower()
            ] or all_hair_mats

            if not hair_records and not db.find_assets(f"%mini/body/mbdy{tag_id}%pfb%"):
                raise ValueError(f"Character ID '{chara_id}' not found in metadata database.")

            need_rigged = bool(rigged or animations)
            hair_meshes: List[Tuple[str, str]] = []
            hair_textures: List[Tuple[str, Image.Image]] = []
            if hair_records and (include_hair or build_assembled or need_rigged):
                if progress_callback:
                    progress_callback(f"Decrypting and extracting Hair bundle for mchr{tag_id}...", 0.2)
                hair_meshes, _ = self.extract_bundle_assets(hair_records[0])
                if hair_mat_records:
                    _, hair_textures = self.extract_bundle_assets(hair_mat_records[0])

                if include_hair:
                    results["hair"] = self.compile_modular_glb(
                        hair_meshes, hair_textures, out_dir / "hair.glb", f"Chibi_{tag_id}_Hair"
                    )

            # 2. BODY
            if progress_callback:
                progress_callback(f"Resolving Body assets (mbdy{actual_body_id})...", 0.3)

            body_records = [
                r for r in db.find_assets(f"%mini/body/mbdy{actual_body_id}%pfb%")
                if "cloth" not in r.name.lower()
            ]
            body_tex_records = db.find_assets(f"%mini/body/mbdy{actual_body_id}%diff%")
            if not body_tex_records:
                body_tex_records = db.find_assets(f"%materials/mtl_mbdy{actual_body_id}%")

            body_meshes: List[Tuple[str, str]] = []
            body_textures: List[Tuple[str, Image.Image]] = []
            if body_records and (include_body or build_assembled or need_rigged):
                if progress_callback:
                    progress_callback(f"Decrypting and extracting Body bundle (mbdy{actual_body_id})...", 0.4)
                if include_body or build_assembled:
                    body_meshes, _ = self.extract_bundle_assets(body_records[0])
                if body_tex_records:
                    _, body_textures = self.extract_bundle_assets(body_tex_records[0])

                if include_body:
                    results["body"] = self.compile_modular_glb(
                        body_meshes, body_textures, out_dir / "body.glb", f"Chibi_Body_{actual_body_id}"
                    )

            # 3. FACE & FACIAL EXPRESSIONS
            if progress_callback:
                progress_callback("Resolving Face & Expression assets...", 0.5)

            face_records = [
                r for r in db.find_assets("%mini/head/mchr0001_00/pfb%face0%")
                if "cloth" not in r.name.lower()
            ]

            face_meshes: List[Tuple[str, str]] = []
            face_tex_map: Dict[str, Image.Image] = {}

            if face_records and (include_face or build_assembled or need_rigged):
                if progress_callback:
                    progress_callback("Extracting Face mesh & facial expression textures...", 0.6)
                face_meshes, _ = self.extract_bundle_assets(face_records[0])

                # Query expression textures
                skin_recs = db.find_assets("%mini/head/mchr0001_00%face0_0_diff%")
                eye_recs = db.find_assets(f"%mini/head/mchr{tag_id}%eye_diff%") or db.find_assets(f"%mini/head/mchr{base_num}%eye_diff%")
                mayu_recs = db.find_assets(f"%mini/head/mchr{tag_id}%mayu_diff%") or db.find_assets(f"%mini/head/mchr{base_num}%mayu_diff%")
                mouth_recs = db.find_assets(f"%mini/head/mchr{tag_id}%mouth_diff%") or db.find_assets(f"%mini/head/mchr{base_num}%mouth_diff%")
                cheek_recs = db.find_assets("%mini/head/mchr0001_00%cheek0%")

                for recs, key in [
                    (skin_recs, "face"),
                    (eye_recs, "eye"),
                    (mayu_recs, "mayu"),
                    (mouth_recs, "mouth"),
                    (cheek_recs, "cheek"),
                ]:
                    if recs:
                        _, t_list = self.extract_bundle_assets(recs[0])
                        if t_list:
                            face_tex_map[key] = t_list[0][1]

                if include_face:
                    results["face"] = self.compile_face_glb(
                        face_meshes, face_tex_map, out_dir / "face.glb", "Chibi_Face_Base"
                    )

            # 4. TAIL
            if progress_callback:
                progress_callback(f"Resolving Tail assets (mtail{actual_tail_id})...", 0.7)

            tail_records = [
                r for r in db.find_assets(f"%mini/tail/mtail{actual_tail_id}%pfb_mtail%")
                if "cloth" not in r.name.lower()
            ]
            tail_tex_records = db.find_assets(f"%mini/tail/mtail{actual_tail_id}%{base_num}_diff%")
            if not tail_tex_records:
                tail_tex_records = db.find_assets(f"%mini/tail/mtail{actual_tail_id}%1001_diff%")

            tail_meshes: List[Tuple[str, str]] = []
            tail_textures: List[Tuple[str, Image.Image]] = []
            if tail_records and (include_tail or build_assembled or need_rigged):
                if progress_callback:
                    progress_callback(f"Decrypting and extracting Tail bundle (mtail{actual_tail_id})...", 0.8)
                tail_meshes, _ = self.extract_bundle_assets(tail_records[0])
                if tail_tex_records:
                    _, tail_textures = self.extract_bundle_assets(tail_tex_records[0])

                if include_tail:
                    results["tail"] = self.compile_modular_glb(
                        tail_meshes, tail_textures, out_dir / "tail.glb", f"Chibi_Tail_{actual_tail_id}"
                    )

            # 5. ASSEMBLED (Combined all-in-one GLB with skeletal alignment)
            if build_assembled and hair_meshes and body_meshes:
                if progress_callback:
                    progress_callback("Compiling assembled GLB with bone offsets...", 0.9)
                assembled_builder = GLTFBuilder(f"Chibi_{tag_id}_Assembled")

                # (1) Add Body at origin
                body_mat_idx = None
                if body_textures:
                    b_diff = next((img for name, img in body_textures if "diff" in name.lower()), body_textures[0][1])
                    body_mat_idx = assembled_builder.add_texture_png(
                        MeshProcessor.pil_image_to_png_bytes(b_diff), name="Body_Mat"
                    )
                for b_name, b_obj in body_meshes:
                    b_data = MeshProcessor.parse_obj_string(b_obj, name=f"Body_{b_name}")
                    if b_data.vertex_count > 0 and len(b_data.indices) > 0:
                        assembled_builder.add_mesh(
                            positions=b_data.positions,
                            indices=b_data.indices,
                            normals=b_data.normals,
                            uvs=b_data.uvs,
                            material_index=body_mat_idx,
                            name=f"Body_{b_name}",
                            offset=self.ATTACHMENT_OFFSETS["body"],
                        )

                # (2) Add Tail offset to Tail_Ctrl / Hip bone
                tail_mat_idx = None
                if tail_textures:
                    t_diff = next((img for name, img in tail_textures if "diff" in name.lower()), tail_textures[0][1])
                    tail_mat_idx = assembled_builder.add_texture_png(
                        MeshProcessor.pil_image_to_png_bytes(t_diff), name="Tail_Mat"
                    )
                for t_name, t_obj in tail_meshes:
                    t_data = MeshProcessor.parse_obj_string(t_obj, name=f"Tail_{t_name}")
                    if t_data.vertex_count > 0 and len(t_data.indices) > 0:
                        assembled_builder.add_mesh(
                            positions=t_data.positions,
                            indices=t_data.indices,
                            normals=t_data.normals,
                            uvs=t_data.uvs,
                            material_index=tail_mat_idx,
                            name=f"Tail_{t_name}",
                            offset=self.ATTACHMENT_OFFSETS["tail"],
                        )

                # (3) Add Hair offset to Neck bone
                hair_mat_idx = None
                if hair_textures:
                    h_diff = next((img for name, img in hair_textures if "diff" in name.lower()), hair_textures[0][1])
                    hair_mat_idx = assembled_builder.add_texture_png(
                        MeshProcessor.pil_image_to_png_bytes(h_diff), name="Hair_Mat"
                    )
                for h_name, h_obj in hair_meshes:
                    h_data = MeshProcessor.parse_obj_string(h_obj, name=f"Hair_{h_name}")
                    if h_data.vertex_count > 0 and len(h_data.indices) > 0:
                        assembled_builder.add_mesh(
                            positions=h_data.positions,
                            indices=h_data.indices,
                            normals=h_data.normals,
                            uvs=h_data.uvs,
                            material_index=hair_mat_idx,
                            name=f"Hair_{h_name}",
                            offset=self.ATTACHMENT_OFFSETS["hair"],
                        )

                # (4) Add Face offset to Neck bone with multi-material expression mapping
                face_mat_cache: Dict[str, Optional[int]] = {}
                for f_name, f_obj in face_meshes:
                    f_data = MeshProcessor.parse_obj_string(f_obj, name=f"Face_{f_name}")
                    if f_data.vertex_count == 0 or len(f_data.indices) == 0:
                        continue

                    lower_f = f_name.lower()
                    feat_k = "face"
                    alpha_m = "OPAQUE"
                    if "eye" in lower_f:
                        feat_k = "eye"
                        alpha_m = "BLEND"
                    elif "mayu" in lower_f:
                        feat_k = "mayu"
                        alpha_m = "BLEND"
                    elif "mouth" in lower_f:
                        feat_k = "mouth"
                        alpha_m = "BLEND"
                    elif "cheek" in lower_f:
                        feat_k = "cheek"
                        alpha_m = "BLEND"

                    if feat_k not in face_mat_cache:
                        tex_im = face_tex_map.get(feat_k)
                        if tex_im:
                            png_b = MeshProcessor.pil_image_to_png_bytes(tex_im)
                            face_mat_cache[feat_k] = assembled_builder.add_texture_png(
                                png_b, name=f"Face_{feat_k.capitalize()}", alpha_mode=alpha_m
                            )
                        else:
                            face_mat_cache[feat_k] = None

                    assembled_builder.add_mesh(
                        positions=f_data.positions,
                        indices=f_data.indices,
                        normals=f_data.normals,
                        uvs=f_data.uvs,
                        material_index=face_mat_cache.get(feat_k),
                        name=f"Face_{f_name}",
                        offset=self.ATTACHMENT_OFFSETS["face"],
                    )

                assembled_path = out_dir / "assembled.glb"
                assembled_builder.export_glb(assembled_path)
                results["assembled"] = assembled_path

            # 6. RIGGED & ANIMATED GLB (Optional v1.2.0 skeletal rig + AnimationClips)
            if need_rigged and body_records:
                if progress_callback:
                    progress_callback("Extracting skeletal rig, m_BindPose & bone weights...", 0.92)
                skeleton, skinned_body_meshes, _ = self.extract_rigged_bundle(body_records[0])
                hash_to_path = build_bone_hash_map(list(skeleton.bones.keys()))

                decoded_clips: List[AnimationClipData] = []
                for anim_query in animations or []:
                    chosen_rec = self.resolve_animation_record(db, anim_query)
                    if progress_callback:
                        progress_callback(f"Decoding AnimationClip {chosen_rec.name.split('/')[-1]}...", 0.96)
                    clip = self.extract_animation_clip(chosen_rec, hash_to_path=hash_to_path, fps=animation_fps)
                    if clip is not None:
                        decoded_clips.append(clip)

                rigged_path = out_dir / "assembled_rigged.glb"
                self.compile_rigged_glb(
                    skeleton=skeleton,
                    body_meshes=skinned_body_meshes,
                    body_textures=body_textures,
                    output_path=rigged_path,
                    model_name=f"Chibi_{tag_id}_Rigged",
                    hair_meshes=hair_meshes or None,
                    hair_textures=hair_textures or None,
                    face_meshes=face_meshes or None,
                    face_tex_map=face_tex_map or None,
                    tail_meshes=tail_meshes or None,
                    tail_textures=tail_textures or None,
                    clips=decoded_clips,
                )
                results["rigged"] = rigged_path

        if progress_callback:
            progress_callback(f"Finished extracting {len(results)} GLB files for {tag_id}.", 1.0)

        return results
