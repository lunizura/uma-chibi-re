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
from typing import Optional, Dict, List, Tuple, Callable
from PIL import Image
import UnityPy

from .meta_reader import MetaDatabase, AssetRecord
from .asset_decryptor import AssetDecryptor
from .mesh_processor import MeshProcessor
from .gltf_exporter import GLTFBuilder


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
        progress_callback: Optional[Callable[[str, float], None]] = None,
    ) -> Dict[str, Path]:
        """
        Extracts a full modular chibi character set:
        - hair.glb
        - body.glb
        - face.glb (with rendered eyes, eyebrows, cheeks, and mouth)
        - tail.glb
        - assembled.glb (combined full avatar aligned to body skeleton)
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

            hair_meshes: List[Tuple[str, str]] = []
            hair_textures: List[Tuple[str, Image.Image]] = []
            if hair_records and (include_hair or build_assembled):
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
            if body_records and (include_body or build_assembled):
                if progress_callback:
                    progress_callback(f"Decrypting and extracting Body bundle (mbdy{actual_body_id})...", 0.4)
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

            if face_records and (include_face or build_assembled):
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
            if tail_records and (include_tail or build_assembled):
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

        if progress_callback:
            progress_callback(f"Finished extracting {len(results)} GLB files for {tag_id}.", 1.0)

        return results
