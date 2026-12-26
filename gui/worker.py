"""
worker.py - Background thread worker for database scanning and asset extraction.
"""

from __future__ import annotations
import queue
import threading
from pathlib import Path
from typing import List, Optional

from uma_core.meta_reader import MetaDatabase
from uma_core.pipeline import ChibiPipeline
from uma_core.chara_names import get_chara_name


class WorkerTask:
    """Dispatches background tasks communicating via thread-safe queue."""

    def __init__(self, msg_queue: queue.Queue):
        self.queue = msg_queue

    def start_db_scan(self, meta_path: Optional[str | Path] = None) -> threading.Thread:
        thread = threading.Thread(
            target=self._run_db_scan,
            args=(meta_path,),
            daemon=True,
            name="Worker-ScanDB",
        )
        thread.start()
        return thread

    def _run_db_scan(self, meta_path: Optional[str | Path]):
        try:
            self.queue.put(("log", "[*] Initializing encrypted SQLite3MC metadata connection..."))
            db = MetaDatabase(meta_path=meta_path)
            if not db.meta_path.exists():
                raise FileNotFoundError(f"Database file not found at: {db.meta_path}")
            with db:
                resolved_path = str(db.meta_path)
                self.queue.put(("log", f"[*] Authenticated with meta: {resolved_path}"))
                chars = db.get_chibi_characters()
                self.queue.put(("log", f"[OK] Discovered {len(chars)} unique Chibi character models."))
                self.queue.put(("db_loaded", {"characters": chars, "meta_path": resolved_path}))
        except Exception as e:
            self.queue.put(("error", f"Database Scan Failed: {e}"))
            self.queue.put(("db_failed", str(e)))

    def start_extraction(
        self,
        meta_path: Optional[str | Path],
        data_root: Optional[str | Path],
        chara_ids: List[str],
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
    ) -> threading.Thread:
        thread = threading.Thread(
            target=self._run_extraction,
            args=(
                meta_path,
                data_root,
                chara_ids,
                output_dir,
                body_id,
                tail_id,
                build_assembled,
                include_hair,
                include_body,
                include_face,
                include_tail,
                rigged,
                animations,
                animation_fps,
            ),
            daemon=True,
            name="Worker-Extraction",
        )
        thread.start()
        return thread

    def _run_extraction(
        self,
        meta_path: Optional[str | Path],
        data_root: Optional[str | Path],
        chara_ids: List[str],
        output_dir: Path | str,
        body_id: str,
        tail_id: str,
        build_assembled: bool,
        include_hair: bool,
        include_body: bool,
        include_face: bool,
        include_tail: bool,
        rigged: bool = False,
        animations: Optional[List[str]] = None,
        animation_fps: int = 24,
    ):
        total = len(chara_ids)
        out_path = Path(output_dir)
        if total == 0:
            self.queue.put(("error", "No character models selected for extraction."))
            self.queue.put(("all_extracted", {"total": 0, "success": 0, "out_dir": str(out_path)}))
            return

        self.queue.put(("log", f"[*] Starting extraction of {total} character(s) to: {out_path}"))
        self.queue.put(("progress", (0.0, f"Initializing pipeline for {total} character(s)...")))

        success_count = 0
        try:
            try:
                pipeline = ChibiPipeline(meta_path=meta_path, data_root=data_root)
            except Exception as e:
                self.queue.put(("error", f"Pipeline initialization failed: {e}"))
                self.queue.put(("all_extracted", {"total": total, "success": 0, "out_dir": str(out_path)}))
                return

            for idx, cid in enumerate(chara_ids, start=1):
                name = get_chara_name(cid)
                prefix = f"[{idx}/{total}] {name} ({cid})"
                base_fraction = (idx - 1) / total
                step_fraction = 1.0 / total

                self.queue.put(("log", f"[*] {prefix} -> Starting extraction..."))

                def on_progress(desc: str, sub_frac: float):
                    overall_frac = base_fraction + (sub_frac * step_fraction)
                    self.queue.put(("progress", (overall_frac, f"{prefix}: {desc}")))

                try:
                    results = pipeline.extract_character(
                        chara_id=cid,
                        output_dir=out_path,
                        body_id=body_id,
                        tail_id=tail_id,
                        build_assembled=build_assembled,
                        include_hair=include_hair,
                        include_body=include_body,
                        include_face=include_face,
                        include_tail=include_tail,
                        rigged=rigged,
                        animations=animations,
                        animation_fps=animation_fps,
                        progress_callback=on_progress,
                    )
                    success_count += 1
                    files_summary = ", ".join([f"{k}.glb" for k in results.keys()])
                    self.queue.put(
                        ("log", f"[OK] {prefix} successfully compiled: [{files_summary}]")
                    )
                    self.queue.put(("char_extracted", {"id": cid, "results": results}))
                except Exception as e:
                    self.queue.put(("log", f"[ERROR] {prefix} extraction error: {e}"))
                    self.queue.put(("char_failed", {"id": cid, "error": str(e)}))

            self.queue.put(("progress", (1.0, f"Extraction complete: {success_count}/{total} succeeded.")))
            self.queue.put(("all_extracted", {"total": total, "success": success_count, "out_dir": str(out_path)}))
        except Exception as e:
            self.queue.put(("error", f"Unexpected extraction error: {e}"))
            self.queue.put(("all_extracted", {"total": total, "success": success_count, "out_dir": str(out_path)}))
