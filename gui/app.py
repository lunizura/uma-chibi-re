"""
app.py - Main CustomTkinter Application for Uma Chibi 3D Asset Studio.
"""

from __future__ import annotations

import os
import queue
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Set, Any

import customtkinter as ctk

from uma_core.chara_names import get_chara_name
from uma_core.meta_reader import MetaDatabase
from gui.theme import (
    COLOR_BG_DARK,
    COLOR_CARD_BG,
    COLOR_CARD_BORDER,
    COLOR_CARD_HOVER,
    COLOR_ACCENT_PRIMARY,
    COLOR_ACCENT_HOVER,
    COLOR_ACCENT_CYAN,
    COLOR_SUCCESS,
    COLOR_WARNING,
    COLOR_DANGER,
    COLOR_TEXT_PRIMARY,
    COLOR_TEXT_MUTED,
    COLOR_LOG_BG,
    apply_windows_dark_mode,
    get_resource_path,
)
from gui.worker import WorkerTask


class UmaChibiStudioApp(ctk.CTk):
    """Modern Desktop GUI for browsing, inspecting, and extracting Uma Chibi 3D models."""

    def __init__(
        self,
        meta_path: Optional[str | Path] = None,
        data_root: Optional[str | Path] = None,
    ):
        super().__init__()

        # Window configuration
        self.title("Uma Chibi 3D Asset Studio - Reverse Engineering & glTF Pipeline")
        self.geometry("1180x800")
        self.minsize(980, 680)

        # Set application icon if available
        icon_path = get_resource_path("assets/app_icon.ico")
        if icon_path.exists():
            try:
                self.iconbitmap(str(icon_path))
            except Exception:
                pass

        # Set appearance
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")
        self.configure(fg_color=COLOR_BG_DARK)

        # Communication queue & worker
        self.msg_queue: queue.Queue = queue.Queue()
        self.worker = WorkerTask(self.msg_queue)

        # State
        self.characters: List[Dict[str, Any]] = []
        self.filtered_characters: List[Dict[str, Any]] = []
        self.selected_cids: Set[str] = set()
        self.active_cid: Optional[str] = None
        self.card_widgets: Dict[str, ctk.CTkFrame] = {}
        self.card_checkboxes: Dict[str, ctk.CTkCheckBox] = {}
        self.is_busy = False
        self._search_timer: Optional[str] = None

        # Paths
        self.init_meta_path = str(meta_path) if meta_path else ""
        self.init_data_root = str(data_root) if data_root else ""
        self.default_export_dir = str(Path("./exports").resolve())

        # Build UI layout
        self._build_ui()

        # Apply Windows 10/11 Dark Mode Title bar
        self.after(150, lambda: apply_windows_dark_mode(self.winfo_id()))

        # Start queue processor loop
        self.after(50, self._process_queue)

        # Trigger initial auto-scan
        self.after(200, self._on_auto_detect_clicked)

    # -------------------------------------------------------------------------
    # UI Construction
    # -------------------------------------------------------------------------
    def _build_ui(self):
        # Master grid layout:
        # Row 0: Header & Game Path configuration
        # Row 1: Main split content (Left: Character Browser, Right: Details & Extraction)
        self.grid_rowconfigure(1, weight=1)
        self.grid_columnconfigure(0, weight=1)

        # 1. Header Frame
        self._build_header_frame()

        # 2. Main Split Area
        self.main_split = ctk.CTkFrame(self, fg_color="transparent")
        self.main_split.grid(row=1, column=0, sticky="nsew", padx=16, pady=(0, 16))
        self.main_split.grid_rowconfigure(0, weight=1)
        self.main_split.grid_columnconfigure(0, weight=3, minsize=420)  # Left Browser
        self.main_split.grid_columnconfigure(1, weight=5, minsize=520)  # Right Inspector / Actions

        # Left Pane: Browser & Selection
        self._build_left_pane()

        # Right Pane: Inspector, Settings & Execution
        self._build_right_pane()

    def _build_header_frame(self):
        header_card = ctk.CTkFrame(
            self,
            fg_color=COLOR_CARD_BG,
            corner_radius=10,
            border_width=1,
            border_color=COLOR_CARD_BORDER,
        )
        header_card.grid(row=0, column=0, sticky="ew", padx=16, pady=(16, 12))
        header_card.grid_columnconfigure(1, weight=1)

        # App Title & Badges
        title_box = ctk.CTkFrame(header_card, fg_color="transparent")
        title_box.grid(row=0, column=0, sticky="w", padx=16, pady=(12, 6))

        title_lbl = ctk.CTkLabel(
            title_box,
            text="UMA CHIBI 3D ASSET STUDIO",
            font=ctk.CTkFont(family="Segoe UI", size=18, weight="bold"),
            text_color=COLOR_TEXT_PRIMARY,
        )
        title_lbl.pack(side="left")

        badge_lbl = ctk.CTkLabel(
            title_box,
            text="v1.1.0 | glTF 2.0 Offline Reverse Engineering",
            font=ctk.CTkFont(family="Segoe UI", size=11),
            text_color=COLOR_ACCENT_CYAN,
            fg_color="#002b36",
            corner_radius=6,
            padx=8,
            pady=2,
        )
        badge_lbl.pack(side="left", padx=10)

        # Database Status Badge (Top right)
        self.status_badge = ctk.CTkLabel(
            header_card,
            text="● Connecting to Database...",
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"),
            text_color=COLOR_WARNING,
            padx=12,
            pady=4,
        )
        self.status_badge.grid(row=0, column=2, sticky="e", padx=16, pady=(12, 6))

        # Path controls row
        path_box = ctk.CTkFrame(header_card, fg_color="transparent")
        path_box.grid(row=1, column=0, columnspan=3, sticky="ew", padx=16, pady=(0, 12))
        path_box.grid_columnconfigure(1, weight=1)
        path_box.grid_columnconfigure(3, weight=1)

        # Meta Path Entry
        ctk.CTkLabel(
            path_box,
            text="Meta DB:",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color=COLOR_TEXT_MUTED,
        ).grid(row=0, column=0, padx=(0, 6), sticky="w")

        self.meta_entry = ctk.CTkEntry(
            path_box,
            height=28,
            font=ctk.CTkFont(size=11),
            placeholder_text="Path to encrypted 'meta' SQLite database file...",
        )
        self.meta_entry.grid(row=0, column=1, sticky="ew", padx=(0, 6))
        if self.init_meta_path:
            self.meta_entry.insert(0, self.init_meta_path)

        browse_meta_btn = ctk.CTkButton(
            path_box,
            text="Browse...",
            width=70,
            height=28,
            font=ctk.CTkFont(size=11),
            fg_color="#21262d",
            hover_color="#30363d",
            command=self._on_browse_meta_clicked,
        )
        browse_meta_btn.grid(row=0, column=2, padx=(0, 16))

        # Data Root Path Entry
        ctk.CTkLabel(
            path_box,
            text="Data Root:",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color=COLOR_TEXT_MUTED,
        ).grid(row=0, column=3, padx=(0, 6), sticky="w")

        self.data_entry = ctk.CTkEntry(
            path_box,
            height=28,
            font=ctk.CTkFont(size=11),
            placeholder_text="Path to Persistent folder containing dat/...",
        )
        self.data_entry.grid(row=0, column=4, sticky="ew", padx=(0, 6))
        if self.init_data_root:
            self.data_entry.insert(0, self.init_data_root)

        browse_data_btn = ctk.CTkButton(
            path_box,
            text="Browse...",
            width=70,
            height=28,
            font=ctk.CTkFont(size=11),
            fg_color="#21262d",
            hover_color="#30363d",
            command=self._on_browse_data_clicked,
        )
        browse_data_btn.grid(row=0, column=5, padx=(0, 10))

        # Auto Detect Button
        detect_btn = ctk.CTkButton(
            path_box,
            text="Auto Detect",
            width=85,
            height=28,
            font=ctk.CTkFont(size=11, weight="bold"),
            fg_color=COLOR_ACCENT_PRIMARY,
            hover_color=COLOR_ACCENT_HOVER,
            command=self._on_auto_detect_clicked,
        )
        detect_btn.grid(row=0, column=6, padx=(0, 6))

        # Reload Button
        reload_btn = ctk.CTkButton(
            path_box,
            text="Reload DB",
            width=80,
            height=28,
            font=ctk.CTkFont(size=11),
            fg_color="#238636",
            hover_color="#2ea043",
            command=self._on_reload_db_clicked,
        )
        reload_btn.grid(row=0, column=7)

    def _build_left_pane(self):
        """Constructs left browser panel: search, batch selection, and scrollable card list."""
        left_card = ctk.CTkFrame(
            self.main_split,
            fg_color=COLOR_CARD_BG,
            corner_radius=10,
            border_width=1,
            border_color=COLOR_CARD_BORDER,
        )
        left_card.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        left_card.grid_rowconfigure(2, weight=1)
        left_card.grid_columnconfigure(0, weight=1)

        # Search Bar
        search_box = ctk.CTkFrame(left_card, fg_color="transparent")
        search_box.grid(row=0, column=0, sticky="ew", padx=12, pady=(12, 6))
        search_box.grid_columnconfigure(0, weight=1)

        self.search_entry = ctk.CTkEntry(
            search_box,
            placeholder_text="🔍 Search character by name, ID (e.g. 1005, Fuji Kiseki)...",
            height=34,
            font=ctk.CTkFont(size=12),
        )
        self.search_entry.grid(row=0, column=0, sticky="ew", padx=(0, 6))
        self.search_entry.bind("<KeyRelease>", self._on_search_key)
        self.search_entry.bind("<Return>", lambda e: self._on_search_changed())

        clear_search_btn = ctk.CTkButton(
            search_box,
            text="✕",
            width=32,
            height=34,
            font=ctk.CTkFont(size=12, weight="bold"),
            fg_color="#21262d",
            hover_color="#30363d",
            command=self._on_clear_search_clicked,
        )
        clear_search_btn.grid(row=0, column=1)

        # Filter / Selection Header Row
        control_row = ctk.CTkFrame(left_card, fg_color="transparent")
        control_row.grid(row=1, column=0, sticky="ew", padx=12, pady=(2, 6))

        self.selection_count_lbl = ctk.CTkLabel(
            control_row,
            text="0 / 0 selected",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=COLOR_TEXT_MUTED,
        )
        self.selection_count_lbl.pack(side="left")

        select_all_btn = ctk.CTkButton(
            control_row,
            text="Select All",
            width=70,
            height=24,
            font=ctk.CTkFont(size=11),
            fg_color="#21262d",
            hover_color="#30363d",
            command=self._on_select_all_clicked,
        )
        select_all_btn.pack(side="right", padx=(4, 0))

        deselect_all_btn = ctk.CTkButton(
            control_row,
            text="Clear",
            width=50,
            height=24,
            font=ctk.CTkFont(size=11),
            fg_color="#21262d",
            hover_color="#30363d",
            command=self._on_deselect_all_clicked,
        )
        deselect_all_btn.pack(side="right")

        # Scrollable Character Cards Frame
        self.scroll_cards = ctk.CTkScrollableFrame(
            left_card,
            fg_color="transparent",
            label_text="Discovered 3D Chibi Models",
            label_font=ctk.CTkFont(size=11, weight="bold"),
            label_text_color=COLOR_TEXT_MUTED,
        )
        self.scroll_cards.grid(row=2, column=0, sticky="nsew", padx=8, pady=(0, 8))
        self.scroll_cards.grid_columnconfigure(0, weight=1)

    def _build_right_pane(self):
        """Constructs right panel: Model Inspector, Modular glTF Settings, Progress & Logs."""
        right_container = ctk.CTkFrame(self.main_split, fg_color="transparent")
        right_container.grid(row=0, column=1, sticky="nsew", padx=(8, 0))
        right_container.grid_rowconfigure(2, weight=1)
        right_container.grid_columnconfigure(0, weight=1)

        # 1. Active Model Inspector Card
        self.inspector_card = ctk.CTkFrame(
            right_container,
            fg_color=COLOR_CARD_BG,
            corner_radius=10,
            border_width=1,
            border_color=COLOR_CARD_BORDER,
        )
        self.inspector_card.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        self.inspector_card.grid_columnconfigure(1, weight=1)

        insp_header = ctk.CTkFrame(self.inspector_card, fg_color="transparent")
        insp_header.pack(fill="x", padx=16, pady=(12, 6))

        self.insp_title_lbl = ctk.CTkLabel(
            insp_header,
            text="Selected Character: (None selected)",
            font=ctk.CTkFont(size=15, weight="bold"),
            text_color=COLOR_ACCENT_CYAN,
        )
        self.insp_title_lbl.pack(side="left")

        self.insp_tag_badge = ctk.CTkLabel(
            insp_header,
            text="--",
            font=ctk.CTkFont(size=11),
            text_color=COLOR_TEXT_MUTED,
            fg_color="#21262d",
            corner_radius=4,
            padx=8,
            pady=2,
        )
        self.insp_tag_badge.pack(side="right")

        # Inspector detail labels
        self.insp_detail_box = ctk.CTkFrame(self.inspector_card, fg_color="transparent")
        self.insp_detail_box.pack(fill="x", padx=16, pady=(0, 12))
        self.insp_detail_box.grid_columnconfigure((0, 1), weight=1)

        self.insp_key_lbl = ctk.CTkLabel(
            self.insp_detail_box,
            text="Decryption Key: --",
            font=ctk.CTkFont(family="Consolas", size=11),
            text_color=COLOR_TEXT_MUTED,
            anchor="w",
        )
        self.insp_key_lbl.grid(row=0, column=0, sticky="w", pady=2)

        self.insp_hash_lbl = ctk.CTkLabel(
            self.insp_detail_box,
            text="Hair Bundle Hash: --",
            font=ctk.CTkFont(family="Consolas", size=11),
            text_color=COLOR_TEXT_MUTED,
            anchor="w",
        )
        self.insp_hash_lbl.grid(row=0, column=1, sticky="w", pady=2)

        # 2. Modular Export Settings Card
        export_card = ctk.CTkFrame(
            right_container,
            fg_color=COLOR_CARD_BG,
            corner_radius=10,
            border_width=1,
            border_color=COLOR_CARD_BORDER,
        )
        export_card.grid(row=1, column=0, sticky="ew", pady=(0, 10))

        export_header = ctk.CTkLabel(
            export_card,
            text="Modular glTF 2.0 Export Configuration",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color=COLOR_TEXT_PRIMARY,
        )
        export_header.pack(anchor="w", padx=16, pady=(10, 6))

        # Output folder row
        out_row = ctk.CTkFrame(export_card, fg_color="transparent")
        out_row.pack(fill="x", padx=16, pady=(0, 10))
        out_row.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(
            out_row,
            text="Output Folder:",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=COLOR_TEXT_MUTED,
        ).grid(row=0, column=0, padx=(0, 6), sticky="w")

        self.out_entry = ctk.CTkEntry(out_row, height=28, font=ctk.CTkFont(size=11))
        self.out_entry.insert(0, self.default_export_dir)
        self.out_entry.grid(row=0, column=1, sticky="ew", padx=(0, 6))

        browse_out_btn = ctk.CTkButton(
            out_row,
            text="Browse...",
            width=70,
            height=28,
            font=ctk.CTkFont(size=11),
            fg_color="#21262d",
            hover_color="#30363d",
            command=self._on_browse_output_clicked,
        )
        browse_out_btn.grid(row=0, column=2, padx=(0, 6))

        open_out_btn = ctk.CTkButton(
            out_row,
            text="Open Folder",
            width=80,
            height=28,
            font=ctk.CTkFont(size=11),
            fg_color="#21262d",
            hover_color="#30363d",
            command=self._on_open_output_folder_clicked,
        )
        open_out_btn.grid(row=0, column=3)

        # Body costume selector row
        costume_row = ctk.CTkFrame(export_card, fg_color="transparent")
        costume_row.pack(fill="x", padx=16, pady=(0, 10))
        costume_row.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(
            costume_row,
            text="Body Costume:",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=COLOR_TEXT_MUTED,
        ).grid(row=0, column=0, padx=(0, 8), sticky="w")

        self.costume_option = ctk.CTkOptionMenu(
            costume_row,
            values=[
                "auto (Signature Racewear)",
                "0002_00 (Tracen School Uniform)",
                "0003_01 (Winter Uniform)",
                "0005_00 (Gym Clothes / Jersey)",
            ],
            height=28,
            font=ctk.CTkFont(size=11),
            fg_color="#21262d",
            button_color="#30363d",
            button_hover_color=COLOR_ACCENT_HOVER,
        )
        self.costume_option.set("auto (Signature Racewear)")
        self.costume_option.grid(row=0, column=1, sticky="w", padx=(0, 6))

        # Modular components selection checkboxes
        comp_frame = ctk.CTkFrame(export_card, fg_color="#12161d", corner_radius=8)
        comp_frame.pack(fill="x", padx=16, pady=(0, 12))
        comp_frame.grid_columnconfigure((0, 1, 2, 3), weight=1)

        self.chk_assembled = ctk.CTkCheckBox(
            comp_frame,
            text="Assembled Avatar (assembled.glb)",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=COLOR_ACCENT_CYAN,
        )
        self.chk_assembled.select()
        self.chk_assembled.grid(row=0, column=0, columnspan=2, padx=12, pady=8, sticky="w")

        self.chk_rigged = ctk.CTkCheckBox(
            comp_frame,
            text="Rigged Avatar (assembled_rigged.glb)",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=COLOR_ACCENT_CYAN,
        )
        self.chk_rigged.grid(row=0, column=2, columnspan=2, padx=12, pady=8, sticky="w")

        self.chk_hair = ctk.CTkCheckBox(
            comp_frame,
            text="Hair (hair.glb)",
            font=ctk.CTkFont(size=11),
        )
        self.chk_hair.select()
        self.chk_hair.grid(row=1, column=0, padx=12, pady=(0, 8), sticky="w")

        self.chk_body = ctk.CTkCheckBox(
            comp_frame,
            text="Body (body.glb)",
            font=ctk.CTkFont(size=11),
        )
        self.chk_body.select()
        self.chk_body.grid(row=1, column=1, padx=12, pady=(0, 8), sticky="w")

        self.chk_face = ctk.CTkCheckBox(
            comp_frame,
            text="Face (face.glb)",
            font=ctk.CTkFont(size=11),
        )
        self.chk_face.select()
        self.chk_face.grid(row=1, column=2, padx=12, pady=(0, 8), sticky="w")

        self.chk_tail = ctk.CTkCheckBox(
            comp_frame,
            text="Tail (tail.glb)",
            font=ctk.CTkFont(size=11),
        )
        self.chk_tail.select()
        self.chk_tail.grid(row=1, column=3, padx=12, pady=(0, 8), sticky="w")

        # Optional AnimationClip input row (for rigged exports)
        anim_row = ctk.CTkFrame(comp_frame, fg_color="transparent")
        anim_row.grid(row=2, column=0, columnspan=4, sticky="ew", padx=12, pady=(0, 8))
        anim_row.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(
            anim_row,
            text="Animations (optional):",
            font=ctk.CTkFont(size=11),
            text_color=COLOR_TEXT_MUTED,
        ).grid(row=0, column=0, padx=(0, 8), sticky="w")
        self.anim_entry = ctk.CTkEntry(
            anim_row,
            placeholder_text="e.g. dance01_loop, dance05_loop (implies Rigged GLB)",
            height=26,
            font=ctk.CTkFont(size=11),
        )
        self.anim_entry.grid(row=0, column=1, sticky="ew")

        # Action Buttons Row
        action_row = ctk.CTkFrame(export_card, fg_color="transparent")
        action_row.pack(fill="x", padx=16, pady=(0, 12))
        action_row.grid_columnconfigure(0, weight=2)
        action_row.grid_columnconfigure(1, weight=1)

        self.extract_btn = ctk.CTkButton(
            action_row,
            text="🚀 Extract Selected Model(s)",
            height=36,
            font=ctk.CTkFont(size=13, weight="bold"),
            fg_color=COLOR_ACCENT_PRIMARY,
            hover_color=COLOR_ACCENT_HOVER,
            command=self._on_extract_selected_clicked,
        )
        self.extract_btn.grid(row=0, column=0, sticky="ew", padx=(0, 8))

        self.extract_all_btn = ctk.CTkButton(
            action_row,
            text="📦 Extract All Discovered",
            height=36,
            font=ctk.CTkFont(size=12),
            fg_color="#21262d",
            hover_color="#30363d",
            command=self._on_extract_all_clicked,
        )
        self.extract_all_btn.grid(row=0, column=1, sticky="ew")

        # 3. Real-time Progress & Console Log Card
        log_card = ctk.CTkFrame(
            right_container,
            fg_color=COLOR_CARD_BG,
            corner_radius=10,
            border_width=1,
            border_color=COLOR_CARD_BORDER,
        )
        log_card.grid(row=2, column=0, sticky="nsew")
        log_card.grid_rowconfigure(2, weight=1)
        log_card.grid_columnconfigure(0, weight=1)

        # Progress bar & status label
        progress_box = ctk.CTkFrame(log_card, fg_color="transparent")
        progress_box.grid(row=0, column=0, sticky="ew", padx=16, pady=(12, 6))
        progress_box.grid_columnconfigure(0, weight=1)

        self.progress_lbl = ctk.CTkLabel(
            progress_box,
            text="Ready.",
            font=ctk.CTkFont(size=11),
            text_color=COLOR_TEXT_MUTED,
            anchor="w",
        )
        self.progress_lbl.grid(row=0, column=0, sticky="w", pady=(0, 4))

        self.progress_bar = ctk.CTkProgressBar(progress_box, height=8)
        self.progress_bar.set(0.0)
        self.progress_bar.grid(row=1, column=0, sticky="ew")

        # Log Header Row
        log_head = ctk.CTkFrame(log_card, fg_color="transparent")
        log_head.grid(row=1, column=0, sticky="ew", padx=16, pady=(6, 4))

        ctk.CTkLabel(
            log_head,
            text="Activity & Pipeline Execution Log",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=COLOR_TEXT_MUTED,
        ).pack(side="left")

        clear_log_btn = ctk.CTkButton(
            log_head,
            text="Clear Log",
            width=65,
            height=20,
            font=ctk.CTkFont(size=10),
            fg_color="#21262d",
            hover_color="#30363d",
            command=self._on_clear_log_clicked,
        )
        clear_log_btn.pack(side="right")

        # Monospace Text Log Box
        self.log_box = ctk.CTkTextbox(
            log_card,
            font=ctk.CTkFont(family="Consolas", size=11),
            fg_color=COLOR_LOG_BG,
            border_width=1,
            border_color=COLOR_CARD_BORDER,
            wrap="word",
        )
        self.log_box.grid(row=2, column=0, sticky="nsew", padx=16, pady=(0, 12))

    # -------------------------------------------------------------------------
    # Logging & Notification Helpers
    # -------------------------------------------------------------------------
    def log(self, text: str):
        """Appends formatted message with timestamp to log console."""
        ts = datetime.now().strftime("%H:%M:%S")
        self.log_box.insert("end", f"[{ts}] {text}\n")
        self.log_box.see("end")

    # -------------------------------------------------------------------------
    # Event Handlers & User Actions
    # -------------------------------------------------------------------------
    def _on_browse_meta_clicked(self):
        file_path = ctk.filedialog.askopenfilename(
            title="Select Umamusume Encrypted 'meta' Database",
            filetypes=[("SQLite Database", "meta*"), ("All Files", "*.*")],
        )
        if file_path:
            self.meta_entry.delete(0, "end")
            self.meta_entry.insert(0, file_path)
            # Auto-infer data root if adjacent
            meta_p = Path(file_path)
            if (meta_p.parent / "dat").exists():
                self.data_entry.delete(0, "end")
                self.data_entry.insert(0, str(meta_p.parent))
            self._on_reload_db_clicked()

    def _on_browse_data_clicked(self):
        folder_path = ctk.filedialog.askdirectory(
            title="Select Persistent Game Data Directory (containing dat/)"
        )
        if folder_path:
            self.data_entry.delete(0, "end")
            self.data_entry.insert(0, folder_path)
            # If meta file is in this folder, update meta too
            meta_candidate = Path(folder_path) / "meta"
            if meta_candidate.exists():
                self.meta_entry.delete(0, "end")
                self.meta_entry.insert(0, str(meta_candidate))
                self._on_reload_db_clicked()

    def _on_browse_output_clicked(self):
        folder_path = ctk.filedialog.askdirectory(title="Select glTF Output Directory")
        if folder_path:
            self.out_entry.delete(0, "end")
            self.out_entry.insert(0, folder_path)

    def _on_open_output_folder_clicked(self):
        out_dir = self.out_entry.get().strip()
        path = Path(out_dir).resolve()
        path.mkdir(parents=True, exist_ok=True)
        try:
            if sys.platform == "win32":
                os.startfile(str(path))
            else:
                subprocess.Popen(["xdg-open", str(path)])
        except Exception as e:
            self.log(f"[WARNING] Could not open folder in Explorer: {e}")

    def _on_clear_log_clicked(self):
        self.log_box.delete("1.0", "end")

    def _on_auto_detect_clicked(self):
        """Attempts auto-detection of game paths using MetaDatabase logic."""
        # If user already provided a valid path that exists on disk, honor it
        current_meta = self.meta_entry.get().strip()
        if current_meta and Path(current_meta).exists():
            self._on_reload_db_clicked()
            return

        self.status_badge.configure(text="● Auto-detecting game files...", text_color=COLOR_WARNING)
        try:
            temp_db = MetaDatabase()
            if temp_db.meta_path and temp_db.meta_path.exists():
                self.meta_entry.delete(0, "end")
                self.meta_entry.insert(0, str(temp_db.meta_path))
                if (temp_db.meta_path.parent / "dat").exists():
                    self.data_entry.delete(0, "end")
                    self.data_entry.insert(0, str(temp_db.meta_path.parent))
                self.log(f"[OK] Auto-detected game installation at: {temp_db.meta_path}")
                self._on_reload_db_clicked()
            else:
                self.status_badge.configure(text="○ Game Not Detected", text_color=COLOR_WARNING)
                self.log("[INFO] Game database not detected at standard locations. Please click 'Browse...' to select your 'meta' file.")
        except Exception as e:
            self.log(f"[WARNING] Auto-detect failed: {e}")
            self.status_badge.configure(text="○ Game Not Detected", text_color=COLOR_WARNING)

    def _on_reload_db_clicked(self):
        if self.is_busy:
            return
        meta_val = self.meta_entry.get().strip() or None
        if not meta_val:
            self.status_badge.configure(text="○ Database Not Selected", text_color=COLOR_WARNING)
            self.log("[INFO] Please select or browse to your 'meta' database file.")
            return
        meta_p = Path(meta_val)
        if not meta_p.exists():
            self.status_badge.configure(text="○ Meta File Missing", text_color=COLOR_DANGER)
            self.log(f"[ERROR] Selected meta database file does not exist: {meta_p}")
            return

        self.status_badge.configure(text="● Scanning Database...", text_color=COLOR_WARNING)
        self.worker.start_db_scan(meta_val)

    def _on_search_key(self, event=None):
        if self._search_timer:
            self.after_cancel(self._search_timer)
        self._search_timer = self.after(150, self._on_search_changed)

    def _on_search_changed(self, event=None):
        self._search_timer = None
        query = self.search_entry.get().strip().lower()
        if not query:
            self.filtered_characters = list(self.characters)
        else:
            self.filtered_characters = [
                c for c in self.characters
                if query in c["chara_id"].lower()
                or query in c["tag"].lower()
                or query in get_chara_name(c["chara_id"]).lower()
            ]
        self._refresh_card_views()

    def _on_clear_search_clicked(self):
        if self._search_timer:
            self.after_cancel(self._search_timer)
            self._search_timer = None
        self.search_entry.delete(0, "end")
        self._on_search_changed()

    def _on_select_all_clicked(self):
        for c in self.filtered_characters:
            self.selected_cids.add(c["chara_id"])
        self._update_all_checkbox_states()
        self._update_selection_count_label()

    def _on_deselect_all_clicked(self):
        if len(self.filtered_characters) < len(self.characters):
            for c in self.filtered_characters:
                self.selected_cids.discard(c["chara_id"])
        else:
            self.selected_cids.clear()
        self._update_all_checkbox_states()
        self._update_selection_count_label()

    def _on_card_checkbox_toggled(self, cid: str):
        cb = self.card_checkboxes.get(cid)
        if cb:
            if cb.get():
                self.selected_cids.add(cid)
            else:
                self.selected_cids.discard(cid)
        self._update_selection_count_label()

    def _on_card_clicked(self, char_info: Dict[str, Any]):
        cid = char_info["chara_id"]
        self.active_cid = cid
        self._update_inspector(char_info)
        # Highlight card
        for c_id, card in self.card_widgets.items():
            if c_id == cid:
                card.configure(border_color=COLOR_ACCENT_CYAN, border_width=2)
            else:
                card.configure(border_color=COLOR_CARD_BORDER, border_width=1)

    def _update_inspector(self, char_info: Dict[str, Any]):
        cid = char_info["chara_id"]
        name = get_chara_name(cid)
        tag = char_info.get("tag", f"mchr{cid}")
        key_val = int(char_info.get("key", 0)) & 0xFFFFFFFFFFFFFFFF
        h_hash = char_info.get("hash", "")

        costume_name = "Default Racewear"
        if "_02" in cid:
            costume_name = "Alt Racewear"
        elif "_30" in cid:
            costume_name = "School Uniform / Casual"
        elif "_00" not in cid:
            costume_name = f"Variant ({cid.split('_')[-1]})"

        self.insp_title_lbl.configure(text=f"{name} ({cid})")
        self.insp_tag_badge.configure(text=f"{tag} • {costume_name}")
        self.insp_key_lbl.configure(text=f"Decryption Key: 0x{key_val:016X}")
        self.insp_hash_lbl.configure(text=f"Hair Bundle Hash: {h_hash[:16]}... ({len(h_hash)} chars)")

    def _on_extract_selected_clicked(self):
        if self.is_busy:
            return

        target_cids = list(self.selected_cids)
        if not target_cids:
            if self.active_cid:
                target_cids = [self.active_cid]
                self.log(f"[*] No checkboxes selected; extracting active character: {get_chara_name(self.active_cid)} ({self.active_cid})")
            else:
                self.log("[WARNING] No character models selected. Please select at least one character card.")
                return

        self._launch_extraction(target_cids)

    def _on_extract_all_clicked(self):
        if self.is_busy:
            return
        if not self.characters:
            self.log("[WARNING] No characters available to extract.")
            return

        if len(self.filtered_characters) < len(self.characters):
            target_cids = [c["chara_id"] for c in self.filtered_characters]
            self.log(f"[*] Extracting all {len(target_cids)} currently filtered character model(s)...")
        else:
            target_cids = [c["chara_id"] for c in self.characters]
            self.log(f"[*] Extracting all {len(target_cids)} discovered character model(s)...")

        self._launch_extraction(target_cids)

    def _launch_extraction(self, chara_ids: List[str]):
        meta_val = self.meta_entry.get().strip() or None
        data_val = self.data_entry.get().strip() or None
        out_val = self.out_entry.get().strip() or self.default_export_dir

        build_assembled = bool(self.chk_assembled.get())
        include_hair = bool(self.chk_hair.get())
        include_body = bool(self.chk_body.get())
        include_face = bool(self.chk_face.get())
        include_tail = bool(self.chk_tail.get())
        raw_anims = self.anim_entry.get().strip() if hasattr(self, "anim_entry") else ""
        animations = [a.strip() for a in raw_anims.split(",") if a.strip()] or None
        rigged = bool(self.chk_rigged.get()) or bool(animations)

        if not any([build_assembled, include_hair, include_body, include_face, include_tail, rigged]):
            self.log("[WARNING] No export components selected. Please check at least one component (e.g. Assembled Avatar, Rigged Avatar, Hair, Body, Face, or Tail).")
            return

        # Resolve body costume from costume option dropdown
        costume_val = self.costume_option.get() if hasattr(self, "costume_option") else "auto"
        if "0002_00" in costume_val:
            body_id = "0002_00"
        elif "0003_01" in costume_val:
            body_id = "0003_01"
        elif "0005_00" in costume_val:
            body_id = "0005_00"
        else:
            body_id = "auto"

        self.is_busy = True
        self.extract_btn.configure(state="disabled")
        self.extract_all_btn.configure(state="disabled")
        self.progress_bar.set(0.0)

        self.worker.start_extraction(
            meta_path=meta_val,
            data_root=data_val,
            chara_ids=chara_ids,
            output_dir=out_val,
            body_id=body_id,
            tail_id="0001_00",
            build_assembled=build_assembled,
            include_hair=include_hair,
            include_body=include_body,
            include_face=include_face,
            include_tail=include_tail,
            rigged=rigged,
            animations=animations,
        )

    # -------------------------------------------------------------------------
    # Card Rendering & Selection States
    # -------------------------------------------------------------------------
    def _populate_character_list(self, characters: List[Dict[str, Any]]):
        self.characters = list(characters)
        self.filtered_characters = list(characters)
        self._refresh_card_views()

    def _refresh_card_views(self):
        # Clear previous widgets
        for widget in self.scroll_cards.winfo_children():
            widget.destroy()
        self.card_widgets.clear()
        self.card_checkboxes.clear()

        if not self.filtered_characters:
            empty_msg = (
                "No chibi characters match your search filter."
                if self.characters
                else "No character models discovered yet.\nConfigure meta database above and click 'Reload DB'."
            )
            empty_lbl = ctk.CTkLabel(
                self.scroll_cards,
                text=empty_msg,
                font=ctk.CTkFont(size=12),
                text_color=COLOR_TEXT_MUTED,
                justify="center",
            )
            empty_lbl.pack(pady=40, padx=20)
            self._update_selection_count_label()
            return

        for c in self.filtered_characters:
            cid = c["chara_id"]
            name = get_chara_name(cid)
            tag = c.get("tag", f"mchr{cid}")
            key_val = int(c.get("key", 0)) & 0xFFFFFFFFFFFFFFFF

            # Card frame
            card = ctk.CTkFrame(
                self.scroll_cards,
                fg_color=COLOR_CARD_HOVER,
                corner_radius=8,
                border_width=1,
                border_color=COLOR_ACCENT_CYAN if cid == self.active_cid else COLOR_CARD_BORDER,
            )
            card.pack(fill="x", padx=4, pady=4)
            card.grid_columnconfigure(1, weight=1)

            # Checkbox
            cb = ctk.CTkCheckBox(
                card,
                text="",
                width=24,
                checkbox_width=20,
                checkbox_height=20,
                command=lambda cid=cid: self._on_card_checkbox_toggled(cid),
            )
            cb.grid(row=0, column=0, rowspan=2, padx=(10, 4), pady=8)
            if cid in self.selected_cids:
                cb.select()
            self.card_checkboxes[cid] = cb

            # Name label (Clickable)
            name_lbl = ctk.CTkLabel(
                card,
                text=f"{name}",
                font=ctk.CTkFont(size=13, weight="bold"),
                text_color=COLOR_TEXT_PRIMARY,
                anchor="w",
            )
            name_lbl.grid(row=0, column=1, sticky="w", pady=(8, 0))

            # Subtitle info: ID, Tag, Key
            sub_lbl = ctk.CTkLabel(
                card,
                text=f"ID: {cid} | Tag: {tag} | Key: 0x{key_val:016X}",
                font=ctk.CTkFont(family="Consolas", size=10),
                text_color=COLOR_TEXT_MUTED,
                anchor="w",
            )
            sub_lbl.grid(row=1, column=1, sticky="w", pady=(0, 8))

            # Bind clicks to select card
            for w in (card, name_lbl, sub_lbl):
                w.bind("<Button-1>", lambda event, c=c: self._on_card_clicked(c))

            self.card_widgets[cid] = card

        self._update_selection_count_label()

        # Keep active card in sync: if active_cid not in filtered list, select first visible
        visible_cids = {c["chara_id"] for c in self.filtered_characters}
        if self.filtered_characters and self.active_cid not in visible_cids:
            self._on_card_clicked(self.filtered_characters[0])

    def _update_all_checkbox_states(self):
        for cid, cb in self.card_checkboxes.items():
            if cid in self.selected_cids:
                cb.select()
            else:
                cb.deselect()

    def _update_selection_count_label(self):
        total_filtered = len(self.filtered_characters)
        total_all = len(self.characters)
        if total_all == 0:
            self.selection_count_lbl.configure(text="0 / 0 selected")
        elif total_filtered < total_all:
            filtered_selected = sum(1 for c in self.filtered_characters if c["chara_id"] in self.selected_cids)
            total_selected = len(self.selected_cids)
            self.selection_count_lbl.configure(
                text=f"{filtered_selected} / {total_filtered} shown ({total_selected} total selected)"
            )
        else:
            total_selected = len(self.selected_cids)
            self.selection_count_lbl.configure(text=f"{total_selected} / {total_all} selected")

    # -------------------------------------------------------------------------
    # Worker Queue Processing Loop
    # -------------------------------------------------------------------------
    def _process_queue(self):
        """Pulls messages from background threads and updates the GUI safely."""
        try:
            while not self.msg_queue.empty():
                msg_type, data = self.msg_queue.get_nowait()

                if msg_type == "log":
                    self.log(str(data))

                elif msg_type == "progress":
                    frac, desc = data
                    self.progress_bar.set(max(0.0, min(1.0, frac)))
                    self.progress_lbl.configure(text=desc)

                elif msg_type == "db_loaded":
                    chars = data["characters"]
                    self.status_badge.configure(
                        text=f"● Connected ({len(chars)} models indexed)",
                        text_color=COLOR_SUCCESS,
                    )
                    self._populate_character_list(chars)

                elif msg_type == "db_failed":
                    self.status_badge.configure(
                        text="○ Database Not Detected",
                        text_color=COLOR_DANGER,
                    )
                    self.progress_lbl.configure(text="Database connection failed. Please check your meta path.")

                elif msg_type == "error":
                    self.log(f"[ERROR] {data}")
                    self.is_busy = False
                    self.extract_btn.configure(state="normal")
                    self.extract_all_btn.configure(state="normal")
                    self.progress_lbl.configure(text=f"Error: {data}")

                elif msg_type == "all_extracted":
                    self.is_busy = False
                    self.extract_btn.configure(state="normal")
                    self.extract_all_btn.configure(state="normal")
                    success_cnt = data["success"]
                    total_cnt = data["total"]
                    out_dir = data["out_dir"]
                    self.progress_lbl.configure(
                        text=f"Completed: {success_cnt}/{total_cnt} character(s) exported successfully!"
                    )
                    self.log(f"[SUCCESS] All tasks finished. Deliverables saved in: {out_dir}")

        finally:
            self.after(50, self._process_queue)


def run_gui(meta_path: Optional[str | Path] = None, data_root: Optional[str | Path] = None):
    """Entry point for launching the Windows GUI application."""
    app = UmaChibiStudioApp(meta_path=meta_path, data_root=data_root)
    app.mainloop()


if __name__ == "__main__":
    run_gui()
