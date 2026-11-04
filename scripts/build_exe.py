"""
build_exe.py - Automated PyInstaller Standalone Executable Builder.

Compiles uma-chibi-pipeline into a portable single-binary Windows .exe
with embedded sqlite3mc C-FFI runtime, CustomTkinter dark theme assets,
and UnityPy asset deserialization engine.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

# Ensure project root is discoverable
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def build():
    import PyInstaller.__main__

    print("=" * 70)
    print("UMA CHIBI 3D ASSET STUDIO - STANDALONE EXE COMPILATION")
    print("=" * 70)

    start_time = time.time()

    dll_source = PROJECT_ROOT / "uma_core" / "sqlite3mc_x64.dll"
    if not dll_source.exists():
        raise FileNotFoundError(f"sqlite3mc DLL not found at: {dll_source}")

    icon_source = PROJECT_ROOT / "assets" / "app_icon.ico"
    if not icon_source.exists():
        from scripts.create_icon import create_app_icon
        create_app_icon(icon_source)

    entry_point = str(PROJECT_ROOT / "gui_app.py")
    dist_dir = str(PROJECT_ROOT / "dist")
    build_dir = str(PROJECT_ROOT / "build")

    pyinstaller_args = [
        entry_point,
        "--name=UmaChibiStudio",
        "--onefile",
        "--noconsole",
        f"--icon={icon_source}",
        f"--add-binary={dll_source};uma_core",
        f"--add-binary={dll_source};.",
        f"--add-data={icon_source};assets",
        "--collect-all=customtkinter",
        "--collect-all=UnityPy",
        "--hidden-import=PIL",
        "--hidden-import=PIL.Image",
        "--hidden-import=rich",
        "--hidden-import=lz4",
        "--hidden-import=lz4.block",
        "--hidden-import=numpy",
        "--hidden-import=darkdetect",
        "--hidden-import=gui",
        "--hidden-import=uma_core",
        f"--distpath={dist_dir}",
        f"--workpath={build_dir}",
        f"--specpath={PROJECT_ROOT}",
        "--clean",
        "--noconfirm",
    ]

    print(f"[*] Packaging Entry Point: {entry_point}")
    print(f"[*] Bundling C-FFI runtime: {dll_source}")
    print(f"[*] Bundling Application Icon: {icon_source}")
    print(f"[*] Target Output: {dist_dir}\\UmaChibiStudio.exe\n")

    PyInstaller.__main__.run(pyinstaller_args)

    exe_path = Path(dist_dir) / "UmaChibiStudio.exe"
    elapsed = time.time() - start_time

    if exe_path.exists():
        size_mb = exe_path.stat().st_size / (1024 * 1024)
        print("\n" + "=" * 70)
        print(f"[SUCCESS] Standalone Executable Built Successfully in {elapsed:.1f}s!")
        print(f"Location:  {exe_path.resolve()}")
        print(f"File Size: {size_mb:.2f} MB")
        print("=" * 70)
        return True
    else:
        print("\n[ERROR] Build completed but executable was not found.")
        return False


if __name__ == "__main__":
    success = build()
    sys.exit(0 if success else 1)
