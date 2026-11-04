"""
gui_app.py - Standalone Launcher for Uma Chibi 3D Asset Studio.
"""

from __future__ import annotations
import sys
from pathlib import Path

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Ensure UTF-8 output on Windows
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

import argparse
from gui.app import run_gui


def main():
    parser = argparse.ArgumentParser(
        description="Uma Chibi 3D Asset Studio - Desktop GUI & Reverse Engineering Pipeline"
    )
    parser.add_argument("--meta", help="Path to encrypted 'meta' database file", default=None)
    parser.add_argument("--data", help="Path to Persistent game data root directory", default=None)
    args, _ = parser.parse_known_args()
    run_gui(meta_path=args.meta, data_root=args.data)


if __name__ == "__main__":
    main()
