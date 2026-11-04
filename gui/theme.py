"""
theme.py - Visual styling, colors, and Windows DWM title bar styling.
"""

from __future__ import annotations
import ctypes
from ctypes import c_int, byref, sizeof
import os
import sys
from pathlib import Path


# Modern dark theme palette (Midnight Slate & Electric Cyan / Azure)
COLOR_BG_DARK = "#0d1117"        # Base background
COLOR_CARD_BG = "#161b22"        # Panel / Card background
COLOR_CARD_BORDER = "#30363d"    # Card subtle border
COLOR_CARD_HOVER = "#21262d"     # Card hover state
COLOR_ACCENT_PRIMARY = "#1f6feb" # Electric Blue primary button
COLOR_ACCENT_HOVER = "#388bfd"   # Electric Blue hover
COLOR_ACCENT_CYAN = "#00b4d8"    # Neon Cyan highlights
COLOR_SUCCESS = "#238636"        # Green success badge
COLOR_SUCCESS_HOVER = "#2ea043"
COLOR_WARNING = "#d29922"        # Amber warning
COLOR_DANGER = "#da3633"         # Red danger
COLOR_TEXT_PRIMARY = "#f0f6fc"   # Bright white text
COLOR_TEXT_MUTED = "#8b949e"     # Muted text
COLOR_LOG_BG = "#090d13"         # Dark console background


DWMWA_USE_IMMERSIVE_DARK_MODE = 20
DWMWA_USE_IMMERSIVE_DARK_MODE_LEGACY = 19
DWMWA_SYSTEMBACKDROP_TYPE = 38


def apply_windows_dark_mode(hwnd: int) -> None:
    """Applies Windows 10/11 dark title bar using dwmapi.dll."""
    if sys.platform != "win32":
        return
    try:
        dwmapi = ctypes.windll.dwmapi
        dark_flag = c_int(1)
        # Try modern Windows 10 (19041+) & Windows 11 attribute 20
        rc = dwmapi.DwmSetWindowAttribute(
            hwnd, DWMWA_USE_IMMERSIVE_DARK_MODE, byref(dark_flag), sizeof(dark_flag)
        )
        if rc != 0:
            # Fallback to legacy Windows 10 (17763-18985) attribute 19
            dwmapi.DwmSetWindowAttribute(
                hwnd, DWMWA_USE_IMMERSIVE_DARK_MODE_LEGACY, byref(dark_flag), sizeof(dark_flag)
            )
    except Exception:
        pass


def get_resource_path(relative_path: str) -> Path:
    """Gets absolute path to resource, compatible with PyInstaller sys._MEIPASS."""
    if hasattr(sys, "_MEIPASS"):
        base_path = Path(sys._MEIPASS)
    else:
        base_path = Path(__file__).resolve().parent.parent
    return base_path / relative_path
