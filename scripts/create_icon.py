"""
create_icon.py - Generates a modern high-resolution app icon (.ico) for Uma Chibi Studio.
"""

from pathlib import Path
from PIL import Image, ImageDraw


def create_app_icon(output_path: Path):
    size = (256, 256)
    img = Image.new("RGBA", size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # 1. Dark Rounded Rect Background
    # Background slate #0d1117 / #161b22 with electric cyan border
    draw.rounded_rectangle([12, 12, 244, 244], radius=48, fill=(22, 27, 34, 255), outline=(0, 180, 216, 255), width=6)

    # 2. Sleek Horseshoe shape (cyan / turquoise gradient)
    # Horseshoe arc
    draw.arc([60, 50, 196, 186], start=30, end=150, fill=(0, 229, 255, 255), width=24)
    # Left and right vertical prongs
    draw.rounded_rectangle([58, 60, 84, 150], radius=8, fill=(0, 229, 255, 255))
    draw.rounded_rectangle([172, 60, 198, 150], radius=8, fill=(0, 229, 255, 255))
    # Prong tips
    draw.rounded_rectangle([54, 52, 88, 72], radius=6, fill=(31, 111, 235, 255))
    draw.rounded_rectangle([168, 52, 202, 72], radius=6, fill=(31, 111, 235, 255))

    # 3. Chibi Ears on top
    # Left ear
    draw.polygon([(46, 70), (28, 20), (74, 46)], fill=(255, 120, 160, 255), outline=(0, 180, 216, 255))
    draw.polygon([(48, 62), (36, 28), (68, 46)], fill=(255, 182, 193, 255))
    # Right ear
    draw.polygon([(210, 70), (228, 20), (182, 46)], fill=(255, 120, 160, 255), outline=(0, 180, 216, 255))
    draw.polygon([(208, 62), (220, 28), (188, 46)], fill=(255, 182, 193, 255))

    # 4. Central 3D Cube / Star symbol
    # Center 3D sparkle / star
    cx, cy = 128, 130
    draw.polygon([
        (cx, cy - 26), (cx + 8, cy - 8), (cx + 26, cy), (cx + 8, cy + 8),
        (cx, cy + 26), (cx - 8, cy + 8), (cx - 26, cy), (cx - 8, cy - 8)
    ], fill=(255, 215, 0, 255), outline=(255, 255, 255, 255))

    # 5. Bottom text badge "3D"
    draw.rounded_rectangle([88, 194, 168, 226], radius=10, fill=(31, 111, 235, 255), outline=(0, 229, 255, 255), width=2)

    # Save as multi-resolution ICO (256, 128, 64, 48, 32, 16)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(
        output_path,
        format="ICO",
        sizes=[(256, 256), (128, 128), (64, 64), (48, 48), (32, 32), (16, 16)],
    )
    print(f"Icon successfully generated at: {output_path}")


if __name__ == "__main__":
    icon_dest = Path(__file__).resolve().parent.parent / "assets" / "app_icon.ico"
    create_app_icon(icon_dest)
