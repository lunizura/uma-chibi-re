"""
main.py - Interactive Command-Line Interface for uma-chibi-pipeline.

Provides scanning, inspecting, and extracting commands for Umamusume Pretty Derby
modular 3D chibi models with rich terminal visuals.
"""

from __future__ import annotations

import argparse
import sys
import unittest
from pathlib import Path

# Ensure project root is discoverable
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Ensure UTF-8 output on Windows terminal
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.text import Text

from uma_core.meta_reader import MetaDatabase
from uma_core.pipeline import ChibiPipeline
from uma_core.chara_names import CHARA_NAMES

console = Console(legacy_windows=False)


def print_banner():
    """Prints tool header and reverse engineering credentials banner."""
    banner = Text()
    banner.append("[*] UMA-CHIBI-PIPELINE v1.2.0 [*]\n", style="bold magenta")
    banner.append("Offline Modular 3D Asset Reverse Engineering, Skeletal Rigging & glTF 2.0 Pipeline\n", style="cyan")
    banner.append("AES-256-CBC Decryption | 88-Byte Rolling Keystream | UnityFS + AnimationClip", style="dim white")
    console.print(Panel(banner, border_style="bright_blue", expand=False))


def cmd_list(args):
    """Lists all detected chibi models in local game files."""
    print_banner()
    console.print("[yellow]Connecting to encrypted SQLite metadata store (meta)...[/yellow]")

    try:
        with MetaDatabase(meta_path=args.meta) as db:
            chars = db.get_chibi_characters()
    except Exception as e:
        console.print(f"[bold red]Failed to access metadata database:[/bold red] {e}")
        sys.exit(1)

    table = Table(title=f"Discovered Chibi Characters ({len(chars)} models found)")
    table.add_column("Character ID", style="bold cyan", justify="center")
    table.add_column("Full Tag", style="dim", justify="center")
    table.add_column("Character Name", style="bright_green")
    table.add_column("Hair Bundle Hash", style="magenta")
    table.add_column("64-Bit Key (e)", style="yellow", justify="right")

    for c in chars:
        cid = c["chara_id"]
        base_id = cid.split("_")[0]
        name = CHARA_NAMES.get(base_id, f"Uma Musume #{base_id}")
        key_val = int(c["key"]) & 0xFFFFFFFFFFFFFFFF
        table.add_row(cid, c["tag"], name, c["hash"][:16] + "...", f"0x{key_val:016X}")

    console.print(table)
    console.print(f"\n[green][OK] Successfully indexed [bold]{len(chars)}[/bold] chibi models.[/green]")
    console.print("[dim]Use `python -m cli.main extract <id>` to extract modular glTF models.[/dim]\n")


def cmd_list_animations(args):
    """Lists available in-game chibi AnimationClip asset bundles."""
    print_banner()
    console.print("[yellow]Querying in-game chibi AnimationClip catalog...[/yellow]")
    try:
        pipeline = ChibiPipeline(meta_path=args.meta, data_root=args.data)
        recs = pipeline.list_animations(filter_text=args.filter)
    except Exception as e:
        console.print(f"[bold red]Failed to query animations:[/bold red] {e}")
        sys.exit(1)

    table = Table(title=f"In-Game Chibi Animations ({len(recs)} found)")
    table.add_column("Clip Name", style="bold cyan")
    table.add_column("Asset Path", style="white")
    table.add_column("Size", style="green", justify="right")

    limit = args.limit if args.limit and args.limit > 0 else len(recs)
    for r in recs[:limit]:
        clip_name = r.name.rsplit("/", 1)[-1]
        table.add_row(clip_name, r.name, f"{r.size:,} B")

    console.print(table)
    if len(recs) > limit:
        console.print(f"[dim]Showing {limit} of {len(recs)} clips. Use --filter or --limit to narrow results.[/dim]\n")
    else:
        console.print(f"\n[green][OK] Listed [bold]{len(recs)}[/bold] animation clips.[/green]\n")


def cmd_extract(args):
    """Extracts modular GLB models for a specified character ID."""
    print_banner()
    cid = args.character_id
    base_id = cid.replace("mchr", "").split("_")[0]
    name = CHARA_NAMES.get(base_id, f"Chibi Uma #{base_id}")

    console.print(f"[bold green]Target Model:[/bold green] [bold cyan]{cid}[/bold cyan] ({name})")
    console.print(f"[dim]Output Directory: {args.out}[/dim]\n")

    pipeline = ChibiPipeline(meta_path=args.meta, data_root=args.data)
    build_assembled = not args.modular_only
    rigged = bool(args.rigged or args.anim)

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        task = progress.add_task("[cyan]Processing asset bundles & compiling glTF...", total=None)
        try:
            results = pipeline.extract_character(
                chara_id=cid,
                output_dir=Path(args.out),
                body_id=args.body,
                tail_id=args.tail,
                build_assembled=build_assembled,
                rigged=rigged,
                animations=args.anim or None,
                animation_fps=args.fps,
            )
            progress.update(task, completed=100, description="[green]Extraction finished!")
        except Exception as e:
            console.print(f"[bold red]Extraction failed:[/bold red] {e}")
            sys.exit(1)

    if not results:
        console.print("[bold red]No 3D asset components could be generated for this character ID.[/bold red]")
        sys.exit(1)

    table = Table(title="Generated 3D glTF 2.0 Asset Deliverables")
    table.add_column("Modular Part", style="bold cyan")
    table.add_column("glTF Binary (.glb) File", style="white")
    table.add_column("File Size", style="green", justify="right")
    table.add_column("Compatibility", style="dim green")

    for part, path in results.items():
        size_str = f"{path.stat().st_size:,} bytes"
        table.add_row(part.capitalize(), str(path.resolve()), size_str, "Blender / Windows 3D / Unity / Godot")

    console.print(table)
    console.print(f"\n[bold green][OK] Successfully generated {len(results)} GLB files ready for 3D modeling![/bold green]\n")


def cmd_test(args):
    """Runs all automated unit and integration tests."""
    print_banner()
    console.print("[yellow]Running complete pipeline test suite...[/yellow]\n")

    loader = unittest.TestLoader()
    suite = loader.discover(str(PROJECT_ROOT / "tests"))
    runner = unittest.TextTestRunner(verbosity=2)
    res = runner.run(suite)

    if res.wasSuccessful():
        console.print("\n[bold green][OK] All automated tests passed with 100% compliance![/bold green]")
        sys.exit(0)
    else:
        console.print(f"\n[bold red][FAIL] Tests failed ({len(res.failures)} failures, {len(res.errors)} errors)[/bold red]")
        sys.exit(1)


def main():
    common_parser = argparse.ArgumentParser(add_help=False)
    common_parser.add_argument("--meta", help="Path to encrypted meta SQLite file", default=None)
    common_parser.add_argument("--data", help="Path to Persistent data directory", default=None)

    parser = argparse.ArgumentParser(
        prog="uma-chibi-pipeline",
        description="Umamusume Pretty Derby Chibi 3D Asset Reverse Engineering & Modular glTF Exporter",
        parents=[common_parser],
    )
    parser.add_argument("--version", action="version", version="%(prog)s 1.2.0")

    subparsers = parser.add_subparsers(dest="command", required=True)

    # Subcommand: list
    subparsers.add_parser(
        "list",
        parents=[common_parser],
        help="Scan and list all detected chibi models in local game files",
    )

    # Subcommand: list-animations
    p_anims = subparsers.add_parser(
        "list-animations",
        parents=[common_parser],
        help="List available in-game chibi AnimationClip asset bundles",
    )
    p_anims.add_argument("--filter", help="Substring filter (e.g. dance, idle, run)", default=None)
    p_anims.add_argument("--limit", type=int, default=40, help="Maximum rows to display (0 = all)")

    # Subcommand: extract
    p_extract = subparsers.add_parser(
        "extract",
        parents=[common_parser],
        help="Extract modular glTF 2.0 models for a character",
    )
    p_extract.add_argument("character_id", help="Character ID (e.g. 1001, 1007, or 1001_00)")
    p_extract.add_argument("-o", "--out", help="Output directory", default="./exports")
    p_extract.add_argument("--body", help="Body costume ID (default: auto)", default="auto")
    p_extract.add_argument("--tail", help="Tail ID", default="0001_00")
    p_extract.add_argument("--modular-only", action="store_true", help="Skip combined assembled.glb generation")
    p_extract.add_argument(
        "--rigged",
        action="store_true",
        help="Also export skeletal-rigged assembled_rigged.glb (m_BindPose + bone weights)",
    )
    p_extract.add_argument(
        "--anim",
        action="append",
        default=[],
        help="Embed in-game Unity AnimationClip (repeatable; implies --rigged)",
    )
    p_extract.add_argument(
        "--fps",
        type=int,
        default=24,
        help="Sampling FPS for embedded AnimationClips (default: 24)",
    )

    # Subcommand: test
    subparsers.add_parser(
        "test",
        parents=[common_parser],
        help="Execute automated unit and integration test suite",
    )

    # Subcommand: gui (optional)
    subparsers.add_parser(
        "gui",
        parents=[common_parser],
        help="Launch the Uma Chibi 3D Asset Studio Windows desktop GUI application",
    )

    args = parser.parse_args()

    if args.command == "list":
        cmd_list(args)
    elif args.command == "list-animations":
        cmd_list_animations(args)
    elif args.command == "extract":
        cmd_extract(args)
    elif args.command == "test":
        cmd_test(args)
    elif args.command == "gui":
        try:
            from gui.app import run_gui
            run_gui(meta_path=args.meta, data_root=args.data)
        except ImportError:
            console.print("[bold red]GUI module not found.[/bold red] Please ensure GUI dependencies are installed.")


if __name__ == "__main__":
    main()
