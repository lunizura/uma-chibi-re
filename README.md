# uma-chibi-re

[![CI](https://github.com/lunizura/uma-chibi-re/actions/workflows/ci.yml/badge.svg)](https://github.com/lunizura/uma-chibi-re/actions)
[![Release: v1.2.0](https://img.shields.io/badge/Release-v1.2.0-blue.svg)](https://github.com/lunizura/uma-chibi-re/releases)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![GUI: CustomTkinter Studio](https://img.shields.io/badge/GUI-CustomTkinter%20Dark-blueviolet.svg)]()
[![Platform: Windows x64](https://img.shields.io/badge/Platform-Windows%20x64-0078d4.svg)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Format: glTF 2.0](https://img.shields.io/badge/glTF-2.0%20Compliant-green.svg)](https://www.khronos.org/gltf/)
[![Architecture: Modular 3D](https://img.shields.io/badge/3D-Modular%20(Hair%2BBody%2BFace%2BTail)-purple.svg)]()

High-performance, offline reverse engineering and 3D asset extraction pipeline for **Umamusume: Pretty Derby** Chibi (mini) character models. Available as both a **standalone Windows Desktop Studio application** and an **interactive CLI pipeline**.

Bypasses multi-layer client-side security (AES-256-CBC SQLite database encryption and rolling 88-byte XOR keystream de-obfuscation) to extract modular 3D components directly into Khronos-compliant binary **glTF 2.0 (`.glb`)** containers ready for Blender, Godot, Unity, or Windows 3D Viewer.

![uma-chibi-re pipeline overview diagram](docs/assets/showcase.png)

*Pipeline overview diagram (illustration, not a screenshot): local game cache → metadata decryption → vectorized bundle decryption → modular glTF 2.0 compilation. Output sizes shown are the example values from the table below; no game assets are distributed with this repository.*

---

## Desktop Studio (GUI Edition)

The repository provides **Uma Chibi 3D Asset Studio**, an immersive desktop application built with `customtkinter` featuring Windows 10/11 DWM dark title bar integration, a custom multi-resolution application icon, and asynchronous multi-threaded extraction.

### Core Features

- **Auto-Detection Engine**: Automatically locates your local Steam or DMM Umamusume `Persistent/meta` database and `Persistent/dat` asset cache on startup.
- **Debounced Search**: 150ms real-time search filtering across character Japanese/English names, numeric character IDs, and costume tags.
- **Multi-Selection & Batch Export**: Interactive card gallery with per-card checkboxes, *Select All*, *Clear*, and dynamic selection ratio indicator (`X / Y shown (Z total selected)`).
- **Live Model Inspection**: Selecting any character displays an inspector card showing character name, costume variant tag, 64-bit encryption key (`0x...`), and hair asset bundle hash.
- **Modular & Rigged glTF Selectors**: Granular extraction toggles allowing you to export any combination of `assembled.glb`, `assembled_rigged.glb` (with optional in-game `AnimationClip` names), `hair.glb`, `body.glb`, `face.glb`, and `tail.glb`.
- **Costume Variant Switcher**: Option dropdown to swap bodies between Signature Racewear (`auto`), Tracen School Uniform (`0002_00`), Winter Uniform (`0003_01`), and Gym Uniform (`0005_00`).
- **Async Background Worker**: Dedicated non-blocking daemon worker threads (`WorkerTask`) running through thread-safe queues, driving a dynamic progress bar (0.0 to 1.0) and monospace timestamped execution console.
- **Native Explorer Reveal**: One-click "Open Folder" button opening the destination export directory directly in Windows Explorer (`os.startfile`).
- **Native Windows Dark Styling**: Immersive dark frame via `ctypes.windll.dwmapi` (`DWMWA_USE_IMMERSIVE_DARK_MODE`) and bespoke high-DPI desktop icon (`assets/app_icon.ico`).

### Three Launch Modes

#### Mode 1: Standalone Portable Executable (Zero Python Setup)
Download `UmaChibiStudio.exe` from [GitHub Releases v1.2.0](https://github.com/lunizura/uma-chibi-re/releases/tag/v1.2.0). Run directly without installing Python, dependencies, or C compilers:

```powershell
.\UmaChibiStudio.exe
```

#### Mode 2: Dedicated GUI Launcher Script
Run from source using the dedicated launcher entrypoint:

```bash
python gui_app.py
# Or supply custom game paths:
python gui_app.py --meta "C:/Path/To/meta" --data "C:/Path/To/Persistent"
```

#### Mode 3: Integrated CLI Subcommand
Launch the studio directly from the core CLI tool:

```bash
python -m cli.main gui
python -m cli.main gui --meta "C:/Path/To/meta" --data "C:/Path/To/Persistent"
```

---

## Technical Architecture

```mermaid
flowchart TD
    subgraph Storage ["Umamusume Local Game Storage"]
        MetaDB["Persistent/meta\n(AES-256-CBC Encrypted SQLite)"]
        AssetDat["Persistent/dat/xx/HASH\n(Obfuscated UnityFS Bundles)"]
    end

    subgraph Phase1 ["1. Metadata Decryption & Indexing"]
        KeyGen["Key Derivation\nkey_global[i] ^ base_key[i % 13]"]
        SQLMC["SQLite3MultipleCiphers C-FFI\n(sqlite3mc_x64.dll)"]
        MetaIndex["Asset Catalog\n(Hash, Size, 64-bit Bundle Key 'e')"]
    end

    subgraph Phase2 ["2. Vectorized Bundle Decryption"]
        KeySchedule["Keystream Generator\n88-Byte Cyclical Matrix"]
        NumPyXOR["Vectorized NumPy Rolling XOR\n(Phase shift: 256 % 88 = 80)\n73.8x Speedup (19ms / 5MB)"]
        PlainUnityFS["Decrypted UnityFS Stream\n(Header b'UnityFS' intact)"]
    end

    subgraph Phase3 ["3. Modular 3D glTF Compilation"]
        UnityPy["UnityFS Deserializer\n(Mesh channels & Texture2D)"]
        UVNorm["UV Space Normalization\n(Invert V: 1.0 - v)"]
        GLTF["Standalone glTF 2.0 Binary Builder\n(Buffers, Views, Accessors, Embedded PNGs)"]
    end

    subgraph Deliverables ["Modular Deliverables"]
        Hair["hair.glb\n(Hair & Head Accessories)"]
        Body["body.glb\n(Chibi Outfit & Physique)"]
        Face["face.glb\n(Mouth, Eyes, Brows, Cheeks)"]
        Tail["tail.glb\n(Animated Tail Rig)"]
        Assembled["assembled.glb\n(Full Composite Avatar)"]
    end

    MetaDB --> KeyGen --> SQLMC --> MetaIndex
    AssetDat & MetaIndex --> KeySchedule --> NumPyXOR --> PlainUnityFS
    PlainUnityFS --> UnityPy --> UVNorm --> GLTF
    GLTF --> Hair & Body & Face & Tail & Assembled
```

---

## Key Reverse Engineering Discoveries

### 1. SQLite3MultipleCiphers AES-256-CBC (`meta`)
The client's asset catalog (`Persistent/meta`) is encrypted with SQLite3MultipleCiphers in CBC mode. Standard SQLite drivers fail with `file is not a database`. The encryption key is derived by cyclical XOR between two hardcoded byte vectors:

$$\text{Key}[i] = \text{Key}_{\text{global}}[i] \oplus \text{Key}_{\text{base}}[i \pmod{13}]$$

- $\text{Key}_{\text{base}}$ (13 bytes): `[0xF1, 0x70, 0xCE, 0xA4, 0xDF, 0xCE, 0xA3, 0xE1, 0xA5, 0xD8, 0xC7, 0x0B, 0xD1]`
- $\text{Key}_{\text{global}}$ (33 bytes): `[0x36, 0x23, 0x6B, 0x4C, 0x2A, 0x39, ... 0x37, 0x24, 0x53]`

The resulting 33-byte key is passed to `sqlite3_key` via C-FFI (`ctypes`) to open table `a` containing asset paths, hashes, and per-bundle encryption seeds.

### 2. UnityFS 88-Byte Rolling XOR Scheme
Asset bundles in `Persistent/dat/{hash[:2]}/{hash}` utilize a selective stream cipher:
- **Bytes `0..255`**: Unencrypted raw headers (`UnityFS\x00...`), preserving directory block offsets.
- **Bytes `256..end`**: Rolling XOR against an 88-byte schedule generated from Cygames' 11-byte base array and the asset's specific 64-bit integer key $e$:

$$K[8i + j] = \text{BaseKeys}[i] \oplus e_{\text{bytes}}[j] \quad (0 \le i < 11, \; 0 \le j < 8)$$

### 3. Vectorized Keystream Acceleration (73.8x Speedup)
Standard byte-by-byte Python loops require over 1.4 seconds per 5 MB bundle. By mapping the array to NumPy uint8 buffers and tiling the 88-byte keystream with phase offset $(256 \pmod{88} = 80)$:

```python
start_phase = 256 % 88  # 80
keystream = np.tile(schedule, (payload_len // 88) + 2)[start_phase : start_phase + payload_len]
buffer[256:] ^= keystream
```

Decryption throughput drops from **1,436 ms** down to **19.4 ms** (a **73.8x performance increase**).

---

## Installation & Setup

### Prerequisites
- Python 3.9+ (Python 3.10+ recommended)
- Windows x64 (Windows 10/11)
- Installed Umamusume Pretty Derby (Steam or DMM client)

```bash
git clone https://github.com/lunizura/uma-chibi-re.git
cd uma-chibi-re
pip install -r requirements.txt
```

---

## CLI Usage

### 1. Scan Local Chibi Models
Scans your local game cache and displays an indexed table of discovered character models, hashes, and encryption keys:

```bash
python -m cli.main list
```

### 2. Extract Modular 3D Components
Extracts a character into separate modular `.glb` models and a unified assembled avatar:

```bash
# Extract Special Week (1001_00)
python -m cli.main extract 1001_00 -o exports

# Extract Gold Ship (1007_00) with custom outfit
python -m cli.main extract 1007_00 -o exports --body 0002_00

# Extract skeletal-rigged GLB (m_BindPose + bone weights) with in-game dance animations (v1.2.0)
python -m cli.main list-animations --filter dance
python -m cli.main extract 1005_00 -o exports --rigged --anim dance01_loop --fps 24
```

#### Generated Outputs (`exports/chibi_1001_00/`)
| File | Size | Description |
| :--- | :--- | :--- |
| `hair.glb` | ~108 KB | Character hair mesh, ears, ribbons, and diffuse texture |
| `body.glb` | ~311 KB | Outfit mesh, arms, shoes, and uniform texture |
| `face.glb` | ~68 KB | Face geometry (eyes, brows, cheeks, mouth expressions) |
| `tail.glb` | ~10 KB | Tail mesh and hair gradient texture |
| `assembled.glb` | ~497 KB | Complete multi-node scene with all components aligned |
| `assembled_rigged.glb` | ~520 KB+ | *(Optional `--rigged` / `--anim`)* Full Transform bone hierarchy, `m_BindPose` inverse bind matrices, `JOINTS_0`/`WEIGHTS_0` skinning, bone-parented head/hair/face/tail, and decoded Unity `AnimationClip` tracks |

### 3. Run Automated Tests
Executes the test suite validating crypto reversibility, database queries, GUI state machine, and binary glTF compliance:

```bash
python -m cli.main test
# Or run unittest discovery directly (matches CI):
python -m unittest discover tests -v
```

> **CI vs. Local Scope:** Locally with the game installed, all **68 tests** execute (including real-game rigged + animated `.glb` export and hair/face/tail prefab rig extraction). In headless GitHub Actions CI (where proprietary game files are intentionally absent), **53 unit tests** execute while local-game integration test classes (`TestMetaReader`, `TestPipeline`, and `TestRiggedRealGameIntegration`) skip gracefully via `unittest.SkipTest`.

---

## Building Standalone Executable (PyInstaller)

To compile `UmaChibiStudio.exe` from source on Windows:

```powershell
# 1. Ensure build tools are installed
pip install pyinstaller

# 2. Run automated build script
python scripts/build_exe.py

# Or build via PyInstaller spec directly:
pyinstaller UmaChibiStudio.spec
```

The compiled standalone executable is emitted to `dist/UmaChibiStudio.exe` (~34 MB) with embedded `sqlite3mc_x64.dll` C-FFI runtime, CustomTkinter theme assets, and application icon.

---

## 3D Model Inspection & Architecture Decision (ADR-001)

### Inspecting Extracted Models
All extracted `.glb` files conform to the strict Khronos glTF 2.0 specification:

1. **Native Windows 3D Viewer (Instant)**:
   - Double-click any `.glb` file (`assembled.glb`, `hair.glb`, etc.) on Windows 10/11 for immediate 360° inspection and lighting controls.
2. **Blender (3.0+) Workflow**:
   - Navigate to `File -> Import -> glTF 2.0 (.glb/.gltf)`.
   - Select `assembled.glb` for the unified model, or import individual parts (`hair.glb`, `body.glb`, `face.glb`, `tail.glb`) for custom kitbashing, rigging, and shader development.
3. **Web-Based glTF Viewers**:
   - Drag and drop `.glb` files into [Don McCurdy's glTF Viewer](https://gltf-viewer.donmccurdy.com/) or [Babylon.js Sandbox](https://sandbox.babylonjs.com/).

### Architectural Decision on Web Preview (R5)
Requirement R5 evaluated whether to deploy an interactive Three.js 3D web preview to GitHub Pages. As formalized in **[ADR-001: Evaluation & Decision on Interactive 3D Web Preview](docs/decisions/ADR-001-3d-web-preview.md)**, web preview deployment is intentionally **skipped**:
- **Copyright & DMCA Invariants**: Publicly hosting or distributing proprietary Cygames 3D character assets online directly violates copyright boundaries and exposes the repository to DMCA takedown actions.
- **Existing Superior Tooling**: Native Windows 3D Viewer, Blender, and certified Khronos web viewers render bespoke in-browser viewers redundant with zero added utility.
- See the full architectural decision record at [`docs/decisions/ADR-001-3d-web-preview.md`](docs/decisions/ADR-001-3d-web-preview.md).

---

## Research Boundaries & Legal Notice
- **No Copyrighted Files**: This repository contains **zero copyrighted 3D meshes, textures, audio, or game binaries**.
- **Offline Client Operation**: This software runs strictly offline against files already downloaded by the legal game client on the user's local machine. It does not interface with Cygames servers, inject into live game memory, or modify game execution.
- **Educational & Interoperability Research**: Provided strictly for reverse engineering education, data format research, and personal 3D modeling interoperability under fair use principles.

### Bundled Native Dependency Provenance (`sqlite3mc_x64.dll`)
- **Upstream Project:** [SQLite3MultipleCiphers](https://github.com/utelle/SQLite3MultipleCiphers) (Ulrich Telle)
- **Version:** `1.5.3.0` (`sqlite3_libversion()` = `3.39.4`, original filename `sqlite3mc.dll`)
- **File Size:** `1,955,840` bytes (`1.87 MiB`)
- **SHA-256:** `3F609C066A5840C75E6AAF05BE857768C7327950B32940DCBC0660000050E1F9`

Verify locally on Windows PowerShell:
```powershell
Get-FileHash uma_core\sqlite3mc_x64.dll -Algorithm SHA256
```

---

## Author
Built by **[lunizura](https://github.com/lunizura)** (`izu`) — Cybersecurity & Systems Engineering.
