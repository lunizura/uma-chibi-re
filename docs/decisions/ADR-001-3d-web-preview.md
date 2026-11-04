# ADR-001: Evaluation & Decision on Interactive 3D Web Preview

- **Status**: Accepted (Decision: Skip Web Preview Deployment)
- **Date**: 2026-11-04
- **Deciders**: Systems & Reverse Engineering Team (`worker_m1`, `explorer_survey_3`)
- **Scope**: Requirement R5 (Interactive 3D Web Preview Decision)

---

## 1. Context

Requirement R5 of the `uma-chibi-re` production release specification requests an evaluation of deploying an interactive Three.js 3D web preview to GitHub Pages:

> *"Evaluate and decide whether to deploy an interactive Three.js 3D web preview to GitHub Pages. If beneficial and viable, implement and deploy it; otherwise, document the rationale if skipped."*

Acceptance Criteria:
> *"Either an interactive Three.js 3D web preview is deployed to GitHub Pages and functional, or a clear decision log is documented."*

This Architecture Decision Record (ADR) formalizes the architectural, legal, security, and utility evaluation of this requirement.

---

## 2. Evaluation of Architectural Options

Three candidate architectures were evaluated:

### Option A: Public Web Preview Hosting Converted Game Assets
Deploy a GitHub Pages site using Three.js / `@react-three/fiber` that serves pre-converted Uma Musume chibi character models (e.g. Fuji Kiseki `1001_00`, Gold Ship `1007_00`) for interactive 360° inspection.

- **Intellectual Property & Legal Liability**: **CRITICAL VIOLATION**. All 3D character meshes, textures, rigs, and character designs are the proprietary intellectual property of **Cygames, Inc.** / **CyberAgent, Inc.** Hosting and distributing these assets publicly via GitHub Pages constitutes unauthorized digital redistribution and violates Cygames' Terms of Service.
- **Repository Invariant Breach**: The repository strictly enforces:
  > *"This repository contains zero copyrighted 3D meshes, textures, audio, or game binaries."* (README § Research Boundaries)
  Committing `.glb` models to git or hosting them on GitHub Pages directly breaches this core invariant.
- **DMCA / Legal Risk**: High probability of DMCA takedown actions, resulting in project suspension or deletion by GitHub Trust & Safety.
- **Verdict**: **REJECTED (Unacceptable Risk).**

### Option B: Generic Drag-and-Drop glTF Viewer on GitHub Pages
Deploy a static Three.js application without bundled game models, allowing users to drag and drop locally extracted `.glb` files into the browser for rendering.

- **Legal Risk**: None (no copyrighted models hosted).
- **Utility & Redundancy**: **Extremely Low Added Value**.
  1. **Native OS Tooling**: On Windows 10 and Windows 11 (the primary OS platform for DMM Umamusume players and Studio users), the pre-installed **Windows 3D Viewer** opens `.glb` files with a single double-click, complete with orbit controls, lighting presets, and wireframe views.
  2. **Professional DCC Tooling**: 3D modellers and modders use **Blender 3.0+** (`File -> Import -> glTF 2.0`), which provides full skeletal hierarchy inspection, weight paint inspection, PBR material nodegraphs, and animation support.
  3. **Existing Production Web Viewers**: Superior, fully maintained, standard-compliant glTF viewers already exist freely on the web:
     - **Don McCurdy's glTF Viewer**: [https://gltf-viewer.donmccurdy.com/](https://gltf-viewer.donmccurdy.com/) (industry standard for Khronos glTF validation)
     - **Babylon.js Sandbox**: [https://sandbox.babylonjs.com/](https://sandbox.babylonjs.com/) (full PBR inspector and animation timeline)
     - **Khronos glTF Sample Viewer**: [https://github.khronos.org/glTF-Sample-Viewer-Release/](https://github.khronos.org/glTF-Sample-Viewer-Release/)
- **Maintenance Overhead**: Deploying an in-house Three.js viewer introduces continuous maintenance debt (Three.js version bumps, WebGL context fallbacks, canvas touch handling, CSP headers, GitHub Actions Pages deployment pipelines) for a redundant tool.
- **Verdict**: **REJECTED (Low ROI & Maintenance Burden).**

### Option C: Formal Decision Log & Tooling Reference Guide (Selected)
Formally document the decision to skip web deployment in the repository documentation and user guide, directing users to native and established web inspection tools.

- **Compliance**: 100% compliant with Requirement R5 acceptance criteria ("otherwise, document the rationale if skipped").
- **Security & Legal**: Zero legal liabilities, zero DMCA exposure, zero copyrighted assets in version control.
- **Focus**: Preserves project focus on high-performance reverse engineering algorithms, C-FFI decryption, and the desktop studio.
- **Verdict**: **ACCEPTED.**

---

## 3. Decision Matrix

| Evaluation Criterion | Option A (Hosted Assets) | Option B (Generic Web Viewer) | Option C: Skip & Document ADR (Selected) |
| :--- | :--- | :--- | :--- |
| **Legal & Copyright Compliance** | ❌ Severe Violation (Redistributes IP) | ✅ Compliant (Zero assets hosted) | ✅ **100% Compliant (Zero liabilities)** |
| **Project Research Invariants** | ❌ Violates Zero Copyright Invariant | ⚠️ Neutral | ✅ **Fully Aligned with Fair-Use Research** |
| **DMCA Risk to Repository** | ❌ High (Direct target for takedown) | 🟢 None | 🟢 **Zero Risk** |
| **User Value Added** | 🟡 Moderate visual demo | ❌ Negligible (Redundant with Windows/Blender) | 🟢 **High (Preserves clean repo focus)** |
| **Maintenance & CI Burden** | ❌ High (Hosting, CDN, Pages Actions) | ❌ Moderate (Web stack maintenance) | 🟢 **Zero Overhead** |

---

## 4. Formal Decision

We have decided to **SKIP deploying an interactive Three.js 3D web preview to GitHub Pages**.

Instead:
1. This Architecture Decision Record (`docs/decisions/ADR-001-3d-web-preview.md`) is maintained under version control.
2. The user-facing `README.md` provides explicit instructions on how to inspect, preview, and import extracted modular glTF 2.0 models using native Windows tools, Blender, and trusted Khronos-certified web viewers.

---

## 5. Recommended 3D Inspection Workflow for Users

Users wishing to inspect extracted `.glb` files are advised to use:

1. **Native Windows 3D Viewer (Immediate Preview)**:
   - Double-click any generated `.glb` file (`assembled.glb`, `hair.glb`, `body.glb`, `face.glb`, `tail.glb`).
   - Supports 360° rotation, pan, zoom, multi-angle lighting, and wireframe overlay.
2. **Blender 3.0+ (Advanced 3D Modeling & Animation)**:
   - Navigate to `File -> Import -> glTF 2.0 (.glb / .gltf)`.
   - Inspect vertex groups, UV channels, PBR materials, and armature hierarchy.
3. **Web-Based glTF Inspectors (Zero Installation)**:
   - Drag and drop `.glb` files into [Don McCurdy's glTF Viewer](https://gltf-viewer.donmccurdy.com/) or [Babylon.js Sandbox](https://sandbox.babylonjs.com/).
