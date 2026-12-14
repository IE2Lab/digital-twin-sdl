# ODACell v2 Dual-Chemistry Digital Twin (LIB LFP + Sodium Metal)

A coupled **Layer 1 (SimPy Workflow & Throughput)** + **Layer 3 (MuJoCo 3D Glovebox Layout & Kinematics)** digital twin for an **ODACell v2-class** robotic coin-cell platform operating inside an Argon glovebox.

## Architecture

- **Hardware Baseline:** Opentrons OT-2 liquid handler (right side panel open for Slot 3 handoff) + 2× Dobot MG400 4-axis arms on 60 mm risers + MTI MSK-160E electric coin-cell crimper + overhead OpenCV Vision QC camera + post-crimp OCV/ACIR triage station + 48-cell removable output carrier (manual transfer to external cyclers).
- **Target Chemistries:**
  - **LIB (LFP Cathode):** Graphite \|\| LFP CR2032 cells with carbonate/fluorinated solvents, LiPF₆/LiFSI/LiTFSI salts, and FEC/VC additives.
  - **Sodium Metal Battery (SMB):** Na-metal foil \|\| cathode/Cu CR2032 cells with glyme/ether/carbonate solvents and NaPF₆/NaFSI/NaOTf/NaClO₄ salts.
  - **Strict Li/Na Segregation:** Separate OT-2 tip racks, mixing plates, stock racks, and automated crimper/end-effector dry-wipe changeover between chemistries.
- **Physics-to-Workflow Coupling:** Layer 3 validates 3D glovebox containment, Dobot MG400 analytical IK + MuJoCo TCP accuracy (< 1 mm), and dense trajectory collision checks, then feeds exact kinematic joint-space transit durations directly into Layer 1 SimPy.

## Quickstart

```bash
# Run full coupled Layer 3 + Layer 1 validation suite, plots, MuJoCo renders, and Markdown report
.venv/bin/python -m odacell_twin run-all --output-dir outputs

# Validate a specific glovebox layout and render 3D camera views
.venv/bin/python -m odacell_twin validate-layout --layout configs/glovebox_layout.yaml --render

# Run a single SimPy campaign coupled to MuJoCo kinematic transit times
.venv/bin/python -m odacell_twin run-workflow --campaign configs/campaign_smb_na.yaml

# Launch LIVE interactive 3D workflow animation in MuJoCo (use mjpython on macOS!)
.venv/bin/mjpython -m odacell_twin animate --campaign configs/campaign_dual_mixed.yaml --speed 5

# Export an animated 3D GIF/MP4 of the robotic platform fabricating coin cells (with telemetry HUD)
.venv/bin/python -m odacell_twin animate --campaign configs/campaign_dual_mixed.yaml --export outputs/odacell_animation.gif --speed 15 --duration-s 220

# Launch static interactive 3D MuJoCo glovebox inspector
.venv/bin/mjpython -m odacell_twin viewer --layout configs/glovebox_layout.yaml

# Run unit & integration test suite
.venv/bin/pytest -v
```

## Rendering the platform

The four views in `outputs/` show the cutaway glovebox, top-down layout, handoff corridor and overhead QC camera. The camera starts below its lens so the housing stays out of the inspection image. The static scene shows six example finished cells. Playback fills the 48 positions from the simulated releases.

`run-all`, `validate-layout --render` and `animate --export` accept `--renderer`.

| Renderer | When to use it |
| --- | --- |
| `auto` (default) | Tries Blender for stills. Uses native MuJoCo for animation and when Blender is unavailable. Falls back to CPU ray casting if OpenGL cannot start. |
| `blender` | Cycles lighting, contact shadows, bevels, equipment labels and material finishes. Install Blender separately (tested with 5.0.1) on PATH or in `/Applications/Blender.app`. Runs in a separate background process. |
| `mujoco` | Fast OpenGL previews with the same geometry as the live viewer. |
| `cpu` | Headless rendering of the MuJoCo solids with simpler lighting. Requires only the project dependencies. |

To reproduce the detailed stills and the close-up animation, run

```bash
.venv/bin/python -m odacell_twin validate-layout --render --renderer blender
.venv/bin/python -m odacell_twin animate --export outputs/odacell_animation.gif \
  --renderer blender --camera handoff_closeup --speed 16 --fps 10 --duration-s 220
```

All renderers use MuJoCo poses in metres. The front and side walls are hidden for visibility and retain their collision masks. Equipment finishes, mounts, small hardware and labware are illustrative. Only collision-enabled geometry participates in route validation. Use the 2D plan and validation report for clearances.

## Documentation

Full technical, scientific, and procurement documentation lives in [`docs/`](docs/index.md):

1. [Why a Digital Twin?](docs/01-why-digital-twin.md) — Feasibility, ROI, the AI discovery caveat, and the 3-layer architecture
2. [What You Can Do With It](docs/02-capabilities-and-workflows.md) — Capabilities overview and CLI cookbook
3. [Architecture & Codebase Reference](docs/03-architecture-and-codebase.md) — Modules, Dobot MG400 kinematics, MuJoCo MJCF, and SimPy DES
4. [LIB (LFP) + Sodium Metal Engineering](docs/04-chemistry-and-glovebox.md) — Argon glovebox constraints, Na-foil handling, DME volatility, and Li↔Na segregation
5. [Translating to Real Hardware (Sim-to-Real)](docs/05-sim-to-real-translation.md) — HAL driver mapping, breadboard calibration, and phased commissioning
6. [Validation Findings & Case Studies](docs/06-validation-findings.md) — Defects caught pre-hardware, 2200×900 vs. 1800×780 sizing, and throughput KPIs
7. [Hardware BOM & Cost Estimate (USD)](docs/07-hardware-bom-and-cost.md) — Itemized budget across Lean, Standard Research, and Premium MBraun tiers
