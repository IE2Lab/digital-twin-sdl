# 02. What You Can Do With This Digital Twin

This twin is an interactive engineering workbench for **pre-procurement sizing, protocol design, formulation-deck planning, and operator training**.

---

## 1. Core Capabilities

### A. 3D Glovebox Sizing & Collision Verification
- Test candidate Argon glovebox enclosures (e.g., 4-glove `2200 × 900 × 900 mm` vs. compact `1800 × 780 × 900 mm`) against real equipment footprints.
- Verify **wall clearances** and **floor non-overlap** for the Opentrons OT-2, two Dobot MG400 bases/risers, MTI MSK-160E crimper, trays, jigs, and reject bins.
- Validate **Dobot MG400 analytical IK** (including J1 ±160° rear cable dead-zones, J2/J3 limits, elbow linkage stops, and vertical + horizontal 3D approach vectors) with `< 0.01 mm` agreement against MuJoCo forward kinematics.
- Run dense **MuJoCo 3D trajectory collision sweeps** across all 17 pick-and-place routes (catching arm-to-OT-2, arm-to-crimper, arm-to-wall, and inter-arm collisions).
- Generate annotated **2D CAD floor plans** showing annular reach envelopes, dead-zone wedges, and green/red route vectors.

### B. Combinatorial Electrolyte Formulation Feasibility & Deck Sizing
- Solve exact volumetric stock-mixing recipes ($A v = b, \, v \ge 0$) for multi-salt, multi-solvent, multi-additive **LIB (LFP)** and **Sodium Metal (SMB)** electrolyte grids.
- Catch **unreachable formulations** before running the robot (e.g., salt molarity exceeding stock solubility ceilings or missing pure co-solvent stocks).
- Enforce **strict Li vs. Na stock segregation** at the solver level (a Li formulation can never draw from a Na stock and vice versa).
- Flag **OT-2 P300 minimum-volume warnings** (`< 20 µL`), **high-viscosity pipetting slowdowns** (`> 10 cP`), and **high-volatility glovebox evaporation risks** (`> 25 µL/hr`, e.g., DME).

### C. Pipelined Workflow, Bottleneck & Autonomy Simulation
- Simulate parallel operation of **Opentrons OT-2** (lookahead pre-mixing + split-dose dispensing), **Dobot MG400 #1** (stacking + vision QC), **Dobot MG400 #2** (crimping + OCV triage), and **MTI MSK-160E** (18 s crimp cycles).
- Measure **Gross vs. Net Good (OCV-passing) throughput (cells/hr)** under realistic assembly faults (Na-metal foil adhesion, separator static cling, high-viscosity dosing, post-crimp OCV shorts).
- Identify the exact **hardware bottleneck** via active subsystem utilization and pipelined execution Gantt charts.
- Quantify **Unattended Autonomy** (maximum cells fabricated before the first antechamber purge/restock and which consumable runs out first: tips, mixing wells, stocks, coin-cell parts, or the 48-cell output tray).
- Quantify **Li ↔ Na changeover downtime** (pipeline drain + crimper die dry-wipe + end-effector PTFE swap/wipe).

### D. Live Interactive 3D Animation & Shareable Video/GIF Export
- Watch the entire robotic platform operate end-to-end in **real-time 60 FPS interactive MuJoCo 3D** (freely orbiting/zooming while the OT-2 gantry, both Dobot arms, crimper ram, OCV pogo probe, moving coin cells, and progressive 48-cell output tray animate directly from the SimPy schedule).
- Export HUD-annotated **animated GIFs or MP4 videos** for lab reviews, grant proposals, and safety sign-offs.

---

## 2. CLI Cookbook

All commands run from the repository root using `.venv`:

### Run the Complete Coupled Validation Suite
Validates both the `2200×900` baseline and `1800×780` stress-test layouts, couples MuJoCo transit times into all three campaigns (`LFP LIB`, `SMB Na-Metal`, `Dual Mixed`), renders 2D/3D visuals, and generates `outputs/validation_report.md` + `outputs/validation_summary.json`:
```bash
.venv/bin/python -m odacell_twin run-all --output-dir outputs
```

### Validate a Custom Glovebox Layout YAML
```bash
.venv/bin/python -m odacell_twin validate-layout \
  --layout configs/glovebox_layout.yaml \
  --output-dir outputs \
  --render
```

### Run a Single Coupled Workflow Campaign
```bash
# Sodium Metal Battery campaign with realistic stochastic faults
.venv/bin/python -m odacell_twin run-workflow \
  --layout configs/glovebox_layout.yaml \
  --campaign configs/campaign_smb_na.yaml \
  --seed 42

# Ideal fault-free upper-bound throughput baseline
.venv/bin/python -m odacell_twin run-workflow \
  --campaign configs/campaign_lfp_lib.yaml \
  --no-faults
```

### Watch Live Interactive 3D Animation (macOS uses `mjpython`; Linux uses `python`)
```bash
# 5x real-time speed (~15–20 s per coin cell) with live terminal telemetry
.venv/bin/mjpython -m odacell_twin animate \
  --campaign configs/campaign_dual_mixed.yaml \
  --speed 5

# Real-time (1x) continuous loop starting at t = 60 s
.venv/bin/mjpython -m odacell_twin animate \
  --campaign configs/campaign_smb_na.yaml \
  --speed 1 --start-s 60 --loop
```

### Export Animated GIF / MP4 With Live HUD Banner
```bash
# Full overview GIF (works everywhere via Pillow; outputs .mp4 if ffmpeg is installed)
.venv/bin/python -m odacell_twin animate \
  --campaign configs/campaign_dual_mixed.yaml \
  --export outputs/odacell_animation.gif \
  --speed 15 --fps 12 --duration-s 220 --camera iso_overview

# Close-up of the OT-2 -> Dobot #1 -> Jig -> Dobot #2 -> Crimper transfer corridor
.venv/bin/python -m odacell_twin animate \
  --campaign configs/campaign_dual_mixed.yaml \
  --export outputs/odacell_closeup.gif \
  --speed 12 --fps 12 --duration-s 180 --camera handoff_closeup
```

### Run Automated Verification Tests
```bash
.venv/bin/pytest -v
```
