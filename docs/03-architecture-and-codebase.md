# 03. Architecture & Codebase Reference

This document maps every file, data schema, kinematic equation, and simulation loop in the repository.

---

## 1. Repository Layout

```text
digital-twin-sdl/
├── configs/                          # Single source of truth (YAML)
│   ├── glovebox_layout.yaml          # Validated 2200x900x900 mm 4-glove Argon layout
│   ├── glovebox_compact_1800.yaml    # 1800x780x900 mm stress-test comparison layout
│   ├── campaign_lfp_lib.yaml         # 18-formulation LIB (LFP) electrolyte campaign
│   ├── campaign_smb_na.yaml          # 17-formulation Sodium Metal (SMB) campaign
│   └── campaign_dual_mixed.yaml      # Mixed LIB + SMB campaign exercising Li<->Na changeover
├── docs/                             # Engineering documentation (this folder)
├── src/odacell_twin/                 # Core Python package
│   ├── models.py                     # Pydantic schemas for layouts, stocks, campaigns, recipes
│   ├── formulation.py                # Liquid-stock linear mixing solver & feasibility checks
│   ├── hal.py                        # Hardware Abstraction Layer (SimPy resources & telemetry spans)
│   ├── workflow_sim.py               # Layer 1: SimPy discrete-event workflow & autonomy simulator
│   ├── kinematics.py                 # Dobot MG400 exact 4-DOF analytical FK/IK & trapezoidal timing
│   ├── mujoco_scene.py               # Layer 3: Programmatic MuJoCo MJCF 3D scene generator
│   ├── layout_validator.py           # Containment, IK, MuJoCo collision sweeps & static renders
│   ├── animator.py                   # SimPy-to-MuJoCo live 60 FPS animator & GIF/MP4 exporter
│   ├── reporting.py                  # 2D CAD workspace plots, 4-panel dashboard & Markdown reports
│   ├── cli.py                        # CLI entrypoints (`validate-layout`, `run-workflow`, `run-all`, `viewer`, `animate`)
│   └── __main__.py                   # Enables `python -m odacell_twin`
└── tests/                            # Pytest verification suite (10 tests)
    ├── test_formulation.py           # Stock solver, solubility limits, volatility, Li/Na segregation
    ├── test_workflow_sim.py          # Deterministic throughput, changeover & segregated tips
    ├── test_kinematics_mujoco.py     # FK/IK round-trip (<0.05 mm), 2200 PASS vs 1800 FAIL
    └── test_animator.py              # Continuous timeline playback & GIF export
```

---

## 2. Data & Physics Coupling Between Modules

1. **`models.py`** parses YAML configurations via Pydantic v2 (`LayoutConfig`, `CampaignConfig`, `StockSolution`, `StationConfig`, `MixRecipe`), enforcing invariant checks at load time (e.g., `split_dose_ratio` sums to `1.0`, stock `solvent_fractions` sum to `1.0`).
2. **`formulation.py`** solves non-negative bounded least squares (`scipy.optimize.lsq_linear`) for each target formulation over strictly chemistry-compatible stocks (`Li`+`neutral` or `Na`+`neutral`):
   - Total volume conservation: $\sum_i v_i = V_{\text{batch}}$
   - Salt molarity balance: $\sum_i C_{i,s} v_i = C_{\text{target},s} V_{\text{batch}}$
   - Solvent volume-fraction balance: $\sum_i f_{i,k} v_i = f_{\text{target},k} V_{\text{batch}}$
   - Mixture viscosity via Grunberg–Nissan log-linear mixing: $\ln(\mu_{\text{mix}}) = \sum_i x_i \ln(\mu_i)$
   - Effective glovebox evaporation rate: $E_{\text{mix}} = \sum_i x_i E_i$
3. **`kinematics.py`** implements the exact analytical 4-DOF kinematics of the **Dobot MG400** parallelogram linkage:
   - Link geometry: $L_{0,r} = 43.5\text{ mm}$, $L_1 = 175.0\text{ mm}$, $L_2 = 175.0\text{ mm}$, $L_{\text{flange},r} = 46.5\text{ mm}$ ($\max r = 440.0\text{ mm}$), shoulder pivot $z_{\text{shoulder}} = 110.0\text{ mm}$ above base + $60.0\text{ mm}$ riser pedestal, end-effector length $L_{\text{ee}} = 85.0\text{ mm}$.
   - Joint limits: $J_1 \in [-160^\circ, +160^\circ]$ relative to `base_yaw_deg`, $J_2 \in [-25^\circ, +85^\circ]$, $J_{3,\text{abs}} \in [-25^\circ, +105^\circ]$, $J_4 \in [-360^\circ, +360^\circ]$, plus elbow included-angle mechanical stop check ($[22^\circ, 165^\circ]$).
   - MuJoCo serial conversion (`dobots_to_mujoco_qpos`): maps $(J_1, J_2, J_{3,\text{abs}}, J_4)$ to `[j1, j2, j3_abs - j2, -j3_abs, j4]`, preserving the physical parallelogram constraint that keeps the tool flange strictly vertical in world space.
   - Travel time estimation (`compute_trapezoidal_move_time_s`): computes joint-synchronized trapezoidal velocity profiles at a conservative glovebox speed of `180 deg/s` (MG400 rated `300 deg/s`) and `360 deg/s²` acceleration.
4. **`mujoco_scene.py`** programmatically generates the complete MJCF XML (`build_mujoco_xml`) with strict collision bitmasks:
   - `MASK_ENV = 1` (glovebox walls, OT-2 structural pillars/plinth/top frame, MTI crimper base/spine/upper head, camera housing)
   - `MASK_ARM1 = 2` (Stacker Arm moving links)
   - `MASK_ARM2 = 4` (Crimper Arm moving links)
   - Adjacent links on the same arm do not self-collide, while any moving link colliding with `MASK_ENV` or the other arm triggers a contact in `data.contact`.
   - Non-colliding (`contype=0, conaffinity=0`) articulated joints animate the **OT-2 3-axis gantry (`ot2_x`, `ot2_y`, `ot2_z`)**, **crimper ram (`crimper_ram_z`)**, **OCV pogo probe (`ocv_probe_z`)**, **in-flight coin cells (`active_cell_stacker`, `active_cell_crimper`, `arm1_carried_part`)**, and **24 progressive output-carrier cells (`output_cell_0..23_z`)**.
5. **`layout_validator.py`** executes a 4-stage check (`validate_layout_and_kinematics`):
   - Glovebox wall clearance & 2D floor footprint non-overlap.
   - Analytical IK + MuJoCo TCP cross-check (`data.site_xpos`) for every station target and 3D approach waypoint (`approach_offset_xyz_mm`).
   - Dense 4-waypoint (`src_pick -> src_approach -> dst_approach -> dst_pick`) trajectory sweeps across all 17 workflow routes while parking the opposing arm in a safe posture.
   - Exports `kinematic_transit_s[(robot, src, dst)]` into Layer 1.
6. **`hal.py` & `workflow_sim.py`** run the pipelined SimPy discrete-event simulation:
   - Exclusive `simpy.Resource` locks for `ot2`, `stacker_arm`, `crimper_arm`, `crimper`, `dosing_nest`, `assembly_jig`, and `ocv_station`.
   - **Lookahead pipelining:** While Dobot #1 fabricates replicates of formulation $i$, the OT-2 concurrently pre-mixes formulation $i+1$; once Dobot #1 completes the unsealed stack at `assembly_vision_jig`, Dobot #2 takes over asynchronously for crimping and OCV triage while Dobot #1 starts the next cell.
   - Every hardware action logs an `ActivitySpan` with `(resource, task, cell_id, start_s, end_s, chemistry, from_pose, pick_station, place_station)`.
7. **`animator.py`** indexes those `ActivitySpan` records via binary search (`bisect`) and evaluates continuous, smoothstep-eased (`3u² - 2u³`) 6-segment robot trajectories, OT-2 plunges, crimper strokes, OCV probes, and dynamic coin-cell positions at any arbitrary timestamp $t$ for both 60 FPS live playback (`mujoco.viewer.launch_passive`) and HUD-annotated GIF/MP4 export.

---

## 3. Configuration Schema Highlights

Key fields in `configs/glovebox_layout.yaml`:
- `robots.<arm>.base_yaw_deg`: Rotates the physical Dobot base on the breadboard so its `±160°` rear cable dead-zone points into unused space (`-35°` for Stacker Arm, `-55°` for Crimper Arm).
- `robots.<arm>.riser_height_mm`: `60.0 mm` aluminum pedestal under each Dobot MG400 so the tool flange clears both low trays (`55 mm`) and elevated stations (`ot2_dosing_nest` at `125 mm`, `crimper_die` at `155 mm`).
- `stations.<name>.approach_offset_xyz_mm`: Full 3D entry/exit vector relative to target—enables **horizontal C-frame front entry** (`[0, -95, 12]`) into the MTI crimper and **horizontal side entry** (`[130, 0, 30]`) through the open right side of the OT-2.
