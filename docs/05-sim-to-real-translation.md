# 05. Translating the Digital Twin to Real Robotic Platform Operation (Sim-to-Real)

A digital twin is only as useful as its bridge to real hardware. This repository is architected so that **the YAML layout, formulation recipes, safety locks, and orchestration state machine carry directly onto the physical ODACell v2-class rig**—replacing only the bottom-level Hardware Abstraction Layer (HAL) drivers.

---

## 1. What Transfers Directly vs. What Swaps Out

| Component | In the Digital Twin | On the Physical Platform | Effort to Translate |
| :--- | :--- | :--- | :--- |
| **Formulation Solver (`formulation.py`)** | Solves stock volumes (µL), checks Li/Na segregation, viscosity & evaporation | **Identical code** generates exact Opentrons transfer lists and CSV batch sheets | **0% rewrite** (runs verbatim) |
| **Glovebox Coordinate Map (`configs/glovebox_layout.yaml`)** | Millimeter coordinates, riser heights, base yaw angles, 3D approach vectors | **Same schema**, updated with measured breadboard offsets & taught station Z-heights | **Calibration only** |
| **Workflow Orchestrator (`workflow_sim.py` logic)** | Pipelined state machine, resource mutexes (`assembly_jig`, `dosing_nest`), changeover & restock checks | Replace `simpy.Environment` wall-clock sleeps with `asyncio` / thread-safe locks calling real HAL drivers | **Low** (keep exact state transitions) |
| **Kinematics & Collision Gate (`kinematics.py`, `layout_validator.py`)** | Offline pre-check of all trajectories in MuJoCo | Run as an **online pre-flight safety gate**: reject any new commanded target that violates MG400 limits or MuJoCo clearances *before* sending TCP commands to the physical Dobot | **Direct reuse** |
| **Device Drivers (`hal.py`)** | `SimulatedDeviceClock` | Swap in physical hardware driver adapters (table below) | **Main integration work** |

---

## 2. Exact Hardware Abstraction Layer (HAL) Driver Mapping

Every simulated method in `src/odacell_twin/hal.py` maps 1-to-1 to a real instrument protocol:

| HAL Method in `hal.py` | Physical Hardware | Real Communication Protocol / API | Practical Implementation Notes |
| :--- | :--- | :--- | :--- |
| `ot2_formulate_batch(...)` & `ot2_dispense_dose(...)` | **Opentrons OT-2** + P300 GEN2 | Opentrons HTTP Robot Server API (port `31950`) or generated Python Protocol API v2 scripts over Ethernet/USB | Map `recipe.stock_volumes_ul` directly to `pipette.transfer(...)`. For `viscosity_cP > 10`, lower `flow_rate.aspirate`/`dispense` to 30–50 µL/s and add a 1.5 s post-aspirate delay + `blow_out()`. |
| `arm_pick_and_place("stacker_arm", ...)` | **Dobot MG400 #1** + Vacuum Pump Box + PTFE Micro-Tweezer | Dobot TCP/IP Dashboard (`29999`) & Motion (`30003`) sockets (`MovJ`, `MovL`, `DOExecute`) | Execute the exact validated 6-segment path: `MovJ(pick_approach)` → `MovL(pick_target)` → toggle vacuum/tweezer DO → `MovL(pick_approach)` → `MovJ(place_approach)` → `MovL(place_target)` → release → `MovL(place_approach)`. **Critical:** always use `MovL` (linear Cartesian) for the horizontal side-entry into OT-2 Slot 3. |
| `arm_pick_and_place("crimper_arm", ...)` | **Dobot MG400 #2** + 2-Finger Electric Gripper | Dobot TCP/IP (`29999`/`30003`) + Modbus-RTU / Digital IO gripper controller | **Critical:** use `MovL` along the validated horizontal front-entry vector (`[0, -95, 12] mm`) into the MTI crimper C-frame slot so the wrist never lifts into the upper press head. |
| `run_crimper(...)` | **MTI MSK-160E** Electric Crimper | Isolated dry-contact relay / USB-GPIO (e.g., LabJack / Raspberry Pi / Dobot DO) wired in parallel to the crimper foot-pedal/start switch + limit-switch feedback | Trigger crimp only after Dobot #2 confirms `in_position == safe_standby` via TCP feedback. Read cycle-complete switch (or 18 s watchdog timer) before allowing Dobot #2 re-entry. |
| `vision_inspect(...)` | **5MP Overhead USB/GigE Camera** + LED Ring Light | OpenCV (`cv2.VideoCapture` / `pypylon`) | Run circular Hough / contour centroid check on the coin-cell case vs. cathode, separator, and Na-foil disk. If radial eccentricity `> 0.8 mm` or area drops (missing/folded part), trigger the same retry/reject branch modeled in `workflow_sim.py`. |
| `run_ocv_triage(...)` | **Hioki BT3562** (LAN/RS-232) or **YR1035+** + pneumatic/servo pogo-pin fixture | SCPI over Ethernet/Serial (`:FETCH?`) | Reject any cell with `OCV < 0.05 V` (dead short) or `ACIR > threshold` (dry/poor contact) straight to `reject_bin_post_crimp` before wasting an external cycler slot. |

---

## 3. Physical Coordinate Calibration Inside the Glovebox

Because machined brackets and glovebox floors have ±1–3 mm tolerances compared to nominal CAD coordinates:

1. **Bolt to a Common Breadboard:** Mount both Dobot MG400 60 mm risers, the central `assembly_vision_jig`, component trays, and OCV fixture onto a single drilled **M6 metric optical breadboard** (e.g., `1200 × 750 mm`) inside the Argon box so relative geometry cannot drift.
2. **Teach 3 Anchor Fiducials per Arm:** Jog each Dobot MG400 manually (at 10% speed) to touch 3 known dowel pins on the breadboard (`assembly_vision_jig` center, `ot2_dosing_nest` corner, `crimper_die` center). Fit a rigid 2D+Z transform (`base_center_mm`, `base_yaw_deg`, `riser_height_mm`) and write the measured values back into `configs/glovebox_layout.yaml`.
3. **Re-run `validate-layout` With Measured Coordinates:** Confirm `0` collisions and `< 1 mm` TCP alignment in MuJoCo before enabling automated motion.
4. **Fine-Tune Z-Touch Heights Individually:** Set pick/place Z heights per tray with ±0.2 mm precision using a feeler gauge or vacuum pressure-sensor trigger (especially important for soft Na-metal foil and thin Celgard separators).

---

## 4. Phased Commissioning Checklist (Bench -> Air -> Argon)

Never put an unverified robot straight into an Argon glovebox:

- **Phase 1 — Open Bench Dry Run (No Liquid, Dummy Stainless Disks):**
  - Assemble the breadboard, OT-2, 2× Dobot MG400, crimper, and vision camera on an open lab bench matching `configs/glovebox_layout.yaml`.
  - Run 50 continuous dummy CR2032 builds at 25% speed → 50% speed → 100% speed (`180 deg/s` max).
  - Verify zero collisions, confirm Vision QC concentricity thresholds, and verify the hardware E-stop cuts power to both arms and the crimper simultaneously.
- **Phase 2 — Open Bench Liquid Calibration (Water / Propylene Carbonate Surrogate):**
  - Gravimetrically verify OT-2 P300 dispensing accuracy across low-viscosity (`1 cP`) and high-viscosity (`12–15 cP`, e.g., glycerol/PC) surrogates at `20–300 µL`.
  - Calibrate aspiration/dispense flow rates and blow-out pauses; update `hal.py` timing parameters with real measured seconds.
- **Phase 3 — Glovebox Installation & Purge Verification:**
  - Install hardware through the removable front window of the 4-glove Argon box, seal KF40 electrical/Ethernet/vacuum feedthroughs, verify leak rate and activate the **solvent trap**, and purge until **O₂ < 0.5 ppm, H₂O < 0.5 ppm**.
  - Re-verify breadboard anchor fiducials through the gloves.
- **Phase 4 — Live Calibration & Closed-Loop Twin Sync:**
  - Run a 12-cell baseline LIB (LFP) batch followed by a 12-cell Sodium Metal batch.
  - Feed **actual measured cycle times, Na-foil retry rates, separator static-cling rates, and OCV short rates** back into `FaultProfile` in `workflow_sim.py`. From this point onward, the digital twin becomes a **calibrated live shadow** for planning 100+ cell campaigns and predicting exact restock windows.
