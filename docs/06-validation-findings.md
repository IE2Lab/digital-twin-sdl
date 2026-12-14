# 06. Validation Findings & Case Studies

Running the coupled Layer 3 (MuJoCo) + Layer 1 (SimPy) validation suite (`odacell-twin run-all`) immediately caught four concrete engineering defects *before* purchasing any physical hardware, and established baseline throughput and bottleneck KPIs.

---

## 1. Real Design Defects Caught by the Digital Twin

| # | Defect Caught | Layer That Caught It | Quantitative Diagnostic | Engineering Fix Applied |
| :--- | :--- | :--- | :--- | :--- |
| **1** | **Crimper Upper-Head Collision** | Layer 3 (MuJoCo) | `crimper_upper_head <-> crimper_arm_wrist_bridge (32.9 mm)` penetration when approaching `crimper_die` vertically | Replaced vertical approach with **horizontal C-frame front entry** (`approach_offset_xyz_mm: [0, -95, 12]`) so the parallel gripper slides cleanly into the open front slot |
| **2** | **OT-2 Front-Right Pillar Clip** | Layer 3 (MuJoCo) | `ot2_pillar_fr <-> stacker_arm_wrist_bridge (2.0 mm)` during diagonal sweep into `ot2_dosing_nest` | Centered `ot2_dosing_nest` at `y = 430 mm` in the open right window and added **horizontal side-entry approach** (`[130, 0, 30]`) |
| **3** | **Floor Tray Footprint Overlap** | Layer 3 (Layout Check) | `5.0 × 70.0 mm` overlap between `tray_spacers_springs_caps` and `reject_chute_pre_crimp` | Shifted tray coordinates apart by 30 mm while staying comfortably inside Stacker Arm reach |
| **4** | **Missing Pure Co-Solvent Stock (`Pure_EMC`)** | Layer 1 (Formulation Solver) | `LFP-07` and `LFP-08` (LiFSI in EMC/DMC) failed solvent-ratio feasibility (`max error 0.038 > 0.025`) when only `Pure_EC_EMC` and `Pure_DMC` were stocked | Added `Pure_EMC` to `configs/campaign_lfp_lib.yaml`, restoring 100% reachability across all valid LiFSI/EMC/DMC targets |

Additionally, kinematic analysis caught that mounting both Dobot MG400 arms facing `+X` (`base_yaw = 0°`) places stations inside the MG400's **±160° rear cable dead-zone**. Rotating the mounting bases (`-35°` for Stacker Arm, `-55°` for Crimper Arm) and adding **60 mm aluminum risers** gave >30° J1 margin and full vertical clearance across every station (`0.003 mm` max analytical FK vs. MuJoCo TCP error).

---

## 2. Glovebox Sizing Comparison: 2200×900 mm vs. 1800×780 mm

| Layout | Glovebox (W × D × H mm) | Containment / Overlaps | Reachable Stations | Max FK–MuJoCo Error | Collision-Free Routes | Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `odacell_v2_argon_4glove` | `2200 × 900 × 900` | `0` issues | `12 / 12` | `0.003 mm` | `17 / 17` | **PASS** |
| `compact_1800x780_stress_test` | `1800 × 780 × 900` | `1` wall violation | `12 / 12` | `0.003 mm` | `14 / 17` | **FAIL** |

**Why the compact 1800×780 mm box failed:**
- `output_tray_finished` violated the 25 mm right-wall clearance margin (`X-span [1585, 1785]` vs. max `1775 mm`).
- Compressing the two Dobot bases from `620 mm` apart to `480 mm` apart caused an **inter-arm collision** (`stacker_arm_flange <-> crimper_arm_flange`, `6.0 mm` penetration) on `reject_bin_post_crimp -> assembly_vision_jig`, plus crimper-head collisions (`18.0 mm`).
- **Procurement Takeaway:** Do **not** purchase an 1800 mm 3-glove box for a dual-MG400 + OT-2 layout; specify a **4-glove 2200–2400 × 900 mm** Argon enclosure.

---

## 3. Coupled Throughput, Yield & Bottleneck Results (`seed=42`)

Running Layer 1 SimPy using the exact MuJoCo joint-space transit durations from the validated `2200×900` layout:

| Campaign | Feasible Formulations | Cells Attempted | Passed OCV | Yield | Net Good Throughput | Bottleneck Resource | Unattended Autonomy | Total Time |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `lib_lfp_electrolyte_screening` | `17 / 18` | `34` | `33` | `97.1%` | **35.2 cells/hr** | `stacker_arm` (`62.6%`) | `33` cells (no restock needed) | `56.3 min` |
| `smb_na_metal_electrolyte_screening` | `16 / 17` | `32` | `31` | `96.9%` | **34.2 cells/hr** | `stacker_arm` (`63.6%`) | `31` cells (no restock needed) | `54.4 min` |
| `dual_chemistry_lfp_and_smb` | `16 / 16` | `32` | `31` | `96.9%` | **33.8 cells/hr** | `stacker_arm` (`63.5%`) | `31` cells (no restock needed) | `55.0 min` |

### Key Bottleneck & Scaling Insights
1. **Dobot #1 (`stacker_arm`) is the clear bottleneck (~63% active utilization):** Because each coin cell requires 9 distinct pick-and-place strokes (case/cathode, to/from dose 1, separator, to/from dose 2, anode, spacer, spring, negative cap) plus 4 vision QC pauses, `stacker_arm` dominates cycle time—while the **Opentrons OT-2** stays at only `28–31%` (thanks to lookahead pre-mixing) and the **MTI MSK-160E crimper** sits at `17–18%`.
2. **How to double throughput later:** You do *not* need a second OT-2 or second crimper. Speeding up `stacker_arm` (e.g., pre-loaded spacer+spring+cap sub-assemblies or a dual-nozzle end-effector) directly lifts net fabrication rate toward 50+ cells/hr.
3. **Downstream cycler sizing matters:** At **~34 good cells/hr**, one 2-hour glovebox batch fills a 48-cell carrier easily. If each cell cycles for 3–7 days, external cycler channel count—not robot assembly speed—will govern weekly experimental discovery rate.

---

## 4. Generated Outputs & Visual Artifacts

Running `odacell-twin run-all --output-dir outputs` produces:
- `outputs/validation_report.md` & `outputs/validation_summary.json` — full tabular & machine-readable metrics
- `outputs/odacell_v2_argon_4glove_2d_plan.png` & `outputs/compact_1800x780_stress_test_2d_plan.png` — 2D CAD workspace plans with reach rings & collision arrows
- `outputs/odacell_v2_argon_4glove_iso_overview.png` & `outputs/odacell_v2_argon_4glove_handoff_closeup.png` — 3D MuJoCo scene views
- `outputs/odacell_v2_argon_4glove.xml` — exported MuJoCo MJCF model
- `outputs/workflow_dashboard.png` — 4-panel utilization, pipelined Gantt, throughput, and yield dashboard
- `outputs/odacell_animation.gif` (via `odacell-twin animate --export`) — HUD-annotated animated 3D fabrication sequence
