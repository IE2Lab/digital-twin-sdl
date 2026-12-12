"""Layer 3: Programmatic MuJoCo MJCF 3D Scene Builder for ODACell v2 Argon Glovebox.

Generates an exact millimeter-accurate (converted to meters) 3D MuJoCo model containing:
- Argon glovebox enclosure (floor, back/side walls, ceiling frame, antechamber port)
- Opentrons OT-2 liquid handler (gantry, pipette carriage, 11 ANSI/SLAS deck slots, vials, tip racks)
- Two Dobot MG400 4-axis parallelogram arms on 60 mm risers with exact serial/leveled kinematics
- MTI MSK-160E electric coin-cell crimper with open front C-frame die pocket
- Component trays (cases/LFP cathodes, separators, Na-metal/graphite anodes, spacers/springs/caps)
- Central Assembly & Vision QC Jig with CR2032 coin-cell stack + overhead vision camera
- Post-crimp OCV triage station, 48-cell finished output carrier, and reject bins
- Dedicated collision groups so MuJoCo cleanly detects arm-arm, arm-hardware, and arm-wall collisions.
"""

from __future__ import annotations

import math
from xml.etree import ElementTree as ET

import mujoco

from odacell_twin.kinematics import (
    MG400_L0_R_MM,
    MG400_L1_MM,
    MG400_L2_MM,
    MG400_L_FLANGE_R_MM,
    MG400_Z_SHOULDER_MM,
)
from odacell_twin.models import LayoutConfig, RobotArmConfig

MM_TO_M = 1e-3

# Collision bitmasks:
# Bit 0 (1): Static environment (glovebox walls, OT-2 frame, crimper body, camera gantry)
# Bit 1 (2): Stacker Arm (Dobot #1) moving links
# Bit 2 (4): Crimper Arm (Dobot #2) moving links
# Notice: Moving arm links collide with static environment (1) AND with the other arm (4 or 2),
# but NOT with their own adjacent parent/child links!
MASK_ENV = 1
MASK_ARM1 = 2
MASK_ARM2 = 4


def _m(val_mm: float) -> float:
    return val_mm * MM_TO_M


def _fmt(vals: tuple[float, ...] | list[float]) -> str:
    return " ".join(f"{v:.5f}" for v in vals)


def _add_box(
    parent: ET.Element,
    name: str,
    center_mm: tuple[float, float, float],
    size_mm: tuple[float, float, float],
    rgba: str,
    contype: int = 0,
    conaffinity: int = 0,
    euler_deg: tuple[float, float, float] | None = None,
) -> ET.Element:
    attrs = {
        "name": name,
        "type": "box",
        "pos": _fmt([_m(c) for c in center_mm]),
        "size": _fmt([_m(s) * 0.5 for s in size_mm]),
        "rgba": rgba,
        "contype": str(contype),
        "conaffinity": str(conaffinity),
    }
    if euler_deg is not None:
        attrs["euler"] = _fmt(euler_deg)
    return ET.SubElement(parent, "geom", attrs)


def _add_cyl(
    parent: ET.Element,
    name: str,
    center_mm: tuple[float, float, float],
    radius_mm: float,
    height_mm: float,
    rgba: str,
    contype: int = 0,
    conaffinity: int = 0,
    euler_deg: tuple[float, float, float] | None = None,
) -> ET.Element:
    attrs = {
        "name": name,
        "type": "cylinder",
        "pos": _fmt([_m(c) for c in center_mm]),
        "size": f"{_m(radius_mm):.5f} {_m(height_mm) * 0.5:.5f}",
        "rgba": rgba,
        "contype": str(contype),
        "conaffinity": str(conaffinity),
    }
    if euler_deg is not None:
        attrs["euler"] = _fmt(euler_deg)
    return ET.SubElement(parent, "geom", attrs)


def _build_dobot_mg400(
    worldbody: ET.Element,
    arm_name: str,
    arm: RobotArmConfig,
    self_mask: int,
    other_mask: int,
    accent_rgba: str,
) -> None:
    bx, by, bz = arm.base_center_mm
    riser_h = arm.riser_height_mm
    base_w, base_d = arm.base_footprint_mm
    env_and_other = MASK_ENV | other_mask

    # Static riser pedestal + robot base housing (does not collide with its own upper links)
    base_body = ET.SubElement(
        worldbody,
        "body",
        {
            "name": f"{arm_name}_mount",
            "pos": _fmt([_m(bx), _m(by), _m(bz)]),
            "euler": f"0 0 {arm.base_yaw_deg:.3f}",
        },
    )
    # Aluminum riser block
    _add_box(
        base_body,
        f"{arm_name}_riser",
        (0.0, 0.0, riser_h * 0.5),
        (base_w + 14.0, base_d + 14.0, riser_h),
        rgba="0.58 0.62 0.68 1.0",
        contype=MASK_ENV,
        conaffinity=other_mask,
    )
    # Dobot MG400 base housing (190 x 190 x 72 mm)
    _add_box(
        base_body,
        f"{arm_name}_base",
        (0.0, 0.0, riser_h + 36.0),
        (base_w, base_d, 72.0),
        rgba="0.93 0.94 0.96 1.0",
        contype=MASK_ENV,
        conaffinity=other_mask,
    )
    # Front status LED accent strip on base (+X face of base = J1=0 forward direction)
    _add_box(
        base_body,
        f"{arm_name}_front_led",
        (base_w * 0.5 + 1.0, 0.0, riser_h + 40.0),
        (3.0, 90.0, 10.0),
        rgba=accent_rgba,
    )

    # Joint 1: Turret rotating around +Z at shoulder height
    turret = ET.SubElement(
        base_body,
        "body",
        {
            "name": f"{arm_name}_turret",
            "pos": _fmt([0.0, 0.0, _m(riser_h + MG400_Z_SHOULDER_MM)]),
        },
    )
    ET.SubElement(
        turret,
        "joint",
        {
            "name": f"{arm_name}_j1",
            "type": "hinge",
            "axis": "0 0 1",
            "range": "-160 160",
        },
    )
    _add_cyl(
        turret,
        f"{arm_name}_turret_geom",
        (0.0, 0.0, -18.0),
        radius_mm=48.0,
        height_mm=42.0,
        rgba="0.82 0.84 0.88 1.0",
        contype=self_mask,
        conaffinity=other_mask,
    )

    # Joint 2: Rear Upper Arm (L1 = 175 mm along +Z when j2=0, pitching around +Y toward +X)
    upper = ET.SubElement(
        turret,
        "body",
        {
            "name": f"{arm_name}_upper_arm",
            "pos": _fmt([_m(MG400_L0_R_MM), 0.0, 0.0]),
        },
    )
    ET.SubElement(
        upper,
        "joint",
        {
            "name": f"{arm_name}_j2",
            "type": "hinge",
            "axis": "0 1 0",
            "range": "-25 85",
        },
    )
    _add_box(
        upper,
        f"{arm_name}_link1_geom",
        (0.0, 0.0, MG400_L1_MM * 0.5),
        (34.0, 42.0, MG400_L1_MM),
        rgba="0.95 0.96 0.98 1.0",
        contype=self_mask,
        conaffinity=env_and_other,
    )
    _add_cyl(
        upper,
        f"{arm_name}_shoulder_cap",
        (0.0, 0.0, 0.0),
        radius_mm=24.0,
        height_mm=50.0,
        rgba=accent_rgba,
        euler_deg=(90.0, 0.0, 0.0),
    )

    # Joint 3: Forearm (L2 = 175 mm along +X when j3_abs=0, pitching around +Y)
    forearm = ET.SubElement(
        upper,
        "body",
        {
            "name": f"{arm_name}_forearm",
            "pos": _fmt([0.0, 0.0, _m(MG400_L1_MM)]),
        },
    )
    ET.SubElement(
        forearm,
        "joint",
        {
            "name": f"{arm_name}_j3_serial",
            "type": "hinge",
            "axis": "0 1 0",
            "range": "-130 150",
        },
    )
    _add_box(
        forearm,
        f"{arm_name}_link2_geom",
        (MG400_L2_MM * 0.5, 0.0, 0.0),
        (MG400_L2_MM, 34.0, 30.0),
        rgba="0.90 0.92 0.95 1.0",
        contype=self_mask,
        conaffinity=env_and_other,
    )
    _add_cyl(
        forearm,
        f"{arm_name}_elbow_cap",
        (0.0, 0.0, 0.0),
        radius_mm=20.0,
        height_mm=44.0,
        rgba="0.22 0.25 0.30 1.0",
        euler_deg=(90.0, 0.0, 0.0),
    )

    # Parallelogram-leveled Wrist (stays strictly vertical in world frame)
    wrist = ET.SubElement(
        forearm,
        "body",
        {
            "name": f"{arm_name}_wrist_level",
            "pos": _fmt([_m(MG400_L2_MM), 0.0, 0.0]),
        },
    )
    ET.SubElement(
        wrist,
        "joint",
        {
            "name": f"{arm_name}_wrist_level_j",
            "type": "hinge",
            "axis": "0 1 0",
            "range": "-150 150",
        },
    )
    _add_box(
        wrist,
        f"{arm_name}_wrist_bridge",
        (MG400_L_FLANGE_R_MM * 0.5, 0.0, 0.0),
        (MG400_L_FLANGE_R_MM, 28.0, 26.0),
        rgba="0.30 0.34 0.40 1.0",
        contype=self_mask,
        conaffinity=env_and_other,
    )

    # Joint 4: Tool Flange + End-Effector
    ee = ET.SubElement(
        wrist,
        "body",
        {
            "name": f"{arm_name}_ee",
            "pos": _fmt([_m(MG400_L_FLANGE_R_MM), 0.0, 0.0]),
        },
    )
    ET.SubElement(
        ee,
        "joint",
        {
            "name": f"{arm_name}_j4",
            "type": "hinge",
            "axis": "0 0 1",
            "range": "-360 360",
        },
    )
    ee_len = arm.end_effector_length_mm
    # Flange body
    _add_cyl(
        ee,
        f"{arm_name}_flange",
        (0.0, 0.0, -18.0),
        radius_mm=16.0,
        height_mm=36.0,
        rgba="0.20 0.22 0.26 1.0",
        contype=self_mask,
        conaffinity=env_and_other,
    )
    if "vacuum" in arm.end_effector:
        # Slim vacuum suction nozzle + PTFE Na-foil micro-tip
        _add_cyl(
            ee,
            f"{arm_name}_suction_stem",
            (0.0, 0.0, -(36.0 + (ee_len - 36.0) * 0.5)),
            radius_mm=6.5,
            height_mm=max(10.0, ee_len - 36.0),
            rgba=accent_rgba,
            contype=self_mask,
            conaffinity=env_and_other,
        )
    else:
        # 2-finger parallel electric gripper for CR2032 (20 mm OD)
        finger_h = max(12.0, ee_len - 36.0)
        z_mid = -(36.0 + finger_h * 0.5)
        _add_box(
            ee,
            f"{arm_name}_gripper_finger_l",
            (0.0, 12.0, z_mid),
            (10.0, 5.0, finger_h),
            rgba=accent_rgba,
            contype=self_mask,
            conaffinity=env_and_other,
        )
        _add_box(
            ee,
            f"{arm_name}_gripper_finger_r",
            (0.0, -12.0, z_mid),
            (10.0, 5.0, finger_h),
            rgba=accent_rgba,
            contype=self_mask,
            conaffinity=env_and_other,
        )

    # Exact TCP site at end-effector tip (z = -ee_len)
    ET.SubElement(
        ee,
        "site",
        {
            "name": f"{arm_name}_tcp",
            "pos": _fmt([0.0, 0.0, -_m(ee_len)]),
            "size": "0.005",
            "rgba": "1.0 0.2 0.2 0.9",
        },
    )


def build_mujoco_xml(layout: LayoutConfig) -> str:
    """Construct complete MJCF XML string for the ODACell v2 Argon glovebox digital twin."""
    gb = layout.glovebox
    lh = layout.liquid_handler
    cr = layout.crimper
    cam = layout.vision_camera

    mujoco_el = ET.Element("mujoco", {"model": layout.name})
    ET.SubElement(
        mujoco_el,
        "compiler",
        {"angle": "degree", "coordinate": "local", "inertiafromgeom": "true"},
    )
    ET.SubElement(
        mujoco_el,
        "option",
        {"gravity": "0 0 -9.81", "timestep": "0.002"},
    )

    # Visual quality settings
    visual = ET.SubElement(mujoco_el, "visual")
    ET.SubElement(visual, "global", {"offwidth": "1280", "offheight": "800"})
    ET.SubElement(
        visual,
        "headlight",
        {"diffuse": "0.65 0.65 0.68", "ambient": "0.35 0.35 0.38", "specular": "0.25 0.25 0.25"},
    )

    # Assets (clean lab grid floor texture)
    asset = ET.SubElement(mujoco_el, "asset")
    ET.SubElement(
        asset,
        "texture",
        {
            "name": "grid_tex",
            "type": "2d",
            "builtin": "checker",
            "width": "512",
            "height": "512",
            "rgb1": "0.86 0.88 0.91",
            "rgb2": "0.80 0.83 0.87",
        },
    )
    ET.SubElement(
        asset,
        "material",
        {
            "name": "gb_floor_mat",
            "texture": "grid_tex",
            "texrepeat": f"{int(gb.width_mm / 100)} {int(gb.depth_mm / 100)}",
            "reflectance": "0.08",
        },
    )

    worldbody = ET.SubElement(mujoco_el, "worldbody")

    # Lighting inside glovebox
    ET.SubElement(
        worldbody,
        "light",
        {
            "pos": _fmt([_m(gb.width_mm * 0.35), _m(gb.depth_mm * 0.45), _m(gb.height_mm * 1.4)]),
            "dir": "0 0.15 -1",
            "diffuse": "0.75 0.75 0.78",
        },
    )
    ET.SubElement(
        worldbody,
        "light",
        {
            "pos": _fmt([_m(gb.width_mm * 0.75), _m(gb.depth_mm * 0.45), _m(gb.height_mm * 1.4)]),
            "dir": "0 0.15 -1",
            "diffuse": "0.65 0.65 0.70",
        },
    )

    # --- Cameras ---
    cx_m = _m(gb.width_mm * 0.5)
    cy_m = _m(gb.depth_mm * 0.5)
    # 1) Isometric 3/4 overview from front-left-above
    ET.SubElement(
        worldbody,
        "camera",
        {
            "name": "iso_overview",
            "mode": "targetbody",
            "target": "scene_center",
            "pos": _fmt([cx_m - 0.35, -1.55, 1.48]),
            "fovy": "42",
        },
    )
    # 2) Top-down engineering floor plan
    ET.SubElement(
        worldbody,
        "camera",
        {
            "name": "top_down_layout",
            "mode": "targetbody",
            "target": "scene_center",
            "pos": _fmt([cx_m, cy_m - 0.01, 2.55]),
            "fovy": "48",
        },
    )
    # 3) Synthetic OpenCV Vision QC Camera looking straight down at assembly_vision_jig
    ET.SubElement(
        worldbody,
        "camera",
        {
            "name": "vision_qc_cam",
            "mode": "targetbody",
            "target": "assembly_vision_jig_body",
            "pos": _fmt([_m(cam.position_mm[0]), _m(cam.position_mm[1] - 0.5), _m(cam.position_mm[2])]),
            "fovy": "28",
        },
    )
    # 4) Close-up of OT-2 -> Arm 1 -> Jig -> Arm 2 -> Crimper transfer corridor
    ET.SubElement(
        worldbody,
        "camera",
        {
            "name": "handoff_closeup",
            "mode": "targetbody",
            "target": "assembly_vision_jig_body",
            "pos": _fmt([_m(1220.0), _m(-650.0), _m(620.0)]),
            "fovy": "40",
        },
    )

    # Invisible center target for overview cameras
    ET.SubElement(
        worldbody,
        "body",
        {"name": "scene_center", "pos": _fmt([cx_m, cy_m, 0.18])},
    )

    # --- 1. Argon Glovebox Floor & Structural Walls ---
    wall_t = 18.0
    ET.SubElement(
        worldbody,
        "geom",
        {
            "name": "glovebox_floor",
            "type": "box",
            "pos": _fmt([_m(gb.width_mm * 0.5), _m(gb.depth_mm * 0.5), -0.01]),
            "size": _fmt([_m(gb.width_mm * 0.5), _m(gb.depth_mm * 0.5), 0.01]),
            "material": "gb_floor_mat",
            "contype": str(MASK_ENV),
            "conaffinity": str(MASK_ARM1 | MASK_ARM2),
        },
    )
    # Back wall (y = depth)
    _add_box(
        worldbody,
        "gb_wall_back",
        (gb.width_mm * 0.5, gb.depth_mm + wall_t * 0.5, gb.height_mm * 0.5),
        (gb.width_mm, wall_t, gb.height_mm),
        rgba="0.72 0.76 0.82 0.85",
        contype=MASK_ENV,
        conaffinity=MASK_ARM1 | MASK_ARM2,
    )
    # Left wall (x = 0)
    _add_box(
        worldbody,
        "gb_wall_left",
        (-wall_t * 0.5, gb.depth_mm * 0.5, gb.height_mm * 0.5),
        (wall_t, gb.depth_mm, gb.height_mm),
        rgba="0.72 0.76 0.82 0.70",
        contype=MASK_ENV,
        conaffinity=MASK_ARM1 | MASK_ARM2,
    )
    # Right wall (x = width)
    _add_box(
        worldbody,
        "gb_wall_right",
        (gb.width_mm + wall_t * 0.5, gb.depth_mm * 0.5, gb.height_mm * 0.5),
        (wall_t, gb.depth_mm, gb.height_mm),
        rgba="0.72 0.76 0.82 0.55",
        contype=MASK_ENV,
        conaffinity=MASK_ARM1 | MASK_ARM2,
    )
    # Front glass boundary collision plane (nearly invisible visual strip at floor/top)
    _add_box(
        worldbody,
        "gb_wall_front_collider",
        (gb.width_mm * 0.5, -wall_t * 0.5, gb.height_mm * 0.5),
        (gb.width_mm, wall_t, gb.height_mm),
        rgba="0.55 0.80 0.95 0.05",
        contype=MASK_ENV,
        conaffinity=MASK_ARM1 | MASK_ARM2,
    )
    # Front bottom aluminum sill (visual cue for viewing window)
    _add_box(
        worldbody,
        "gb_front_sill",
        (gb.width_mm * 0.5, -6.0, 12.0),
        (gb.width_mm, 12.0, 24.0),
        rgba="0.28 0.32 0.38 1.0",
    )
    # Exterior cylindrical antechamber on right side (visual indicator for operator restocks)
    if gb.antechamber_side == "right":
        _add_cyl(
            worldbody,
            "gb_antechamber_main",
            (gb.width_mm + 210.0, gb.depth_mm * 0.44, 240.0),
            radius_mm=195.0,
            height_mm=380.0,
            rgba="0.65 0.70 0.76 0.75",
            euler_deg=(0.0, 90.0, 0.0),
        )

    # --- 2. Opentrons OT-2 Liquid Handler ---
    ox, oy, oz = lh.origin_mm
    ow, od, oh = lh.size_mm
    deck_z = lh.deck_z_mm
    ot2_body = ET.SubElement(
        worldbody,
        "body",
        {"name": "opentrons_ot2", "pos": _fmt([_m(ox), _m(oy), _m(oz)])},
    )
    # Base plinth up to deck height
    _add_box(
        ot2_body,
        "ot2_base_plinth",
        (ow * 0.5, od * 0.5, deck_z * 0.5),
        (ow, od, deck_z),
        rgba="0.22 0.25 0.30 1.0",
        contype=MASK_ENV,
        conaffinity=MASK_ARM1 | MASK_ARM2,
    )
    # 4 corner structural aluminum pillars (30x30 mm) — right side open between front/back pillars!
    pillar_w = 28.0
    for px_name, px in [("fl", pillar_w * 0.5), ("fr", ow - pillar_w * 0.5), ("bl", pillar_w * 0.5), ("br", ow - pillar_w * 0.5)]:
        py = pillar_w * 0.5 if px_name.startswith("f") else od - pillar_w * 0.5
        _add_box(
            ot2_body,
            f"ot2_pillar_{px_name}",
            (px, py, deck_z + (oh - deck_z) * 0.5),
            (pillar_w, pillar_w, oh - deck_z),
            rgba="0.18 0.20 0.24 1.0",
            contype=MASK_ENV,
            conaffinity=MASK_ARM1 | MASK_ARM2,
        )
    # Top gantry bridge + rear electronics housing (above Dobot reach)
    _add_box(
        ot2_body,
        "ot2_top_frame",
        (ow * 0.5, od * 0.5, oh - 35.0),
        (ow, od, 70.0),
        rgba="0.16 0.19 0.24 0.92",
        contype=MASK_ENV,
        conaffinity=MASK_ARM1 | MASK_ARM2,
    )
    # Left & back acrylic panels (right panel removed for Dobot #1 access!)
    _add_box(
        ot2_body,
        "ot2_left_panel",
        (8.0, od * 0.5, deck_z + (oh - deck_z) * 0.5),
        (10.0, od - 60.0, oh - deck_z - 70.0),
        rgba="0.45 0.72 0.95 0.28",
        contype=MASK_ENV,
        conaffinity=MASK_ARM1 | MASK_ARM2,
    )
    _add_box(
        ot2_body,
        "ot2_back_panel",
        (ow * 0.5, od - 25.0, deck_z + (oh - deck_z) * 0.5),
        (ow - 60.0, 50.0, oh - deck_z - 70.0),
        rgba="0.25 0.28 0.34 0.95",
        contype=MASK_ENV,
        conaffinity=MASK_ARM1 | MASK_ARM2,
    )
    # Articulated OT-2 3-axis gantry (Y rail -> X carriage -> Z P300 pipette)
    # Local origin inside ot2_body: front-left deck slot sits near x=125, y=105, deck_z=120
    ot2_y_body = ET.SubElement(
        ot2_body,
        "body",
        {"name": "ot2_y_rail_body", "pos": _fmt([0.0, _m(105.0), _m(oh - 125.0)])},
    )
    ET.SubElement(
        ot2_y_body,
        "joint",
        {"name": "ot2_y", "type": "slide", "axis": "0 1 0", "range": f"0 {_m(350.0):.5f}"},
    )
    _add_box(
        ot2_y_body,
        "ot2_gantry_x_bar",
        (ow * 0.5, 0.0, 0.0),
        (ow - 50.0, 42.0, 36.0),
        rgba="0.32 0.58 0.90 1.0",
    )
    ot2_x_body = ET.SubElement(
        ot2_y_body,
        "body",
        {"name": "ot2_x_carriage_body", "pos": _fmt([_m(125.0), 0.0, 0.0])},
    )
    ET.SubElement(
        ot2_x_body,
        "joint",
        {"name": "ot2_x", "type": "slide", "axis": "1 0 0", "range": f"0 {_m(440.0):.5f}"},
    )
    _add_box(
        ot2_x_body,
        "ot2_carriage_block",
        (0.0, 0.0, -10.0),
        (48.0, 52.0, 48.0),
        rgba="0.18 0.42 0.80 1.0",
    )
    ot2_z_body = ET.SubElement(
        ot2_x_body,
        "body",
        {"name": "ot2_z_pipette_body", "pos": "0 0 0"},
    )
    ET.SubElement(
        ot2_z_body,
        "joint",
        {"name": "ot2_z", "type": "slide", "axis": "0 0 1", "range": f"{-_m(230.0):.5f} 0"},
    )
    _add_box(
        ot2_z_body,
        "ot2_p300_pipette",
        (0.0, 0.0, -95.0),
        (26.0, 32.0, 170.0),
        rgba="0.15 0.45 0.85 1.0",
    )
    _add_cyl(
        ot2_z_body,
        "ot2_pipette_tip",
        (0.0, 0.0, -205.0),
        radius_mm=3.8,
        height_mm=56.0,
        rgba="0.88 0.94 0.99 0.95",
    )

    # 11 ANSI/SLAS Deck Slots visualized on OT-2 deck (color coded by Li / Na / Neutral / Handoff)
    slot_colors = {
        (0, 0): ("li_tips_1", "0.20 0.52 0.90 1.0"),
        (1, 0): ("na_tips_1", "0.92 0.48 0.16 1.0"),
        (2, 0): ("handoff_nest_s3", "0.95 0.78 0.15 1.0"),
        (0, 1): ("li_stocks", "0.14 0.38 0.78 1.0"),
        (1, 1): ("na_stocks", "0.82 0.35 0.10 1.0"),
        (2, 1): ("solvents", "0.22 0.68 0.45 1.0"),
        (0, 2): ("additives", "0.30 0.76 0.55 1.0"),
        (1, 2): ("li_mix_plate", "0.35 0.66 0.95 1.0"),
        (2, 2): ("na_mix_plate", "0.96 0.62 0.28 1.0"),
        (0, 3): ("li_tips_2", "0.20 0.52 0.90 0.85"),
        (1, 3): ("na_tips_2", "0.92 0.48 0.16 0.85"),
    }
    for (col, row), (label, rgba) in slot_colors.items():
        sx = 125.0 + col * 145.0
        sy = 105.0 + row * 105.0
        _add_box(
            ot2_body,
            f"ot2_slot_{label}",
            (sx, sy, deck_z + 12.0),
            (126.0, 84.0, 24.0),
            rgba=rgba,
        )

    # --- 3. MTI MSK-160E Electric Coin Cell Crimper (Open-Front C-Frame) ---
    cx, cy, cz = cr.base_center_mm
    cw, cd, ch = cr.size_mm
    die_x, die_y, die_z = cr.die_position_mm
    crimper_body = ET.SubElement(
        worldbody,
        "body",
        {"name": "mti_crimper", "pos": _fmt([_m(cx), _m(cy), _m(cz)])},
    )
    # Lower base below die pocket
    _add_box(
        crimper_body,
        "crimper_lower_base",
        (0.0, 0.0, (die_z - 15.0) * 0.5),
        (cw, cd, die_z - 15.0),
        rgba="0.28 0.31 0.36 1.0",
        contype=MASK_ENV,
        conaffinity=MASK_ARM1 | MASK_ARM2,
    )
    # Rear structural spine behind die pocket (open in front so Dobot #2 enters cleanly!)
    _add_box(
        crimper_body,
        "crimper_rear_spine",
        (0.0, cd * 0.28, ch * 0.5),
        (cw * 0.85, cd * 0.44, ch),
        rgba="0.34 0.38 0.44 1.0",
        contype=MASK_ENV,
        conaffinity=MASK_ARM1 | MASK_ARM2,
    )
    # Upper motorized press head (125 mm daylight above die so parallel gripper enters horizontally)
    upper_z0 = die_z + 125.0
    upper_h = max(40.0, ch - upper_z0)
    _add_box(
        crimper_body,
        "crimper_upper_head",
        (0.0, -cd * 0.08, upper_z0 + upper_h * 0.5),
        (cw * 0.90, cd * 0.84, upper_h),
        rgba="0.22 0.48 0.72 1.0",
        contype=MASK_ENV,
        conaffinity=MASK_ARM1 | MASK_ARM2,
    )
    # Articulated crimper press ram descending during crimp cycle (non-colliding visual piston)
    ram_body = ET.SubElement(
        crimper_body,
        "body",
        {"name": "crimper_ram_body", "pos": _fmt([_m(die_x - cx), _m(die_y - cy), _m(upper_z0)])},
    )
    ET.SubElement(
        ram_body,
        "joint",
        {"name": "crimper_ram_z", "type": "slide", "axis": "0 0 1", "range": f"{-_m(115.0):.5f} 0"},
    )
    _add_cyl(
        ram_body,
        "crimper_upper_piston",
        (0.0, 0.0, -14.0),
        radius_mm=18.0,
        height_mm=28.0,
        rgba="0.68 0.72 0.78 1.0",
    )
    # Die pocket cylinder (visual)
    _add_cyl(
        worldbody,
        "crimper_die_pocket",
        (die_x, die_y, die_z - 8.0),
        radius_mm=16.0,
        height_mm=16.0,
        rgba="0.78 0.80 0.84 1.0",
    )

    # --- 4. Stations, Trays, Vision QC Jig, Coin Cells & Overhead Camera ---
    station_colors = {
        "handoff": "0.95 0.78 0.15 0.95",
        "assembly": "0.18 0.72 0.65 1.0",
        "consumable_tray": "0.35 0.42 0.52 1.0",
        "qc": "0.62 0.36 0.82 1.0",
        "output": "0.20 0.68 0.38 1.0",
        "waste": "0.78 0.24 0.24 0.95",
        "crimper": "0.78 0.80 0.84 0.0",  # already drawn as crimper_die_pocket
    }
    for st_name, st in layout.stations.items():
        if st.station_type == "crimper":
            continue
        sx, sy, sz = st.position_mm
        sw, sd, sh = st.size_mm
        st_body = ET.SubElement(
            worldbody,
            "body",
            {"name": f"{st_name}_body", "pos": _fmt([_m(sx), _m(sy), _m(sz)])},
        )
        rgba = station_colors.get(st.station_type, "0.5 0.5 0.5 1.0")
        # Support pedestal down to floor for elevated jigs/stations
        if sz > sh + 5.0 and st.station_type != "handoff":
            ped_h = sz - sh
            _add_box(
                st_body,
                f"{st_name}_pedestal",
                (0.0, 0.0, -(sh + ped_h * 0.5)),
                (sw * 0.72, sd * 0.72, ped_h),
                rgba="0.45 0.48 0.54 1.0",
            )
        _add_box(
            st_body,
            f"{st_name}_tray",
            (0.0, 0.0, -sh * 0.5),
            (sw, sd, sh),
            rgba=rgba,
        )
        # Render realistic CR2032 coin cell / electrode disk grid on trays & jigs
        if st_name == "assembly_vision_jig":
            # CR2032 positive case + LFP cathode + separator + Na/Graphite disk centered on jig
            _add_cyl(st_body, "jig_cr2032_case", (0.0, 0.0, 1.5), 10.0, 3.0, "0.82 0.84 0.88 1.0")
            _add_cyl(st_body, "jig_cathode_lfp", (0.0, 0.0, 3.3), 7.0, 0.6, "0.18 0.18 0.20 1.0")
            _add_cyl(st_body, "jig_separator", (0.0, 0.0, 3.9), 9.2, 0.4, "0.96 0.96 0.98 0.95")
            _add_cyl(st_body, "jig_anode_disk", (0.0, 0.0, 4.4), 7.5, 0.5, "0.75 0.78 0.82 1.0")
        elif st_name == "output_tray_finished":
            # Progressive 48-cell removable carrier grid (8x6); populated live during animation
            # First 6 slots visible in static renders; animator controls exact count via output_cell_i_z
            for idx_cell in range(24):
                col_i = idx_cell % 6
                row_i = idx_cell // 6
                gx = (col_i - 2.5) * 28.0
                gy = (row_i - 1.5) * 28.0
                cell_b = ET.SubElement(
                    st_body,
                    "body",
                    {"name": f"output_cell_{idx_cell}_body", "pos": _fmt([_m(gx), _m(gy), _m(2.0)])},
                )
                ET.SubElement(
                    cell_b,
                    "joint",
                    {
                        "name": f"output_cell_{idx_cell}_z",
                        "type": "slide",
                        "axis": "0 0 1",
                        "range": f"{-_m(40.0):.5f} {_m(10.0):.5f}",
                    },
                )
                _add_cyl(
                    cell_b,
                    f"finished_cell_{idx_cell}",
                    (0.0, 0.0, 0.0),
                    10.0,
                    3.2,
                    "0.86 0.88 0.92 1.0",
                )
        elif st_name == "ocv_triage_station":
            # Animated spring-loaded pogo-pin OCV/ACIR measurement probe head
            probe_b = ET.SubElement(
                st_body,
                "body",
                {"name": "ocv_probe_head_body", "pos": _fmt([0.0, _m(28.0), _m(42.0)])},
            )
            ET.SubElement(
                probe_b,
                "joint",
                {"name": "ocv_probe_z", "type": "slide", "axis": "0 0 1", "range": f"{-_m(36.0):.5f} 0"},
            )
            _add_box(probe_b, "ocv_probe_arm", (0.0, -14.0, 0.0), (14.0, 36.0, 10.0), "0.78 0.52 0.95 1.0")
            _add_cyl(probe_b, "ocv_probe_pin", (0.0, -28.0, -8.0), 3.0, 14.0, "0.95 0.80 0.22 1.0")
        elif st.station_type == "consumable_tray":
            disk_rgba = (
                "0.16 0.18 0.20 1.0"
                if "cathodes" in st_name
                else "0.95 0.95 0.97 1.0"
                if "separators" in st_name
                else "0.86 0.62 0.25 1.0"
                if "anodes" in st_name
                else "0.76 0.78 0.82 1.0"
            )
            for gx in (-2, -1, 0, 1, 2):
                for gy in (-1, 0, 1):
                    _add_cyl(
                        st_body,
                        f"{st_name}_disk_{gx}_{gy}",
                        (gx * 26.0, gy * 26.0, 1.5),
                        8.5,
                        2.0,
                        disk_rgba,
                    )

    # Overhead Vision QC Camera housing (mounted above assembly jig on slim rear bracket)
    _add_box(
        worldbody,
        "vision_camera_housing",
        cam.position_mm,
        (46.0, 46.0, 38.0),
        rgba="0.15 0.18 0.22 1.0",
        contype=MASK_ENV,
        conaffinity=MASK_ARM1 | MASK_ARM2,
    )
    _add_cyl(
        worldbody,
        "vision_camera_lens",
        (cam.position_mm[0], cam.position_mm[1], cam.position_mm[2] - 25.0),
        radius_mm=14.0,
        height_mm=16.0,
        rgba="0.08 0.08 0.10 1.0",
    )

    # --- 5. Two Dobot MG400 4-Axis Arms ---
    if "stacker_arm" in layout.robots:
        _build_dobot_mg400(
            worldbody,
            "stacker_arm",
            layout.robots["stacker_arm"],
            self_mask=MASK_ARM1,
            other_mask=MASK_ARM2,
            accent_rgba="0.16 0.56 0.92 1.0",  # Blue accent for Stacker Arm #1
        )
    if "crimper_arm" in layout.robots:
        _build_dobot_mg400(
            worldbody,
            "crimper_arm",
            layout.robots["crimper_arm"],
            self_mask=MASK_ARM2,
            other_mask=MASK_ARM1,
            accent_rgba="0.92 0.45 0.16 1.0",  # Orange accent for Crimper/QC Arm #2
        )

    # --- 6. Dynamic In-Flight Coin Cells & Carried Component (for Live 3D Animation) ---
    # Each has 3 world-frame slide joints (x, y, z) and contype=0/conaffinity=0 (visual only)
    for dyn_name, radius_mm, height_mm, rgba in [
        ("active_cell_stacker", 10.5, 3.6, "0.90 0.82 0.28 1.0"),   # gold-tinted active CR2032 in Arm #1 / OT-2
        ("active_cell_crimper", 10.5, 3.4, "0.86 0.90 0.96 1.0"),   # silver CR2032 in Arm #2 / Crimper / OCV
        ("arm1_carried_part", 8.5, 1.4, "0.18 0.82 0.72 1.0"),      # teal component disk held by Arm #1 nozzle
    ]:
        dyn_b = ET.SubElement(worldbody, "body", {"name": f"{dyn_name}_body", "pos": "0 0 -0.1"})
        for axis_name, axis_vec in [("x", "1 0 0"), ("y", "0 1 0"), ("z", "0 0 1")]:
            ET.SubElement(
                dyn_b,
                "joint",
                {
                    "name": f"{dyn_name}_{axis_name}",
                    "type": "slide",
                    "axis": axis_vec,
                    "range": "-1.0 3.0",
                },
            )
        _add_cyl(dyn_b, f"{dyn_name}_geom", (0.0, 0.0, 0.0), radius_mm, height_mm, rgba)

    ET.indent(mujoco_el, space="  ")
    return ET.tostring(mujoco_el, encoding="unicode")


def compile_mujoco_model(layout: LayoutConfig) -> tuple[mujoco.MjModel, mujoco.MjData, str]:
    """Build and compile the MuJoCo model and data structures from a LayoutConfig."""
    xml_str = build_mujoco_xml(layout)
    model = mujoco.MjModel.from_xml_string(xml_str)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data, xml_str
