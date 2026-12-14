"""Layer 3: Programmatic MuJoCo MJCF 3D Scene Builder for ODACell v2 Argon Glovebox.

Builds a 3D MuJoCo model from millimetre layout dimensions and illustrative equipment details:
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

STEEL = "0.68 0.73 0.78 1"
ALLOY = "0.84 0.87 0.90 1"
GRAPHITE = "0.15 0.19 0.24 1"
RUBBER = "0.075 0.095 0.12 1"
WHITE = "0.94 0.955 0.97 1"
CYAN = "0.12 0.83 0.95 1"
OT2_ZERO = (125.0, 105.0)
OT2_TIP_DROP = 233.0
OT2_GANTRY_OFFSET = 125.0
RAM_CLEARANCE = 125.0
PISTON_HEIGHT = 28.0
TRANSFER_CELL_HEIGHT = 3.4
PROBE_HEIGHT = 42.0
PROBE_DROP = 15.0
CONTACT_HEIGHT = 0.2
CARRIER_COLS, CARRIER_ROWS = 8, 6
CARRIER_SLOTS = CARRIER_COLS * CARRIER_ROWS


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

    for i in (-1, 1):
        for j in (-1, 1):
            x, y = i * (base_w / 2 - 12), j * (base_d / 2 - 12)
            _add_cyl(base_body, f"{arm_name}_boss_{i}_{j}", (x, y, riser_h + 72), 6, 1, GRAPHITE)
            _add_cyl(base_body, f"{arm_name}_bolt_{i}_{j}", (x, y, riser_h + 73), 4, 2, STEEL)
    _add_box(base_body, f"{arm_name}_foot", (0, 0, 3), (base_w + 16, base_d + 16, 6), GRAPHITE)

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

    # Bearing races, gearbox covers and parallel rails follow their parent joints.
    # Decorative solids do not enlarge the tested collision volumes.
    _add_cyl(base_body, f"{arm_name}_turntable", (0, 0, riser_h + 74), 57, 5, GRAPHITE)
    _add_box(base_body, f"{arm_name}_seal", (0, 0, riser_h + 12), (base_w + 1, base_d + 1, 3), RUBBER)
    for i in range(10):
        _add_box(base_body, f"{arm_name}_vent_{i}", (-55 + i * 7, -base_d / 2, riser_h + 36), (3, 2, 22), GRAPHITE)
    _add_box(turret, f"{arm_name}_shoulder_yoke", (22, 0, -9), (47, 54, 33), WHITE)
    _add_cyl(turret, f"{arm_name}_bearing", (0, 0, -26), 49, 5, accent_rgba)

    for i in (-1, 1):
        _add_cyl(
            base_body,
            f"{arm_name}_socket_{i}",
            (32 + 21 * i, -base_d / 2, riser_h + 37),
            9,
            6,
            GRAPHITE,
            euler_deg=(90, 0, 0),
        )
        _add_cyl(
            base_body,
            f"{arm_name}_connector_{i}",
            (32 + 21 * i, -base_d / 2 - 3, riser_h + 37),
            6,
            3,
            STEEL,
            euler_deg=(90, 0, 0),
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

    for link, parent, z, offset in [("shoulder", upper, 0, 25), ("elbow", upper, MG400_L1_MM, 22)]:
        for side in (-1, 1):
            tag = f"{arm_name}_{link}_{side}"
            for name, dy, r, color in [
                ("hub", 0, 23, WHITE),
                ("ring", 4, 18, accent_rgba),
                ("cap", 6, 14, GRAPHITE),
                ("axle", 8, 6, STEEL),
            ]:
                _add_cyl(parent, f"{tag}_{name}", (0, side * (offset + dy), z), r, 5, color, euler_deg=(90, 0, 0))
    for side in (-1, 1):
        _add_box(upper, f"{arm_name}_tie_{side}", (-15, side * 21, MG400_L1_MM / 2), (9, 6, MG400_L1_MM), GRAPHITE)
        _add_box(forearm, f"{arm_name}_rail_{side}", (MG400_L2_MM / 2, side * 17, 5), (MG400_L2_MM, 5, 7), STEEL)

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

    _add_cyl(wrist, f"{arm_name}_wrist_hub", (0, 0, 0), 18, 40, WHITE, euler_deg=(90, 0, 0))
    _add_cyl(wrist, f"{arm_name}_wrist_axle", (0, 0, 0), 12, 43, GRAPHITE, euler_deg=(90, 0, 0))
    _add_cyl(wrist, f"{arm_name}_servo", (MG400_L_FLANGE_R_MM, 0, 5), 16, 27, WHITE)
    _add_cyl(wrist, f"{arm_name}_servo_cap", (MG400_L_FLANGE_R_MM, 0, 19), 13, 4, accent_rgba)

    _add_cyl(wrist, f"{arm_name}_bearing_pin", (0, 0, 0), 5, 45, STEEL, euler_deg=(90, 0, 0))
    _add_box(forearm, f"{arm_name}_conduit", (MG400_L2_MM / 2, 0, 15), (MG400_L2_MM - 20, 8, 6), RUBBER)
    for i in (1, 2, 3):
        _add_box(forearm, f"{arm_name}_clip_{i}", (MG400_L2_MM * i / 4, 0, 16), (6, 14, 6), STEEL)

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
    _add_cyl(ee, f"{arm_name}_chuck", (0, 0, -31), 16.5, 7, STEEL)
    if "vacuum" in arm.end_effector:
        _add_cyl(ee, f"{arm_name}_suction_cup", (0, 0, 2 - ee_len), 7, 4, RUBBER)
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
        _add_box(ee, f"{arm_name}_jaw_block", (0, 0, -39), (24, 30, 10), ALLOY)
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

        for side in (-1, 1):
            _add_box(ee, f"{arm_name}_jaw_pad_{side}", (0, 12 * side, 4 - ee_len), (11, 6, 8), RUBBER)

    # Exact TCP site at end-effector tip (z = -ee_len)
    ET.SubElement(
        ee,
        "site",
        {
            "name": f"{arm_name}_tcp",
            "pos": _fmt([0.0, 0.0, -_m(ee_len)]),
            "size": "0.005",
            "rgba": "1 0 0 0",
        },
    )


def _build_enclosure(worldbody: ET.Element, layout: LayoutConfig) -> None:
    gb = layout.glovebox
    cam = layout.vision_camera
    # Lighting inside glovebox
    ET.SubElement(
        worldbody,
        "light",
        {
            "pos": _fmt([_m(gb.width_mm * 0.35), _m(gb.depth_mm * 0.45), _m(gb.height_mm * 1.4)]),
            "dir": "0 0.15 -1",
            "diffuse": "0.42 0.42 0.42",
        },
    )
    ET.SubElement(
        worldbody,
        "light",
        {
            "pos": _fmt([_m(gb.width_mm * 0.75), _m(gb.depth_mm * 0.45), _m(gb.height_mm * 1.4)]),
            "dir": "0 0.15 -1",
            "diffuse": "0.25 0.26 0.27",
            "castshadow": "false",
        },
    )

    # MuJoCo, Cycles and the CPU fallback share the same optical frames.
    w, d, h = gb.width_mm, gb.depth_mm, gb.height_mm
    side = 1 if gb.antechamber_side == "right" else -1
    center = w / 2 + side * 160
    jx, jy, _ = layout.stations["assembly_vision_jig"].position_mm
    ET.SubElement(worldbody, "body", name="scene_center", pos=_fmt([_m(center), _m(d / 2), 0.33]))
    ET.SubElement(worldbody, "body", name="handoff_center", pos=_fmt([_m(jx), _m(jy), 0.20]))
    ET.SubElement(
        worldbody,
        "camera",
        name="iso_overview",
        mode="targetbody",
        target="scene_center",
        pos=_fmt([_m(center + side * 0.36 * w), _m(d / 2 - 1.58 * w), _m(330 + 0.74 * w)]),
        fovy="29",
    )
    ET.SubElement(
        worldbody, "camera", name="top_down_layout", pos=_fmt([_m(center), _m(d / 2), _m(1.85 * w)]), fovy="29"
    )
    ET.SubElement(
        worldbody,
        "camera",
        name="handoff_closeup",
        mode="targetbody",
        target="handoff_center",
        pos=_fmt([_m(jx + 230), _m(jy - 1480), 0.84]),
        fovy="32",
    )
    # Start just below the physical lens. A vertical fixed camera keeps +Y up.
    vx, vy, vz = cam.position_mm
    ET.SubElement(worldbody, "camera", name="vision_qc_cam", pos=_fmt([_m(vx), _m(vy), _m(vz - 35)]), fovy="25")

    # Glovebox floor and wall collision volumes
    wall_t = 18.0
    ET.SubElement(
        worldbody,
        "geom",
        {
            "name": "glovebox_floor",
            "type": "box",
            "pos": _fmt([_m(gb.width_mm * 0.5), _m(gb.depth_mm * 0.5), -0.01]),
            "size": _fmt([_m(gb.width_mm * 0.5), _m(gb.depth_mm * 0.5), 0.01]),
            "rgba": STEEL,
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
        rgba=ALLOY,
        contype=MASK_ENV,
        conaffinity=MASK_ARM1 | MASK_ARM2,
    )
    # Left wall (x = 0)
    _add_box(
        worldbody,
        "gb_wall_left",
        (-wall_t * 0.5, gb.depth_mm * 0.5, gb.height_mm * 0.5),
        (wall_t, gb.depth_mm, gb.height_mm),
        rgba="0.72 0.76 0.82 0",
        contype=MASK_ENV,
        conaffinity=MASK_ARM1 | MASK_ARM2,
    )
    # Right wall (x = width)
    _add_box(
        worldbody,
        "gb_wall_right",
        (gb.width_mm + wall_t * 0.5, gb.depth_mm * 0.5, gb.height_mm * 0.5),
        (wall_t, gb.depth_mm, gb.height_mm),
        rgba="0.72 0.76 0.82 0",
        contype=MASK_ENV,
        conaffinity=MASK_ARM1 | MASK_ARM2,
    )
    # Front glass boundary collision plane (hidden in the cutaway)
    _add_box(
        worldbody,
        "gb_wall_front_collider",
        (gb.width_mm * 0.5, -wall_t * 0.5, gb.height_mm * 0.5),
        (gb.width_mm, wall_t, gb.height_mm),
        rgba="0.55 0.80 0.95 0",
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
    # Cutaway enclosure. Keep the side collision walls but expose the workspace.
    for i, x in enumerate((0, w / 3, 2 * w / 3, w)):
        _add_box(worldbody, f"gb_stile_{i}", (x, d - 4, h / 2), (18, 10, h), STEEL)
    for z in (24, h - 28):
        _add_box(worldbody, f"gb_beam_{z}", (w / 2, d - 14, z), (w, 28, 48), STEEL)
    _add_box(worldbody, "gb_light_strip", (w / 2, d - 30, h - 32), (w - 44, 6, 16), WHITE)
    for i in range(2):
        for j in range(12):
            _add_box(
                worldbody,
                f"gb_filter_{i}_{j}",
                (w * (0.47 + 0.36 * i), d - 1, h - 125 - j * 7),
                (200, 3, 3),
                GRAPHITE,
            )
    # Pressure lock with wall flange, bands, end plate and latch.
    edge = w if side == 1 else 0

    def lock_ring(name, x, radius, length, color):
        _add_cyl(
            worldbody,
            "gb_antechamber_" + name,
            (edge + side * x, d * 0.44, 240),
            radius,
            length,
            color,
            euler_deg=(0, 90, 0),
        )

    _add_box(worldbody, "gb_port_panel", (edge + side * 9, d * 0.44, 242), (18, 475, 484), ALLOY)
    lock_ring("main", 210, 195, 380, STEEL)
    lock_ring("mount", 20, 216, 40, GRAPHITE)
    lock_ring("flange", 46, 211, 16, ALLOY)
    lock_ring("seal", 385, 204, 22, RUBBER)
    lock_ring("door", 404, 208, 20, ALLOY)
    lock_ring("recess", 415, 166, 4, GRAPHITE)
    lock_ring("cover", 419, 155, 8, STEEL)
    lock_ring("hub", 438, 36, 36, GRAPHITE)
    _add_box(worldbody, "gb_handle", (edge + side * 460, d * 0.44, 240), (18, 210, 22), STEEL)

    for i in range(12):
        a = i * math.pi / 6
        _add_cyl(
            worldbody,
            f"gb_port_bolt_{i}",
            (edge + side * 415, d * 0.44 + 186 * math.cos(a), 240 + 186 * math.sin(a)),
            7,
            6,
            GRAPHITE,
            euler_deg=(0, 90, 0),
        )
    for i in (-1, 1):
        _add_box(worldbody, f"gb_latch_{i}", (edge + side * 385, d * 0.44 + 197 * i, 240), (94, 29, 48), GRAPHITE)
    # Stainless service rail along the rear bulkhead.
    _add_box(worldbody, "gb_service_channel", (w / 2, d - 13, 115), (w - 20, 26, 64), GRAPHITE)
    for i in range(12):
        _add_cyl(
            worldbody, f"gb_outlet_{i}", ((i + 0.5) * w / 12, d - 27, 115), 20, 8, STEEL, euler_deg=(90, 0, 0)
        )
        _add_cyl(
            worldbody,
            f"gb_outlet_seal_{i}",
            ((i + 0.5) * w / 12, d - 32, 115),
            13,
            6,
            RUBBER,
            euler_deg=(90, 0, 0),
        )


def _build_liquid_handler(worldbody: ET.Element, layout: LayoutConfig) -> None:
    lh = layout.liquid_handler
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
    # Corner posts leave the right side open for handoff.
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
        rgba=GRAPHITE,
        contype=MASK_ENV,
        conaffinity=MASK_ARM1 | MASK_ARM2,
    )
    for i in range(15):
        _add_box(ot2_body, f"ot2_intake_{i}", (50 + 9 * i, -1, deck_z / 2), (4, 3, 39), RUBBER)
    # Left & back acrylic panels (right panel removed for Dobot #1 access!)
    _add_box(
        ot2_body,
        "ot2_left_panel",
        (8.0, od * 0.5, (deck_z + oh - 70) / 2),
        (10.0, od - 56.0, oh - deck_z - 70.0),
        rgba="0.45 0.72 0.95 0.28",
        contype=MASK_ENV,
        conaffinity=MASK_ARM1 | MASK_ARM2,
    )
    _add_box(
        ot2_body,
        "ot2_back_panel",
        (ow * 0.5, od - 25.0, (deck_z + oh - 70) / 2),
        (ow - 56.0, 50.0, oh - deck_z - 70.0),
        rgba="0.25 0.28 0.34 0.95",
        contype=MASK_ENV,
        conaffinity=MASK_ARM1 | MASK_ARM2,
    )
    _add_box(ot2_body, "ot2_lid", (ow / 2, od / 2, oh - 1), (ow + 1, od + 1, 5), GRAPHITE)
    _add_box(ot2_body, "ot2_fascia", (ow / 2, -2, oh - 36), (ow - 8, 5, 59), WHITE)
    _add_box(ot2_body, "ot2_light_strip", (ow / 2, 18, oh - 71), (ow - 60, 12, 5), WHITE)
    _add_box(ot2_body, "ot2_power_led", (ow - 50, -6, oh - 36), (38, 4, 5), CYAN)
    _add_box(ot2_body, "ot2_deck", (ow / 2, od / 2, deck_z - 3), (ow - 6, od - 6, 8), ALLOY)
    for i, x in enumerate((21, ow - 21)):
        _add_box(ot2_body, f"ot2_y_track_{i}", (x, od / 2, oh - 98), (26, od - 56, 56), STEEL)
    # Articulated OT-2 3-axis gantry (Y rail -> X carriage -> Z P300 pipette)
    # Local origin inside ot2_body: front-left deck slot sits near x=125, y=105, deck_z=120
    ot2_y_body = ET.SubElement(
        ot2_body,
        "body",
        {"name": "ot2_y_rail_body", "pos": _fmt([0.0, _m(OT2_ZERO[1]), _m(oh - OT2_GANTRY_OFFSET)])},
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
        {"name": "ot2_x_carriage_body", "pos": _fmt([_m(OT2_ZERO[0]), 0.0, 0.0])},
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
    # Fixed vertical guide overlaps the pipette even at maximum Z travel.
    _add_box(ot2_x_body, "ot2_z_guide", (0, 21, -140), (21, 15, 268), STEEL)
    _add_box(ot2_x_body, "ot2_motor", (0, -24, -48), (52, 24, 100), WHITE)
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
        (0.0, 0.0, 28.0 - OT2_TIP_DROP),
        radius_mm=3.8,
        height_mm=56.0,
        rgba="0.88 0.94 0.99 0.95",
    )

    _add_cyl(ot2_z_body, "ot2_tip_collar", (0, 0, -184), 9, 18, GRAPHITE)
    # Ten racks plus the dosing nest. Labware patterns are representative.
    slot_colors = {
        (0, 0): ("li_tips_1", "0.20 0.52 0.90 1.0"),
        (1, 0): ("na_tips_1", "0.92 0.48 0.16 1.0"),
        # Slot 3 is the configured dosing nest, built once with the stations.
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
        sx = OT2_ZERO[0] + col * 145.0
        sy = OT2_ZERO[1] + row * 105.0
        _add_box(
            ot2_body,
            f"ot2_slot_{label}",
            (sx, sy, deck_z + 12.0),
            (126.0, 84.0, 24.0),
            rgba=rgba,
        )

        stock = label in {"li_stocks", "na_stocks", "solvents", "additives"}
        nx, ny = (4, 3) if stock else (6, 4)
        for i in range(nx):
            for j in range(ny):
                x = sx + (i - (nx - 1) / 2) * 120 / nx
                y = sy + (j - (ny - 1) / 2) * 80 / ny
                tag = f"ot2_{label}_{i}_{j}"
                if stock:
                    _add_cyl(ot2_body, tag + "_vial", (x, y, deck_z + 39), 10, 30, ALLOY)
                    _add_cyl(ot2_body, tag + "_cap", (x, y, deck_z + 58), 9, 9, GRAPHITE)
                else:
                    _add_cyl(ot2_body, tag + "_well", (x, y, deck_z + 27), 6, 6, WHITE)


def _build_crimper(worldbody: ET.Element, layout: LayoutConfig) -> None:
    cr = layout.crimper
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
    # Upper motorized press head above the die
    upper_z0 = die_z + RAM_CLEARANCE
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
        (0.0, 0.0, -PISTON_HEIGHT / 2),
        radius_mm=18.0,
        height_mm=PISTON_HEIGHT,
        rgba="0.68 0.72 0.78 1.0",
    )
    _add_cyl(ram_body, "crimper_ram_shaft", (0, 0, 58), 12, 118, STEEL)
    _add_box(crimper_body, "crimper_lid", (0, 0, ch), (cw * 0.91, cd, 6), STEEL)
    _add_box(
        crimper_body, "crimper_panel", (0, -cd / 2, upper_z0 + upper_h * 0.55), (cw * 0.8, 6, upper_h * 0.7), WHITE
    )
    _add_box(
        crimper_body,
        "crimper_display",
        (-cw * 0.16, -cd / 2 - 4, upper_z0 + upper_h * 0.55),
        (cw * 0.34, 5, upper_h * 0.35),
        RUBBER,
    )
    for i, color in enumerate((CYAN, "0.88 0.17 0.07 1")):
        _add_cyl(
            crimper_body,
            f"crimper_button_{i}",
            (cw * (0.15 + 0.14 * i), -cd / 2 - 5, upper_z0 + upper_h * 0.55),
            10,
            10,
            color,
            euler_deg=(90, 0, 0),
        )
    for i in range(9):
        _add_box(crimper_body, f"crimper_vent_{i}", (0, -cd / 2, 30 + i * 8), (cw * 0.65, 3, 3), RUBBER)
    _add_box(crimper_body, "crimper_trim", (0, 0, die_z - 21), (cw + 1, cd + 1, 10), STEEL)
    # Die pocket cylinder (visual)
    _add_cyl(
        worldbody,
        "crimper_die_pocket",
        (die_x, die_y, die_z - 8.0),
        radius_mm=16.0,
        height_mm=16.0,
        rgba="0.78 0.80 0.84 1.0",
    )

    _add_cyl(worldbody, "crimper_die_ring", (die_x, die_y, die_z - 12), 24, 7, GRAPHITE)
    _add_cyl(worldbody, "crimper_ram_gland", (die_x, die_y, upper_z0 - 2), 22, 6, GRAPHITE)


def _build_stations(worldbody: ET.Element, layout: LayoutConfig) -> None:
    lh = layout.liquid_handler
    deck_surface = lh.origin_mm[2] + lh.deck_z_mm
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
        support_z = deck_surface if st.station_type == "handoff" else 0.0
        sh = min(sh, sz - support_z) if sz > support_z else sh
        if sz > support_z + sh:
            ped_h = sz - support_z - sh
            _add_box(
                st_body,
                f"{st_name}_pedestal",
                (0.0, 0.0, -(sh + ped_h * 0.5)),
                (sw * 0.72, sd * 0.72, ped_h),
                rgba="0.45 0.48 0.54 1.0",
            )
        if st.station_type == "waste":
            _add_box(st_body, f"{st_name}_bottom", (0, 0, 2 - sh), (sw, sd, 4), RUBBER)
            for side in (-1, 1):
                _add_box(st_body, f"{st_name}_side_{side}", (side * (sw - 5) / 2, 0, -sh / 2), (5, sd, sh), rgba)
                panel = f"{st_name}_tray" if side < 0 else f"{st_name}_rear"
                _add_box(st_body, panel, (0, side * (sd - 5) / 2, -sh / 2), (sw - 10, 5, sh), rgba)
            continue
        _add_box(
            st_body,
            f"{st_name}_tray",
            (0.0, 0.0, -sh * 0.5),
            (sw, sd, sh),
            rgba=rgba,
        )
        for i, (x, y) in enumerate([(a * (sw / 2 - 6), b * (sd / 2 - 6)) for a in (-1, 1) for b in (-1, 1)]):
            _add_cyl(st_body, f"{st_name}_bolt_{i}", (x, y, 0), 2.6, 1.5, STEEL)
        # Render realistic CR2032 coin cell / electrode disk grid on trays & jigs
        if st_name == "assembly_vision_jig":
            _add_box(st_body, "jig_face", (0, 0, -1), (sw - 20, sd - 16, 2.1), ALLOY)
            for i in (-1, 1):
                for j in (-1, 1):
                    _add_cyl(st_body, f"jig_fiducial_{i}_{j}", (38 * i, 30 * j, 0.1), 4, 0.2, RUBBER)
                    _add_cyl(st_body, f"jig_datum_{i}_{j}", (38 * i, 30 * j, 0.2), 1.5, 0.2, WHITE)
                    _add_cyl(st_body, f"jig_stop_{i}_{j}", (10 * i, 10 * j, 1.5), 3, 3, STEEL)
            # CR2032 positive case + LFP cathode + separator + Na/Graphite disk centered on jig
            _add_cyl(st_body, "jig_cr2032_case", (0.0, 0.0, 1.5), 10.0, 3.0, "0.82 0.84 0.88 1.0")
            _add_cyl(st_body, "jig_cathode_lfp", (0.0, 0.0, 3.3), 7.0, 0.6, "0.18 0.18 0.20 1.0")
            _add_cyl(st_body, "jig_separator", (0.0, 0.0, 3.8), 9.2, 0.4, "0.96 0.96 0.98 0.95")
            _add_cyl(st_body, "jig_anode_disk", (0.0, 0.0, 4.25), 7.5, 0.5, "0.75 0.78 0.82 1.0")
        elif st_name == "output_tray_finished":
            # Progressive 48-cell removable carrier grid (8x6); populated live during animation
            for idx_cell in range(CARRIER_SLOTS):
                row, col = divmod(idx_cell, CARRIER_COLS)
                gx = (col - (CARRIER_COLS - 1) / 2) * sw / CARRIER_COLS
                gy = (row - (CARRIER_ROWS - 1) / 2) * sd / CARRIER_ROWS
                _add_cyl(st_body, f"carrier_pad_{idx_cell}", (gx, gy, 0), 11, 0.4, GRAPHITE)
                cell_b = ET.SubElement(
                    st_body,
                    "body",
                    {"name": f"output_cell_{idx_cell}_body", "pos": _fmt([_m(gx), _m(gy), _m(1.8)])},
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
            _add_box(st_body, "ocv_column", (0, 37, 25), (18, 12, 50), STEEL)
            _add_box(st_body, "ocv_contact", (0, 0, 0), (25, 25, 2 * CONTACT_HEIGHT), GRAPHITE)
            probe_b = ET.SubElement(
                st_body,
                "body",
                {"name": "ocv_probe_head_body", "pos": _fmt([0.0, _m(28.0), _m(PROBE_HEIGHT)])},
            )
            ET.SubElement(
                probe_b,
                "joint",
                {"name": "ocv_probe_z", "type": "slide", "axis": "0 0 1", "range": f"{-_m(36.0):.5f} 0"},
            )
            ET.SubElement(probe_b, "joint", name="ocv_probe_y", type="slide", axis="0 1 0", range="0 .025")
            _add_box(probe_b, "ocv_probe_arm", (0.0, -14.0, 0.0), (14.0, 36.0, 10.0), "0.78 0.52 0.95 1.0")
            _add_cyl(probe_b, "ocv_probe_pin", (0.0, -28.0, 7 - PROBE_DROP), 3.0, 14.0, "0.95 0.80 0.22 1.0")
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
                    _add_cyl(st_body, f"{st_name}_well_{gx}_{gy}", (gx * 26, gy * 26, 0), 10.5, 0.2, RUBBER)
                    _add_cyl(
                        st_body,
                        f"{st_name}_disk_{gx}_{gy}",
                        (gx * 26.0, gy * 26.0, 1.0),
                        8.5,
                        2.0,
                        disk_rgba,
                    )


def _build_vision_mount(worldbody: ET.Element, layout: LayoutConfig) -> None:
    cam = layout.vision_camera
    vx, vy, vz = cam.position_mm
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

    # Rear-wall cantilever and vertical drop to the top of the camera.
    d = layout.glovebox.depth_mm
    span = d - vy
    _add_box(worldbody, "vision_mount", (vx, d - 8, vz + 83), (75, 16, 80), GRAPHITE)
    _add_box(
        worldbody,
        "vision_rail",
        (vx, vy + span / 2, vz + 83),
        (30, span, 30),
        STEEL,
        MASK_ENV,
        MASK_ARM1 | MASK_ARM2,
    )
    _add_box(worldbody, "vision_drop", (vx, vy, vz + 51), (24, 26, 68), GRAPHITE, MASK_ENV, MASK_ARM1 | MASK_ARM2)
    _add_cyl(worldbody, "vision_lens_ring", (vx, vy, vz - 24), 15, 3, CYAN)

    _add_box(worldbody, "vision_cable", (vx, vy + span / 2, vz + 99), (8, span, 6), RUBBER)
    for i in range(3):
        _add_box(
            worldbody, f"vision_clamp_{i}", (vx, vy + span * (0.12 + 0.36 * i), vz + 85), (34, 10, 36), GRAPHITE
        )
    _add_box(worldbody, "vision_led", (vx, vy - 23, vz + 7), (16, 2, 3), CYAN)


def build_mujoco_xml(layout: LayoutConfig) -> str:
    """Construct complete MJCF XML string for the ODACell v2 Argon glovebox digital twin."""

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

    visual = ET.SubElement(mujoco_el, "visual")
    ET.SubElement(visual, "global", offwidth="1920", offheight="1200")
    ET.SubElement(visual, "quality", shadowsize="4096", offsamples="4")
    ET.SubElement(visual, "map", znear="0.001")
    ET.SubElement(
        visual, "headlight", diffuse="0.32 0.32 0.34", ambient="0.36 0.37 0.4", specular="0.16 0.16 0.16"
    )
    asset = ET.SubElement(mujoco_el, "asset")
    ET.SubElement(
        asset,
        "texture",
        type="skybox",
        builtin="gradient",
        width="256",
        height="256",
        rgb1="0.36 0.43 0.53",
        rgb2="0.85 0.88 0.92",
    )

    worldbody = ET.SubElement(mujoco_el, "worldbody")

    _build_enclosure(worldbody, layout)
    _build_liquid_handler(worldbody, layout)
    _build_crimper(worldbody, layout)
    _build_stations(worldbody, layout)
    _build_vision_mount(worldbody, layout)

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

    # Dynamic in-flight coin cells and the component carried by the nozzle
    # Each has 3 world-frame slide joints (x, y, z) and contype=0/conaffinity=0 (visual only)
    for dyn_name, radius_mm, height_mm, rgba in [
        ("active_cell_stacker", 10.5, 3.6, "0.90 0.82 0.28 1.0"),  # gold-tinted active CR2032 in Arm #1 / OT-2
        (
            "active_cell_crimper",
            10.5,
            TRANSFER_CELL_HEIGHT,
            "0.86 0.90 0.96 1.0",
        ),  # silver CR2032 in Arm #2 / Crimper / OCV
        ("arm1_carried_part", 8.5, 1.4, "0.18 0.82 0.72 1.0"),  # teal component disk held by Arm #1 nozzle
    ]:
        dyn_b = ET.SubElement(worldbody, "body", {"name": f"{dyn_name}_body", "pos": "0.1 0.1 -0.01"})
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

    # Exclude added robot trim from inertia calculations on the moving links.
    for body in worldbody.iter("body"):
        if body.get("name", "").startswith(("stacker_arm_", "crimper_arm_")):
            for geom in body.findall("geom"):
                if geom.get("contype") == "0" and not geom.get("name").endswith(("_shoulder_cap", "_elbow_cap")):
                    geom.set("mass", "0")

    ET.indent(mujoco_el, space="  ")
    return ET.tostring(mujoco_el, encoding="unicode")


def compile_mujoco_model(layout: LayoutConfig) -> tuple[mujoco.MjModel, mujoco.MjData, str]:
    """Build and compile the MuJoCo model and data structures from a LayoutConfig."""
    xml_str = build_mujoco_xml(layout)
    model = mujoco.MjModel.from_xml_string(xml_str)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data, xml_str
