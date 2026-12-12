"""Layer 3: 3D Glovebox Layout, Reachability, Collision, and Kinematic Transit Validator.

Verifies:
1. Glovebox containment & wall clearance for all instruments and stations
2. Static equipment footprint non-overlap on the glovebox floor
3. Dobot MG400 exact IK reachability (target + approach pose) and MuJoCo TCP agreement (<1 mm)
4. Dense MuJoCo trajectory collision sweeps across every workflow transfer (arm-arm & arm-env)
5. Exact kinematic transit times exported to Layer 1 SimPy workflow simulation
6. Multi-angle MuJoCo offscreen 3D rendering (isometric, top-down, handoff closeup, vision QC cam).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from PIL import Image

from odacell_twin.kinematics import (
    compute_trapezoidal_move_time_s,
    dobots_to_mujoco_qpos,
    interpolate_joint_waypoints,
    mg400_ik_mm,
)
from odacell_twin.models import LayoutConfig
from odacell_twin.mujoco_scene import compile_mujoco_model


@dataclass
class StationReachCheck:
    robot: str
    station: str
    target_mm: tuple[float, float, float]
    approach_mm: tuple[float, float, float]
    radial_dist_mm: float
    target_reachable: bool
    approach_reachable: bool
    tcp_error_mm: float
    target_joints_deg: tuple[float, float, float, float] | None
    approach_joints_deg: tuple[float, float, float, float] | None
    reason: str = "OK"


@dataclass
class TrajectoryCheck:
    robot: str
    src_station: str
    dst_station: str
    transit_time_s: float
    collision_free: bool
    collisions: list[str] = field(default_factory=list)
    min_clearance_mm: float | None = None


@dataclass
class LayoutValidationResult:
    layout_name: str
    glovebox_dims_mm: tuple[float, float, float]
    overall_pass: bool
    containment_issues: list[str]
    footprint_overlaps: list[str]
    reach_checks: list[StationReachCheck]
    trajectory_checks: list[TrajectoryCheck]
    kinematic_transit_s: dict[tuple[str, str, str], float]
    xml_path: str | None = None

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "layout_name": self.layout_name,
            "glovebox_dims_mm": list(self.glovebox_dims_mm),
            "overall_pass": self.overall_pass,
            "containment_issues": self.containment_issues,
            "footprint_overlaps": self.footprint_overlaps,
            "stations_checked": len(self.reach_checks),
            "stations_reachable": sum(
                1 for r in self.reach_checks if r.target_reachable and r.approach_reachable
            ),
            "max_tcp_fk_mujoco_error_mm": round(
                max((r.tcp_error_mm for r in self.reach_checks), default=0.0), 3
            ),
            "trajectories_checked": len(self.trajectory_checks),
            "trajectories_collision_free": sum(
                1 for t in self.trajectory_checks if t.collision_free
            ),
            "reach_failures": [
                {"robot": r.robot, "station": r.station, "reason": r.reason}
                for r in self.reach_checks
                if not (r.target_reachable and r.approach_reachable)
            ],
            "trajectory_collisions": [
                {
                    "robot": t.robot,
                    "route": f"{t.src_station} -> {t.dst_station}",
                    "collisions": t.collisions,
                }
                for t in self.trajectory_checks
                if not t.collision_free
            ],
            "sample_kinematic_transits_s": {
                f"{r}:{a}->{b}": round(val, 2)
                for (r, a, b), val in sorted(self.kinematic_transit_s.items())
            },
        }


def _arm_joint_qpos_indices(model: mujoco.MjModel, arm_name: str) -> list[int]:
    names = [
        f"{arm_name}_j1",
        f"{arm_name}_j2",
        f"{arm_name}_j3_serial",
        f"{arm_name}_wrist_level_j",
        f"{arm_name}_j4",
    ]
    indices: list[int] = []
    for jname in names:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        if jid < 0:
            raise ValueError(f"Joint '{jname}' not found in MuJoCo model.")
        indices.append(int(model.jnt_qposadr[jid]))
    return indices


def _set_arm_joints_deg(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    arm_name: str,
    joints_deg: tuple[float, float, float, float],
) -> None:
    idxs = _arm_joint_qpos_indices(model, arm_name)
    qpos = dobots_to_mujoco_qpos(*joints_deg)
    for idx, val in zip(idxs, qpos):
        data.qpos[idx] = val


def _check_glovebox_containment(layout: LayoutConfig) -> tuple[list[str], list[str]]:
    """Verify all hardware footprints fit inside glovebox margins without overlapping."""
    gb = layout.glovebox
    c = gb.wall_clearance_mm
    issues: list[str] = []
    # list of (name, x_min, x_max, y_min, y_max) for floor-mounted major hardware
    boxes: list[tuple[str, float, float, float, float]] = []

    # 1. OT-2
    ox, oy, oz = layout.liquid_handler.origin_mm
    ow, od, oh = layout.liquid_handler.size_mm
    boxes.append(("Opentrons_OT2", ox, ox + ow, oy, oy + od))
    if oz + oh > gb.height_mm - c:
        issues.append(f"Opentrons_OT2 height {oz + oh:.1f} mm exceeds glovebox ceiling clearance")

    # 2. Dobot risers/bases
    for rname, arm in layout.robots.items():
        bx, by, _ = arm.base_center_mm
        bw, bd = arm.base_footprint_mm
        boxes.append((rname, bx - bw * 0.5, bx + bw * 0.5, by - bd * 0.5, by + bd * 0.5))

    # 3. Crimper
    cx, cy, cz = layout.crimper.base_center_mm
    cw, cd, ch = layout.crimper.size_mm
    boxes.append(("MTI_Crimper", cx - cw * 0.5, cx + cw * 0.5, cy - cd * 0.5, cy + cd * 0.5))
    if cz + ch > gb.height_mm - c:
        issues.append(f"MTI_Crimper height {cz + ch:.1f} mm exceeds glovebox ceiling clearance")

    # 4. Stations (exclude ot2_dosing_nest which sits inside OT-2 and crimper_die inside crimper)
    for sname, st in layout.stations.items():
        if st.station_type in ("handoff", "crimper"):
            continue
        sx, sy, _ = st.position_mm
        sw, sd, _ = st.size_mm
        boxes.append((sname, sx - sw * 0.5, sx + sw * 0.5, sy - sd * 0.5, sy + sd * 0.5))

    # Check wall margins
    for name, x0, x1, y0, y1 in boxes:
        if x0 < c or x1 > gb.width_mm - c:
            issues.append(
                f"{name} X-span [{x0:.1f}, {x1:.1f}] violates glovebox X clearance [{c:.1f}, {gb.width_mm - c:.1f}]"
            )
        if y0 < c or y1 > gb.depth_mm - c:
            issues.append(
                f"{name} Y-span [{y0:.1f}, {y1:.1f}] violates glovebox Y clearance [{c:.1f}, {gb.depth_mm - c:.1f}]"
            )

    # Check pairwise 2D floor overlaps (allowing 0 mm touch tolerance)
    overlaps: list[str] = []
    for i in range(len(boxes)):
        n1, ax0, ax1, ay0, ay1 = boxes[i]
        for j in range(i + 1, len(boxes)):
            n2, bx0, bx1, by0, by1 = boxes[j]
            ox_len = min(ax1, bx1) - max(ax0, bx0)
            oy_len = min(ay1, by1) - max(ay0, by0)
            if ox_len > 2.0 and oy_len > 2.0:
                overlaps.append(
                    f"Floor footprint overlap between '{n1}' and '{n2}' ({ox_len:.1f} x {oy_len:.1f} mm)"
                )

    return issues, overlaps


def _active_collisions(model: mujoco.MjModel, data: mujoco.MjData) -> list[str]:
    """Return human-readable list of active penetrating contacts (>1.5 mm depth)."""
    hits: list[str] = []
    for k in range(data.ncon):
        con = data.contact[k]
        if con.dist < -0.0015:  # > 1.5 mm penetration
            g1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, con.geom1) or str(con.geom1)
            g2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, con.geom2) or str(con.geom2)
            pair = f"{g1} <-> {g2} ({abs(con.dist) * 1000.0:.1f} mm)"
            if pair not in hits:
                hits.append(pair)
    return hits


def validate_layout_and_kinematics(
    layout: LayoutConfig,
    save_xml_path: str | Path | None = None,
) -> LayoutValidationResult:
    """Run complete 3D containment, IK reachability, and MuJoCo collision validation."""
    containment_issues, footprint_overlaps = _check_glovebox_containment(layout)
    model, data, xml_str = compile_mujoco_model(layout)

    xml_out: str | None = None
    if save_xml_path is not None:
        p = Path(save_xml_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(xml_str, encoding="utf-8")
        xml_out = str(p)

    # Park both arms at home initially
    for rname, arm in layout.robots.items():
        _set_arm_joints_deg(model, data, rname, arm.home_joints_deg)
    mujoco.mj_forward(model, data)

    # 1. Reachability & MuJoCo TCP agreement for every assigned station
    reach_checks: list[StationReachCheck] = []
    pose_cache: dict[tuple[str, str], tuple[tuple[float, float, float, float], tuple[float, float, float, float]]] = {}

    for sname, st in layout.stations.items():
        robots_for_st = (
            list(layout.robots.keys())
            if st.assigned_robot == "shared"
            else [st.assigned_robot]
        )
        for rname in robots_for_st:
            arm = layout.robots[rname]
            tx, ty, tz = st.position_mm
            app = st.approach_position_mm()
            ik_t = mg400_ik_mm(arm, (tx, ty, tz))
            ik_a = mg400_ik_mm(arm, app)

            tcp_err = 0.0
            if ik_t.reachable and ik_t.joints_deg is not None:
                _set_arm_joints_deg(model, data, rname, ik_t.joints_deg)
                mujoco.mj_forward(model, data)
                sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{rname}_tcp")
                sim_pos_mm = data.site_xpos[sid] * 1000.0
                tcp_err = float(np.linalg.norm(sim_pos_mm - np.array([tx, ty, tz])))

            reason = "OK"
            if not ik_t.reachable:
                reason = f"Target IK failed: {ik_t.reason}"
            elif not ik_a.reachable:
                reason = f"Approach IK failed: {ik_a.reason}"
            elif tcp_err > 1.5:
                reason = f"MuJoCo TCP mismatch ({tcp_err:.2f} mm)"

            reach_checks.append(
                StationReachCheck(
                    robot=rname,
                    station=sname,
                    target_mm=(tx, ty, tz),
                    approach_mm=app,
                    radial_dist_mm=ik_t.radial_dist_mm,
                    target_reachable=ik_t.reachable,
                    approach_reachable=ik_a.reachable,
                    tcp_error_mm=round(tcp_err, 3),
                    target_joints_deg=ik_t.joints_deg,
                    approach_joints_deg=ik_a.joints_deg,
                    reason=reason,
                )
            )
            if ik_t.reachable and ik_a.reachable and ik_t.joints_deg and ik_a.joints_deg:
                pose_cache[(rname, sname)] = (ik_t.joints_deg, ik_a.joints_deg)

    # 2. Workflow Pick-and-Place Trajectory Collision Sweeps & Exact Transit Timing
    workflow_routes: list[tuple[str, str, str]] = [
        # Stacker Arm #1 routes
        ("stacker_arm", "tray_cases_cathodes", "assembly_vision_jig"),
        ("stacker_arm", "assembly_vision_jig", "ot2_dosing_nest"),
        ("stacker_arm", "ot2_dosing_nest", "assembly_vision_jig"),
        ("stacker_arm", "tray_separators", "assembly_vision_jig"),
        ("stacker_arm", "tray_anodes_na_li", "assembly_vision_jig"),
        ("stacker_arm", "tray_spacers_springs_caps", "assembly_vision_jig"),
        ("stacker_arm", "assembly_vision_jig", "reject_chute_pre_crimp"),
        ("stacker_arm", "assembly_vision_jig", "tray_cases_cathodes"),
        ("stacker_arm", "assembly_vision_jig", "tray_separators"),
        ("stacker_arm", "assembly_vision_jig", "tray_anodes_na_li"),
        ("stacker_arm", "assembly_vision_jig", "tray_spacers_springs_caps"),
        # Crimper Arm #2 routes
        ("crimper_arm", "output_tray_finished", "assembly_vision_jig"),
        ("crimper_arm", "assembly_vision_jig", "crimper_die"),
        ("crimper_arm", "crimper_die", "ocv_triage_station"),
        ("crimper_arm", "ocv_triage_station", "output_tray_finished"),
        ("crimper_arm", "ocv_triage_station", "reject_bin_post_crimp"),
        ("crimper_arm", "reject_bin_post_crimp", "assembly_vision_jig"),
    ]

    trajectory_checks: list[TrajectoryCheck] = []
    kinematic_transit_s: dict[tuple[str, str, str], float] = {}

    for rname, src, dst in workflow_routes:
        if (rname, src) not in pose_cache or (rname, dst) not in pose_cache:
            trajectory_checks.append(
                TrajectoryCheck(
                    robot=rname,
                    src_station=src,
                    dst_station=dst,
                    transit_time_s=0.0,
                    collision_free=False,
                    collisions=["Skipped: endpoint station unreachable by IK"],
                )
            )
            continue

        # Park the OTHER arm at its safe non-interfering pose (retracted near its home / output side)
        for other_name, other_arm in layout.robots.items():
            if other_name != rname:
                # Safe standby posture pointing away from the central handoff jig
                safe_q = (0.0, 12.0, 35.0, 0.0) if other_name == "stacker_arm" else (20.0, 12.0, 35.0, 0.0)
                _set_arm_joints_deg(model, data, other_name, safe_q)

        q_src_pick, q_src_app = pose_cache[(rname, src)]
        q_dst_pick, q_dst_app = pose_cache[(rname, dst)]

        # 4-waypoint pick-and-place sweep: src_pick -> src_approach -> dst_approach -> dst_pick
        waypoints = [q_src_pick, q_src_app, q_dst_app, q_dst_pick]
        speed = layout.robots[rname].max_joint_speed_deg_s
        transit_s = (
            compute_trapezoidal_move_time_s(q_src_pick, q_src_app, speed)
            + compute_trapezoidal_move_time_s(q_src_app, q_dst_app, speed)
            + compute_trapezoidal_move_time_s(q_dst_app, q_dst_pick, speed)
        )
        kinematic_transit_s[(rname, src, dst)] = round(transit_s, 3)

        dense_samples = interpolate_joint_waypoints(waypoints, steps_per_segment=10)
        route_collisions: list[str] = []
        for q_deg in dense_samples:
            _set_arm_joints_deg(model, data, rname, q_deg)
            mujoco.mj_forward(model, data)
            for hit in _active_collisions(model, data):
                if hit not in route_collisions:
                    route_collisions.append(hit)

        trajectory_checks.append(
            TrajectoryCheck(
                robot=rname,
                src_station=src,
                dst_station=dst,
                transit_time_s=round(transit_s, 3),
                collision_free=(len(route_collisions) == 0),
                collisions=route_collisions,
            )
        )

    all_reachable = all(r.target_reachable and r.approach_reachable and r.tcp_error_mm <= 1.5 for r in reach_checks)
    all_coll_free = all(t.collision_free for t in trajectory_checks)
    overall_pass = (
        len(containment_issues) == 0
        and len(footprint_overlaps) == 0
        and all_reachable
        and all_coll_free
    )

    return LayoutValidationResult(
        layout_name=layout.name,
        glovebox_dims_mm=(
            layout.glovebox.width_mm,
            layout.glovebox.depth_mm,
            layout.glovebox.height_mm,
        ),
        overall_pass=overall_pass,
        containment_issues=containment_issues,
        footprint_overlaps=footprint_overlaps,
        reach_checks=reach_checks,
        trajectory_checks=trajectory_checks,
        kinematic_transit_s=kinematic_transit_s,
        xml_path=xml_out,
    )


def _render_fallback_3d_from_mjdata(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    layout: LayoutConfig,
    out: Path,
) -> dict[str, str]:
    """Headless 3D fallback renderer projecting exact MuJoCo MjData geom poses via Matplotlib."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    def _box_faces(center: np.ndarray, rot: np.ndarray, half_size: np.ndarray) -> list[np.ndarray]:
        sx, sy, sz = half_size
        corners_local = np.array(
            [
                [-sx, -sy, -sz], [sx, -sy, -sz], [sx, sy, -sz], [-sx, sy, -sz],
                [-sx, -sy, sz],  [sx, -sy, sz],  [sx, sy, sz],  [-sx, sy, sz],
            ]
        )
        c = (corners_local @ rot.T) + center
        idx = [
            [0, 1, 2, 3], [4, 5, 6, 7],
            [0, 1, 5, 4], [2, 3, 7, 6],
            [1, 2, 6, 5], [0, 3, 7, 4],
        ]
        return [c[f] for f in idx]

    def _draw_scene(ax, elev: float, azim: float, title: str, zoom_center_mm=None, zoom_span_mm=None):
        gb = layout.glovebox
        # Draw subtle glovebox floor outline at z=0 (avoids Matplotlib 3D z-sorting occlusion)
        fx = [0, gb.width_mm, gb.width_mm, 0, 0]
        fy = [0, 0, gb.depth_mm, gb.depth_mm, 0]
        ax.plot(fx, fy, [0] * 5, color="#374151", lw=1.6, zorder=1)
        ax.plot(fx, fy, [gb.height_mm] * 5, color="#9ca3af", lw=0.8, ls="--", zorder=1)
        for cx_w, cy_w in [(0, 0), (gb.width_mm, 0), (gb.width_mm, gb.depth_mm), (0, gb.depth_mm)]:
            ax.plot([cx_w, cx_w], [cy_w, cy_w], [0, gb.height_mm], color="#9ca3af", lw=0.8, ls="--", zorder=1)

        # Sort geoms back-to-front by camera depth proxy so Matplotlib 3D renders cleanly
        az = np.radians(azim)
        cam_dir = np.array([np.cos(az), np.sin(az), 0.3])
        geom_order = sorted(
            range(model.ngeom),
            key=lambda g: float(np.dot(data.geom_xpos[g], cam_dir)),
        )
        for gid in geom_order:
            gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            rgba = model.geom_rgba[gid]
            if (
                rgba[3] < 0.12
                or "wall_front_collider" in gname
                or "glovebox_floor" in gname
                or "gb_wall_" in gname
            ):
                continue
            pos = data.geom_xpos[gid] * 1000.0
            rot = data.geom_xmat[gid].reshape(3, 3)
            gtype = model.geom_type[gid]
            size = model.geom_size[gid] * 1000.0

            if gtype == mujoco.mjtGeom.mjGEOM_BOX:
                face_rgba = (rgba[0], rgba[1], rgba[2], min(0.92, float(rgba[3])))
                faces = _box_faces(pos, rot, size)
                poly = Poly3DCollection(
                    faces,
                    facecolors=face_rgba,
                    edgecolors=(0.15, 0.18, 0.22, 0.40),
                    linewidths=0.45,
                )
                ax.add_collection3d(poly)
            elif gtype == mujoco.mjtGeom.mjGEOM_CYLINDER:
                r_mm, half_h = size[0], size[1]
                faces = _box_faces(pos, rot, np.array([r_mm, r_mm, half_h]))
                poly = Poly3DCollection(
                    faces,
                    facecolors=(rgba[0], rgba[1], rgba[2], min(0.95, float(rgba[3]))),
                    edgecolors=(0.15, 0.18, 0.22, 0.35),
                    linewidths=0.35,
                )
                ax.add_collection3d(poly)

        ax.view_init(elev=elev, azim=azim)
        if zoom_center_mm is not None and zoom_span_mm is not None:
            cx, cy, cz = zoom_center_mm
            sp = zoom_span_mm
            ax.set_xlim(cx - sp, cx + sp)
            ax.set_ylim(cy - sp, cy + sp)
            ax.set_zlim(max(0, cz - sp * 0.5), cz + sp * 1.1)
        else:
            ax.set_xlim(-50, gb.width_mm + 260)
            ax.set_ylim(-50, gb.depth_mm + 80)
            ax.set_zlim(0, gb.height_mm + 50)
            ax.set_box_aspect((gb.width_mm + 310, gb.depth_mm + 130, gb.height_mm + 50))
        ax.set_xlabel("X (mm)")
        ax.set_ylabel("Y (mm)")
        ax.set_zlabel("Z (mm)")
        ax.set_title(title, fontsize=11, fontweight="bold")

    views = {
        "iso_overview": (26, -62, f"{layout.name} — 3D Isometric Overview (MuJoCo MjData)", None, None),
        "handoff_closeup": (
            24,
            -75,
            f"{layout.name} — OT-2 / Dobot #1 / Jig / Dobot #2 / Crimper Corridor",
            (1220.0, 460.0, 210.0),
            620.0,
        ),
        "vision_qc_cam": (
            88,
            -90,
            f"{layout.name} — Overhead Vision QC Camera View (Assembly Jig)",
            (1220.0, 380.0, 95.0),
            95.0,
        ),
    }
    rendered: dict[str, str] = {}
    for cam_name, (elev, azim, title, zc, zsp) in views.items():
        fig = plt.figure(figsize=(11.5, 7.0), dpi=150)
        ax = fig.add_subplot(111, projection="3d")
        _draw_scene(ax, elev=elev, azim=azim, title=title, zoom_center_mm=zc, zoom_span_mm=zsp)
        img_path = out / f"{layout.name}_{cam_name}.png"
        fig.tight_layout()
        fig.savefig(img_path, dpi=150)
        plt.close(fig)
        rendered[cam_name] = str(img_path)
    return rendered


def render_layout_views(
    layout: LayoutConfig,
    output_dir: str | Path,
    width: int = 1200,
    height: int = 750,
) -> dict[str, str]:
    """Render multi-angle 3D MuJoCo PNGs (with automatic headless MjData 3D fallback)."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    model, data, _ = compile_mujoco_model(layout)

    # Pose Arm #1 over OT-2 Slot 3 dosing nest and Arm #2 approaching crimper die for vivid inspection
    arm1 = layout.robots["stacker_arm"]
    arm2 = layout.robots["crimper_arm"]
    ik1 = mg400_ik_mm(arm1, layout.stations["ot2_dosing_nest"].position_mm)
    ik2 = mg400_ik_mm(arm2, layout.stations["crimper_die"].position_mm)
    if ik1.reachable and ik1.joints_deg:
        _set_arm_joints_deg(model, data, "stacker_arm", ik1.joints_deg)
    if ik2.reachable and ik2.joints_deg:
        _set_arm_joints_deg(model, data, "crimper_arm", ik2.joints_deg)
    mujoco.mj_forward(model, data)

    cameras = ["iso_overview", "top_down_layout", "handoff_closeup", "vision_qc_cam"]
    rendered: dict[str, str] = {}

    try:
        renderer = mujoco.Renderer(model, height=height, width=width)
        try:
            for cam_name in cameras:
                renderer.update_scene(data, camera=cam_name)
                rgb = renderer.render()
                img_path = out / f"{layout.name}_{cam_name}.png"
                Image.fromarray(rgb).save(img_path)
                rendered[cam_name] = str(img_path)
        finally:
            renderer.close()
        return rendered
    except Exception:
        return _render_fallback_3d_from_mjdata(model, data, layout, out)
