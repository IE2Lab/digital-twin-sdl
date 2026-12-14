"""Live 3D MuJoCo Animation & GIF/MP4 Video Exporter for ODACell v2 Digital Twin.

Drives the articulated MuJoCo 3D glovebox scene directly from the real Layer 1 SimPy
workflow timeline:
- Opentrons OT-2 3-axis gantry & P300 pipette (stock mixing + Slot 3 split-dosing)
- Dobot MG400 #1 (stacker arm) with collision-free 3D approach vectors
- Dobot MG400 #2 (crimper/QC arm) with horizontal C-frame crimper entry
- MTI MSK-160E press ram stroke during crimping
- OCV pogo-pin probe actuation during post-crimp triage
- Moving in-flight coin cells, carried component disks, and progressive output tray filling.
"""

from __future__ import annotations

import bisect
import math
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
from PIL import Image, ImageDraw

from odacell_twin.hal import ActivitySpan
from odacell_twin.kinematics import dobots_to_mujoco_qpos, mg400_ik_mm
from odacell_twin.layout_validator import validate_layout_and_kinematics
from odacell_twin.models import LayoutConfig
from odacell_twin.mujoco_scene import (
    CARRIER_SLOTS,
    CONTACT_HEIGHT,
    MM_TO_M,
    OT2_GANTRY_OFFSET,
    OT2_TIP_DROP,
    OT2_ZERO,
    PISTON_HEIGHT,
    PROBE_DROP,
    PROBE_HEIGHT,
    RAM_CLEARANCE,
    TRANSFER_CELL_HEIGHT,
    compile_mujoco_model,
)
from odacell_twin.rendering import render_frames
from odacell_twin.workflow_sim import WorkflowSimulationResult, run_workflow_simulation

# Local OT-2 deck slot coordinates relative to OT-2 gantry zero (Slot 1 front-left = (0, 0))
OT2_SLOT_XY_MM: dict[str, tuple[float, float]] = {
    "li_tips": (0.0, 0.0),
    "na_tips": (145.0, 0.0),
    "li_stocks": (0.0, 105.0),
    "na_stocks": (145.0, 105.0),
    "solvents": (290.0, 105.0),
    "additives": (0.0, 210.0),
    "li_mix_plate": (145.0, 210.0),
    "na_mix_plate": (290.0, 210.0),
}


def _smoothstep(u: float) -> float:
    u = max(0.0, min(1.0, u))
    return u * u * (3.0 - 2.0 * u)


def _lerp_tuple(
    a: tuple[float, ...], b: tuple[float, ...], alpha: float
) -> tuple[float, ...]:
    s = _smoothstep(alpha)
    return tuple(x + s * (y - x) for x, y in zip(a, b))


@dataclass
class FrameHUD:
    sim_time_s: float
    total_time_s: float
    chemistry: str
    ot2_status: str
    arm1_status: str
    arm2_status: str
    crimper_status: str
    cells_completed: int
    cells_total: int


class WorkflowAnimator:
    """Evaluates continuous MuJoCo qpos states from a discrete-event SimPy WorkflowSimulationResult."""

    def __init__(
        self,
        layout: LayoutConfig,
        wf_result: WorkflowSimulationResult,
    ) -> None:
        self.layout = layout
        self.wf = wf_result
        self.model, self.data, _ = compile_mujoco_model(layout)

        # The static inspection stack is replaced by the moving workpiece in playback.
        for name in ("jig_cr2032_case", "jig_cathode_lfp", "jig_separator", "jig_anode_disk"):
            self.model.geom(name).rgba[3] = 0

        # Cache joint qpos indices for O(1) per-frame updates
        self._jidx: dict[str, int] = {}
        for jid in range(self.model.njnt):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, jid)
            if name:
                self._jidx[name] = int(self.model.jnt_qposadr[jid])

        self._site_arm1_tcp = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, "stacker_arm_tcp"
        )
        self._site_arm2_tcp = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, "crimper_arm_tcp"
        )

        # Precompute analytical IK poses (target + approach) for every robot/station pair
        self._ik_target: dict[tuple[str, str], tuple[float, float, float, float]] = {}
        self._ik_approach: dict[tuple[str, str], tuple[float, float, float, float]] = {}
        for sname, st in layout.stations.items():
            robots = (
                list(layout.robots.keys())
                if st.assigned_robot == "shared"
                else [st.assigned_robot]
            )
            for rname in robots:
                arm = layout.robots[rname]
                # A suction pickup touches the top of the stock or case, not the deck.
                x, y, z = st.position_mm
                if rname == "stacker_arm":
                    z += 2.0 if st.station_type == "consumable_tray" else 3.6
                ik_t = mg400_ik_mm(arm, (x, y, z))
                ik_a = mg400_ik_mm(arm, st.approach_position_mm())
                if ik_t.reachable and ik_t.joints_deg:
                    self._ik_target[(rname, sname)] = ik_t.joints_deg
                if ik_a.reachable and ik_a.joints_deg:
                    self._ik_approach[(rname, sname)] = ik_a.joints_deg

        # Safe parked home postures (pointing away from shared assembly jig)
        self._safe_home: dict[str, tuple[float, float, float, float]] = {
            "stacker_arm": (0.0, 12.0, 35.0, 0.0),
            "crimper_arm": (20.0, 12.0, 35.0, 0.0),
        }

        # Index SimPy spans by resource sorted by start time for fast O(log N) lookup
        self._spans_by_res: dict[str, list[ActivitySpan]] = {}
        self._starts_by_res: dict[str, list[float]] = {}
        for sp in wf_result.spans:
            self._spans_by_res.setdefault(sp.resource, []).append(sp)
        for res, sp_list in self._spans_by_res.items():
            sp_list.sort(key=lambda s: s.start_s)
            self._starts_by_res[res] = [s.start_s for s in sp_list]

        # Precompute completion timestamps of passed output placements
        self._output_done_times = sorted(
            sp.start_s + 0.88 * sp.duration_s
            for sp in self._spans_by_res.get("crimper_arm", [])
            if sp.task.startswith("place_output:")
        )

    def _find_span(
        self, resource: str, t_s: float
    ) -> tuple[ActivitySpan | None, ActivitySpan | None]:
        """Return (active_span_at_t, most_recent_finished_span_before_t)."""
        spans = self._spans_by_res.get(resource)
        if not spans:
            return None, None
        starts = self._starts_by_res[resource]
        idx = bisect.bisect_right(starts, t_s) - 1
        if idx < 0:
            return None, None
        sp = spans[idx]
        if sp.start_s <= t_s <= sp.end_s:
            prev = spans[idx - 1] if idx > 0 else None
            return sp, prev
        return None, sp

    def _set_joint(self, name: str, val: float) -> None:
        if name in self._jidx:
            self.data.qpos[self._jidx[name]] = val

    def _set_arm_deg(self, arm_name: str, q_deg: tuple[float, float, float, float]) -> None:
        q_rad = dobots_to_mujoco_qpos(*q_deg)
        for suffix, v in zip(["j1", "j2", "j3_serial", "wrist_level_j", "j4"], q_rad):
            self._set_joint(f"{arm_name}_{suffix}", v)

    def _set_dyn_body_mm(self, name: str, x_mm: float, y_mm: float, z_mm: float) -> None:
        origin = self.model.body(f"{name}_body").pos
        for axis, coord, offset in zip("xyz", (x_mm, y_mm, z_mm), origin):
            self._set_joint(f"{name}_{axis}", coord * MM_TO_M - offset)

    def _standby_pose(self, arm_name, previous, t_s):
        """Retract continuously from the last approach, including short inspection pauses."""
        home = self._safe_home[arm_name]
        if previous is None:
            return home
        last = self._ik_approach.get((arm_name, previous.place_station), home)
        return _lerp_tuple(last, home, (t_s - previous.end_s) / 1.2)

    def _eval_arm_span(
        self, arm_name: str, sp: ActivitySpan, t_s: float
    ) -> tuple[tuple[float, float, float, float], bool]:
        """Evaluate smooth 6-segment pick-and-place trajectory; returns (joints_deg, is_carrying)."""
        u = (t_s - sp.start_s) / max(sp.duration_s, 1e-6)
        u = max(0.0, min(1.0, u))

        pick_st = sp.pick_station or "assembly_vision_jig"
        place_st = sp.place_station or "assembly_vision_jig"

        _, previous = self._find_span(arm_name, sp.start_s)
        q_start = self._standby_pose(arm_name, previous, sp.start_s)
        q_pick_app = self._ik_approach.get((arm_name, pick_st), self._safe_home[arm_name])
        q_pick = self._ik_target.get((arm_name, pick_st), q_pick_app)
        q_place_app = self._ik_approach.get((arm_name, place_st), self._safe_home[arm_name])
        q_place = self._ik_target.get((arm_name, place_st), q_place_app)

        # 6 smooth phases across u in [0, 1]:
        # [0.00, 0.22]: transit to pick approach
        # [0.22, 0.36]: descend/enter to pick target (pick item at u=0.36)
        # [0.36, 0.48]: retract/exit to pick approach (carrying)
        # [0.48, 0.72]: transit to place approach (carrying)
        # [0.72, 0.88]: descend/enter to place target (release at u=0.88)
        # [0.88, 1.00]: retract/exit to place approach
        if u < 0.22:
            return _lerp_tuple(q_start, q_pick_app, u / 0.22), False
        if u < 0.36:
            return _lerp_tuple(q_pick_app, q_pick, (u - 0.22) / 0.14), False
        if u < 0.48:
            return _lerp_tuple(q_pick, q_pick_app, (u - 0.36) / 0.12), True
        if u < 0.72:
            return _lerp_tuple(q_pick_app, q_place_app, (u - 0.48) / 0.24), True
        if u < 0.88:
            return _lerp_tuple(q_place_app, q_place, (u - 0.72) / 0.16), True
        return _lerp_tuple(q_place, q_place_app, (u - 0.88) / 0.12), False

    def _eval_ot2(self, sp: ActivitySpan | None, t_s: float) -> tuple[float, float, float, str]:
        """Compute OT-2 gantry (x_mm, y_mm, z_mm) local joint values and status label."""
        if sp is None:
            return (145.0, 210.0, 0.0, "Idle")
        u = (t_s - sp.start_s) / max(sp.duration_s, 1e-6)
        is_li = sp.chemistry == "LIB_LFP"
        mix_slot = OT2_SLOT_XY_MM["li_mix_plate" if is_li else "na_mix_plate"]

        if sp.task.startswith("formulate:"):
            # Cycle visibly through: tips -> salt stock -> mix -> solvent stock -> mix
            waypoints = [
                OT2_SLOT_XY_MM["li_tips" if is_li else "na_tips"],
                OT2_SLOT_XY_MM["li_stocks" if is_li else "na_stocks"],
                mix_slot,
                OT2_SLOT_XY_MM["solvents"],
                mix_slot,
                OT2_SLOT_XY_MM["additives"],
                mix_slot,
            ]
            seg_f = u * (len(waypoints) - 1)
            seg_i = min(int(seg_f), len(waypoints) - 2)
            local_u = seg_f - seg_i
            p0, p1 = waypoints[seg_i], waypoints[seg_i + 1]
            # Travel across XY in first 65%, plunge Z to aspirate/dispense in last 35%
            if local_u < 0.65:
                xy = _lerp_tuple(p0, p1, local_u / 0.65)
                z_mm = 0.0
            else:
                xy = p1
                plunge_u = (local_u - 0.65) / 0.35
                # Stop at the cap or mixing well rather than penetrating the rack.
                slot_height = 30 if p1 == mix_slot else 63
                lh = self.layout.liquid_handler
                travel = lh.size_mm[2] - OT2_GANTRY_OFFSET - OT2_TIP_DROP - lh.deck_z_mm - slot_height
                z_mm = -travel * math.sin(math.pi * plunge_u)
            return (xy[0], xy[1], z_mm, sp.task)

        if sp.task.startswith("dose_"):
            lh = self.layout.liquid_handler
            nx, ny, nz = self.layout.stations["ot2_dosing_nest"].position_mm
            bx, by, bz = lh.origin_mm
            nest_xy = nx - bx - OT2_ZERO[0], ny - by - OT2_ZERO[1]
            # Leave 5 mm for the open case and dispensing clearance.
            travel = bz + lh.size_mm[2] - OT2_GANTRY_OFFSET - OT2_TIP_DROP - nz - 5
            if u < 0.25:
                xy = _lerp_tuple(mix_slot, nest_xy, u / 0.25)
                z_mm = 0.0
            elif u < 0.75:
                xy = nest_xy
                z_mm = -travel * math.sin(math.pi * ((u - 0.25) / 0.50))
            else:
                xy = _lerp_tuple(nest_xy, mix_slot, (u - 0.75) / 0.25)
                z_mm = 0.0
            return (xy[0], xy[1], z_mm, sp.task)

        return (mix_slot[0], mix_slot[1], 0.0, sp.task)

    def apply_time(self, t_s: float) -> FrameHUD:
        """Update MuJoCo data.qpos for simulation timestamp t_s, call mj_forward, and return HUD."""
        # 1. Opentrons OT-2
        ot2_sp, _ = self._find_span("ot2", t_s)
        ox, oy, oz, ot2_lbl = self._eval_ot2(ot2_sp, t_s)
        self._set_joint("ot2_x", ox * MM_TO_M)
        self._set_joint("ot2_y", oy * MM_TO_M)
        self._set_joint("ot2_z", oz * MM_TO_M)

        # 2. Dobot #1 (Stacker Arm)
        arm1_sp, arm1_prev = self._find_span("stacker_arm", t_s)
        arm1_carrying = False
        if arm1_sp is not None:
            q1, arm1_carrying = self._eval_arm_span("stacker_arm", arm1_sp, t_s)
            arm1_lbl = arm1_sp.task
        else:
            q1 = self._standby_pose("stacker_arm", arm1_prev, t_s)
            arm1_lbl = "Standby"
        self._set_arm_deg("stacker_arm", q1)

        # 3. Dobot #2 (Crimper Arm)
        arm2_sp, arm2_prev = self._find_span("crimper_arm", t_s)
        arm2_carrying = False
        if arm2_sp is not None:
            q2, arm2_carrying = self._eval_arm_span("crimper_arm", arm2_sp, t_s)
            arm2_lbl = arm2_sp.task
        else:
            q2 = self._standby_pose("crimper_arm", arm2_prev, t_s)
            arm2_lbl = "Standby"
        self._set_arm_deg("crimper_arm", q2)

        # 4. MTI MSK-160E Crimper Ram Stroke
        crimp_sp, _ = self._find_span("crimper", t_s)
        if crimp_sp is not None:
            u = (t_s - crimp_sp.start_s) / max(crimp_sp.duration_s, 1e-6)
            stroke = RAM_CLEARANCE - PISTON_HEIGHT - TRANSFER_CELL_HEIGHT
            ram_mm = -stroke * _smoothstep(min(u, 1 - u) / 0.25)
            crimp_lbl = crimp_sp.task
        else:
            ram_mm = 0.0
            crimp_lbl = "Open"
        self._set_joint("crimper_ram_z", ram_mm * MM_TO_M)

        # 5. OCV Pogo-Pin Probe Head
        ocv_sp, _ = self._find_span("ocv_triage", t_s)
        if ocv_sp is not None:
            u = (t_s - ocv_sp.start_s) / max(ocv_sp.duration_s, 1e-6)
            stroke = PROBE_HEIGHT - PROBE_DROP - TRANSFER_CELL_HEIGHT - CONTACT_HEIGHT
            probe_mm = -stroke * math.sin(math.pi * max(0.0, min(1.0, u)))
        else:
            probe_mm = 0.0
        self._set_joint("ocv_probe_z", probe_mm * MM_TO_M)
        # Slide the probe out of the gripper's path between measurements.
        retract = max(0.0, 1.0 + probe_mm / 8.0)
        self._set_joint("ocv_probe_y", 0.025 * retract)

        # Forward kinematics once to read exact live TCP positions for attached coin cells
        mujoco.mj_forward(self.model, self.data)
        arm1_tcp_mm = self.data.site_xpos[self._site_arm1_tcp] * 1000.0
        arm2_tcp_mm = self.data.site_xpos[self._site_arm2_tcp] * 1000.0

        # 6. Dynamic In-Flight Coin Cell #1 (Stacker / OT-2 Pipeline) & Carried Part Disk
        jig_pos = self.layout.stations["assembly_vision_jig"].position_mm
        nest_pos = self.layout.stations["ot2_dosing_nest"].position_mm
        die_pos = self.layout.stations["crimper_die"].position_mm
        ocv_pos = self.layout.stations["ocv_triage_station"].position_mm

        hidden = (100.0, 100.0, -10.0)
        part_pos = cell1_pos = cell2_pos = hidden

        # Remember the last release through idle periods and the approach to the next pick.
        # Both the nozzle and the workpiece meet at the top surface of the disk.
        def released(active, previous):
            if active and t_s >= active.start_s + 0.88 * active.duration_s:
                return active
            return previous

        stack = released(arm1_sp, arm1_prev)
        transfer = released(arm2_sp, arm2_prev)
        if stack and stack.place_station == "ot2_dosing_nest":
            cell1_pos = (*nest_pos[:2], nest_pos[2] + 1.8)
        elif stack and stack.place_station == "assembly_vision_jig":
            already_picked = (transfer and transfer.cell_id == stack.cell_id) or (
                arm2_carrying and arm2_sp.cell_id == stack.cell_id
            )
            if not already_picked:
                cell1_pos = (*jig_pos[:2], jig_pos[2] + 1.8)
        if arm1_carrying:
            if arm1_sp.task.startswith(("place_", "retry_")):
                part_pos = (*arm1_tcp_mm[:2], arm1_tcp_mm[2] - 0.7)
            else:
                cell1_pos = (*arm1_tcp_mm[:2], arm1_tcp_mm[2] - 1.8)

        half_height = TRANSFER_CELL_HEIGHT / 2
        if arm2_carrying:
            cell2_pos = (*arm2_tcp_mm[:2], arm2_tcp_mm[2] + half_height)
        elif transfer and transfer.place_station == "crimper_die":
            cell2_pos = (*die_pos[:2], die_pos[2] + half_height)
        elif transfer and transfer.place_station == "ocv_triage_station":
            cell2_pos = (*ocv_pos[:2], ocv_pos[2] + half_height + CONTACT_HEIGHT)

        self._set_dyn_body_mm("active_cell_stacker", *cell1_pos)
        self._set_dyn_body_mm("active_cell_crimper", *cell2_pos)
        self._set_dyn_body_mm("arm1_carried_part", *part_pos)

        # 7. Progressive Output Carrier Population (shows finished CR2032 cells accumulating live)
        completed = bisect.bisect_right(self._output_done_times, t_s)
        for i in range(CARRIER_SLOTS):
            z_off = 0.0 if i < completed else -15.0
            self._set_joint(f"output_cell_{i}_z", z_off * MM_TO_M)

        mujoco.mj_forward(self.model, self.data)

        # Determine active chemistry for HUD
        chem = ""
        for sp in (arm1_sp, ot2_sp, arm2_sp, crimp_sp, arm1_prev, arm2_prev):
            if sp is not None and sp.chemistry:
                chem = sp.chemistry
                break

        return FrameHUD(
            sim_time_s=t_s,
            total_time_s=self.wf.total_sim_time_s,
            chemistry=chem or "STANDBY",
            ot2_status=ot2_lbl,
            arm1_status=arm1_lbl,
            arm2_status=arm2_lbl,
            crimper_status=crimp_lbl,
            cells_completed=completed,
            cells_total=self.wf.cells_passed_ocv,
        )


def _overlay_hud_banner(img: Image.Image, hud: FrameHUD, layout_name: str, speed_x: float) -> Image.Image:
    """Stamp a clean engineering telemetry HUD bar onto the top of an exported frame."""
    w, h = img.size
    banner_h = 54
    canvas = Image.new("RGB", (w, h + banner_h), (18, 24, 34))
    canvas.paste(img, (0, banner_h))
    draw = ImageDraw.Draw(canvas)

    # Chemistry badge color
    if "LIB" in hud.chemistry:
        badge_col = (37, 99, 235)
    elif "SMB" in hud.chemistry:
        badge_col = (234, 88, 12)
    else:
        badge_col = (71, 85, 105)

    draw.rectangle([10, 8, 148, 44], fill=badge_col)
    draw.text((20, 20), hud.chemistry[:14], fill=(255, 255, 255))

    mm, ss = divmod(int(hud.sim_time_s), 60)
    t_mm, t_ss = divmod(int(hud.total_time_s), 60)
    line1 = (
        f"ODACell v2 Twin ({layout_name})  |  Sim Time: {mm:02d}:{ss:02d} / {t_mm:02d}:{t_ss:02d} "
        f"({speed_x:.1f}x)  |  Finished Cells: {hud.cells_completed}/{hud.cells_total}"
    )
    line2 = (
        f"OT-2: {hud.ot2_status[:24]}   |   Dobot #1: {hud.arm1_status[:26]}   |   "
        f"Dobot #2: {hud.arm2_status[:24]}   |   Crimper: {hud.crimper_status[:18]}"
    )
    draw.text((164, 10), line1, fill=(241, 245, 249))
    draw.text((164, 30), line2, fill=(148, 163, 184))
    return canvas


def prepare_animator(
    layout_path: str | Path,
    campaign_path: str | Path,
    seed: int = 42,
) -> WorkflowAnimator:
    """Run coupled Layer 3 validation + Layer 1 SimPy workflow and build a WorkflowAnimator."""
    layout = LayoutConfig.from_yaml(layout_path)
    layout_val = validate_layout_and_kinematics(layout)
    wf = run_workflow_simulation(
        layout=layout,
        campaign_path=campaign_path,
        kinematic_transit_s=layout_val.kinematic_transit_s,
        seed=seed,
    )
    return WorkflowAnimator(layout, wf)


def run_live_animation(
    animator: WorkflowAnimator,
    speed_x: float = 5.0,
    start_s: float = 0.0,
    duration_s: float | None = None,
    loop: bool = False,
) -> None:
    """Launch interactive 60 FPS MuJoCo 3D viewer playing back the coupled SimPy workflow."""
    end_s = (
        min(animator.wf.total_sim_time_s, start_s + duration_s)
        if duration_s is not None
        else animator.wf.total_sim_time_s
    )
    print(
        f"Launching live 3D animation for '{animator.wf.campaign_name}' "
        f"({start_s:.0f}s -> {end_s:.0f}s at {speed_x:.1f}x speed)..."
    )
    try:
        viewer_ctx = mujoco.viewer.launch_passive(animator.model, animator.data)
    except RuntimeError as exc:
        if sys.platform == "darwin" and "mjpython" in str(exc).lower():
            print(
                "\n[macOS MuJoCo Note] Live interactive playback requires `mjpython` on macOS.\n"
                "Run this exact command instead:\n"
                f"  .venv/bin/mjpython -m odacell_twin animate --speed {speed_x}\n",
                file=sys.stderr,
            )
            raise SystemExit(1) from exc
        raise

    last_printed = ""
    with viewer_ctx as viewer:
        # Frame camera cleanly on the glovebox
        viewer.cam.lookat[:] = [
            animator.layout.glovebox.width_mm * 0.5 * MM_TO_M,
            animator.layout.glovebox.depth_mm * 0.48 * MM_TO_M,
            0.22,
        ]
        viewer.cam.distance = 2.65
        viewer.cam.elevation = -26.0
        viewer.cam.azimuth = 112.0

        t_sim = start_s
        wall_prev = time.perf_counter()

        while viewer.is_running():
            now = time.perf_counter()
            dt_wall = min(now - wall_prev, 0.1)
            wall_prev = now
            t_sim += dt_wall * speed_x

            if t_sim > end_s:
                if loop:
                    t_sim = start_s
                else:
                    hud = animator.apply_time(end_s)
                    viewer.sync()
                    print(
                        f"\nAnimation complete: {hud.cells_completed} finished cells in "
                        f"{end_s / 60.0:.1f} sim min. Close viewer window to exit."
                    )
                    while viewer.is_running():
                        viewer.sync()
                        time.sleep(0.05)
                    break

            hud = animator.apply_time(t_sim)
            viewer.sync()

            status_sig = f"{hud.ot2_status}|{hud.arm1_status}|{hud.arm2_status}|{hud.crimper_status}"
            if status_sig != last_printed:
                mm, ss = divmod(int(t_sim), 60)
                print(
                    f"[{mm:02d}:{ss:02d}] ({hud.chemistry}) "
                    f"OT-2={hud.ot2_status} | Arm1={hud.arm1_status} | "
                    f"Arm2={hud.arm2_status} | Crimper={hud.crimper_status} | "
                    f"Done={hud.cells_completed}"
                )
                last_printed = status_sig

            time.sleep(1.0 / 60.0)


def export_animation(
    animator: WorkflowAnimator,
    output_path: str | Path,
    speed_x: float = 12.0,
    fps: int = 12,
    start_s: float = 0.0,
    duration_s: float = 180.0,
    camera: str = "iso_overview",
    width: int = 960,
    height: int = 560,
    backend: str = "auto",
) -> str:
    """Export an animated GIF (or MP4 when ffmpeg is available) with a live HUD banner."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    end_s = min(animator.wf.total_sim_time_s, start_s + duration_s)
    sim_span = max(1.0, end_s - start_s)
    video_len_s = sim_span / max(speed_x, 0.1)
    n_frames = max(2, int(round(video_len_s * fps)))
    timestamps = np.linspace(start_s, end_s, n_frames)

    huds = {}

    def update(index):
        huds[index] = animator.apply_time(float(timestamps[index]))

    frames = render_frames(animator.model, animator.data, [camera] * n_frames, width, height, backend, update)
    for index, frame in enumerate(frames):
        frames[index] = _overlay_hud_banner(frame, huds[index], animator.layout.name, speed_x)

    suffix = out.suffix.lower()
    if suffix == ".mp4" and shutil.which("ffmpeg"):
        tmp_dir = out.parent / f"._{out.stem}_frames"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        try:
            for idx, fr in enumerate(frames):
                fr.save(tmp_dir / f"frame_{idx:05d}.png")
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-framerate",
                    str(fps),
                    "-i",
                    str(tmp_dir / "frame_%05d.png"),
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    str(out),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)
        return str(out)

    # Default / fallback: Animated GIF via Pillow (zero external binary dependencies)
    gif_path = out if suffix == ".gif" else out.with_suffix(".gif")
    duration_ms = max(20, int(round(1000.0 / max(fps, 1))))
    frames[0].save(
        gif_path,
        save_all=True,
        append_images=frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )
    return str(gif_path)
