"""Hardware Abstraction Layer (HAL) for ODACell v2-class robotic platform.

Provides clean device interfaces so the exact same orchestration workflow can drive
either the SimPy/MuJoCo digital twin or real physical instruments (Opentrons OT-2,
Dobot MG400 arms, MTI MSK-160E crimper, OpenCV camera, OCV meter).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

import simpy

from odacell_twin.models import LayoutConfig


@dataclass
class ActivitySpan:
    """Single logged execution interval for Gantt/utilization analysis and 3D animation."""

    resource: str
    task: str
    cell_id: str | None
    start_s: float
    end_s: float
    chemistry: str = ""
    from_pose: str | None = None
    pick_station: str | None = None
    place_station: str | None = None

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s


class RobotArmDriver(Protocol):
    def move_between(
        self, src_station: str, dst_station: str, cell_id: str | None, task: str
    ) -> simpy.events.Process: ...


class SimulatedDeviceClock:
    """Records utilization spans and computes realistic motion timings."""

    def __init__(
        self,
        env: simpy.Environment,
        layout: LayoutConfig,
        kinematic_transit_s: dict[tuple[str, str, str], float] | None = None,
    ) -> None:
        self.env = env
        self.layout = layout
        # Optional map of (robot_name, src_station, dst_station) -> exact MuJoCo/IK transit seconds
        self.kinematic_transit_s = kinematic_transit_s or {}
        self.spans: list[ActivitySpan] = []

        # SimPy exclusive hardware resources
        self.ot2 = simpy.Resource(env, capacity=1)
        self.stacker_arm = simpy.Resource(env, capacity=1)
        self.crimper_arm = simpy.Resource(env, capacity=1)
        self.crimper = simpy.Resource(env, capacity=1)
        self.dosing_nest = simpy.Resource(env, capacity=1)
        self.assembly_jig = simpy.Resource(env, capacity=1)
        self.ocv_station = simpy.Resource(env, capacity=1)

        # Current station pose tracking per robot
        self.robot_pose: dict[str, str] = {
            "stacker_arm": "assembly_vision_jig",
            "crimper_arm": "output_tray_finished",
        }

    def estimate_arm_transit_s(
        self, robot_name: str, src_station: str, dst_station: str
    ) -> float:
        """Return kinematic transit time (s) from Layer 3 if available, else analytical fallback."""
        if src_station == dst_station:
            return 0.4
        key = (robot_name, src_station, dst_station)
        if key in self.kinematic_transit_s:
            return self.kinematic_transit_s[key]
        rev_key = (robot_name, dst_station, src_station)
        if rev_key in self.kinematic_transit_s:
            return self.kinematic_transit_s[rev_key]

        # Analytical fallback: angular sweep + Z-lift/descend based on layout coordinates
        base = self.layout.robots[robot_name].base_center_mm
        p1 = self.layout.stations[src_station].position_mm
        p2 = self.layout.stations[dst_station].position_mm
        a1 = math.atan2(p1[1] - base[1], p1[0] - base[0])
        a2 = math.atan2(p2[1] - base[1], p2[0] - base[0])
        d_theta_deg = abs(math.degrees((a2 - a1 + math.pi) % (2 * math.pi) - math.pi))
        speed = self.layout.robots[robot_name].max_joint_speed_deg_s
        # Trapezoidal accel/decel overhead + Z-safe-retract overhead
        return max(0.85, (d_theta_deg / max(speed, 30.0)) * 1.45 + 0.75)

    def log_span(
        self,
        resource: str,
        task: str,
        start_s: float,
        end_s: float,
        cell_id: str | None = None,
        chemistry: str = "",
        from_pose: str | None = None,
        pick_station: str | None = None,
        place_station: str | None = None,
    ) -> None:
        self.spans.append(
            ActivitySpan(
                resource=resource,
                task=task,
                cell_id=cell_id,
                start_s=start_s,
                end_s=end_s,
                chemistry=chemistry,
                from_pose=from_pose,
                pick_station=pick_station,
                place_station=place_station,
            )
        )

    def arm_pick_and_place(
        self,
        robot_name: str,
        pick_station: str,
        place_station: str,
        pick_dwell_s: float,
        place_dwell_s: float,
        cell_id: str | None,
        task: str,
        chemistry: str = "",
    ):
        """SimPy generator executing approach -> pick -> transit -> place."""
        t0 = self.env.now
        cur = self.robot_pose[robot_name]
        t_to_pick = self.estimate_arm_transit_s(robot_name, cur, pick_station)
        t_to_place = self.estimate_arm_transit_s(robot_name, pick_station, place_station)
        total = t_to_pick + pick_dwell_s + t_to_place + place_dwell_s
        yield self.env.timeout(total)
        self.robot_pose[robot_name] = place_station
        self.log_span(
            robot_name,
            task,
            t0,
            self.env.now,
            cell_id=cell_id,
            chemistry=chemistry,
            from_pose=cur,
            pick_station=pick_station,
            place_station=place_station,
        )

    def ot2_formulate_batch(
        self,
        pipette_transfers: int,
        tips_used: int,
        viscosity_cP: float,
        formulation_name: str,
        chemistry: str,
    ):
        """SimPy generator for Opentrons OT-2 preparing a mixed electrolyte vial."""
        lh = self.layout.liquid_handler
        t0 = self.env.now
        # Viscous electrolytes (high-salt Na/Li stocks) require slower aspiration & blow-out pause
        visc_factor = 1.0 + max(0.0, (viscosity_cP - 3.0) * 0.08)
        tip_time = tips_used * lh.tip_pickup_drop_s
        transfer_time = pipette_transfers * (lh.aspirate_dispense_s * visc_factor + 1.6)
        mix_time = lh.mixing_cycles * 1.4 * visc_factor
        total = tip_time + transfer_time + mix_time
        yield self.env.timeout(total)
        self.log_span(
            "ot2",
            f"formulate:{formulation_name}",
            t0,
            self.env.now,
            cell_id=formulation_name,
            chemistry=chemistry,
        )

    def ot2_dispense_dose(
        self,
        dose_ul: float,
        viscosity_cP: float,
        cell_id: str,
        dose_index: int,
        chemistry: str,
    ):
        """SimPy generator for OT-2 dispensing a single split-dose into the coin cell on Slot 3."""
        lh = self.layout.liquid_handler
        t0 = self.env.now
        visc_factor = 1.0 + max(0.0, (viscosity_cP - 3.0) * 0.07)
        # Travel from mixing plate to Slot 3 dosing nest, aspirate, dispense, retract
        total = (lh.aspirate_dispense_s * visc_factor) + 2.4 + (dose_ul / 120.0) * visc_factor
        yield self.env.timeout(total)
        self.log_span(
            "ot2",
            f"dose_{dose_index}:{cell_id}",
            t0,
            self.env.now,
            cell_id=cell_id,
            chemistry=chemistry,
        )

    def vision_inspect(self, cell_id: str, stage: str, chemistry: str):
        t0 = self.env.now
        yield self.env.timeout(self.layout.vision_camera.inspection_time_s)
        self.log_span(
            "vision_qc",
            f"inspect_{stage}",
            t0,
            self.env.now,
            cell_id=cell_id,
            chemistry=chemistry,
        )

    def run_crimper(self, cell_id: str, chemistry: str):
        t0 = self.env.now
        yield self.env.timeout(self.layout.crimper.crimp_cycle_s)
        self.log_span(
            "crimper",
            f"crimp:{cell_id}",
            t0,
            self.env.now,
            cell_id=cell_id,
            chemistry=chemistry,
        )

    def run_ocv_triage(self, cell_id: str, chemistry: str):
        """Pogo-pin OCV + 1 kHz ACIR measurement (catches shorts/dry cells pre-cycler)."""
        t0 = self.env.now
        yield self.env.timeout(4.5)
        self.log_span(
            "ocv_triage",
            f"ocv:{cell_id}",
            t0,
            self.env.now,
            cell_id=cell_id,
            chemistry=chemistry,
        )
