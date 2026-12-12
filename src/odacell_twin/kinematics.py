"""Exact 4-DOF analytical kinematics and trajectory planning for the Dobot MG400.

Matches the Dobot MG400 parallelogram linkage specifications:
- Horizontal reach envelope: ~135 mm to 440 mm
- L0_r = 43.5 mm (shoulder radial offset)
- L1   = 175.0 mm (rear upper arm)
- L2   = 175.0 mm (forearm)
- Lf_r = 46.5 mm (wrist flange radial offset -> 43.5 + 175 + 175 + 46.5 = 440.0 mm)
- Joint limits:
    J1: [-160, +160] deg (relative to base_yaw_deg)
    J2: [-25, +85] deg   (from vertical +Z toward +R)
    J3: [-25, +105] deg  (absolute forearm pitch below horizontal +R)
    J4: [-360, +360] deg (tool yaw)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from odacell_twin.models import RobotArmConfig

# Dobot MG400 geometric constants (mm)
MG400_Z_SHOULDER_MM = 110.0
MG400_L0_R_MM = 43.5
MG400_L1_MM = 175.0
MG400_L2_MM = 175.0
MG400_L_FLANGE_R_MM = 46.5

# Official joint limits (degrees)
MG400_J1_LIMITS_DEG = (-160.0, 160.0)
MG400_J2_LIMITS_DEG = (-25.0, 85.0)
MG400_J3_LIMITS_DEG = (-25.0, 105.0)
MG400_J4_LIMITS_DEG = (-360.0, 360.0)


@dataclass
class IKResult:
    reachable: bool
    joints_deg: tuple[float, float, float, float] | None
    mujoco_qpos_rad: tuple[float, float, float, float, float] | None
    radial_dist_mm: float
    reason: str = "OK"


def _wrap_deg(angle_deg: float) -> float:
    return ((angle_deg + 180.0) % 360.0) - 180.0


def dobots_to_mujoco_qpos(
    j1_deg: float, j2_deg: float, j3_abs_deg: float, j4_deg: float = 0.0
) -> tuple[float, float, float, float, float]:
    """Convert Dobot MG400 (j1, j2, j3_abs, j4) in deg to MuJoCo serial qpos in rad.

    MuJoCo serial joint order per arm:
      [j1, j2, j3_serial (= j3_abs - j2), wrist_level (= -j3_abs), j4]
    """
    j1 = math.radians(j1_deg)
    j2 = math.radians(j2_deg)
    j3_abs = math.radians(j3_abs_deg)
    j3_serial = j3_abs - j2
    wrist_level = -j3_abs
    j4 = math.radians(j4_deg)
    return (j1, j2, j3_serial, wrist_level, j4)


def mg400_fk_mm(
    arm: RobotArmConfig,
    j1_deg: float,
    j2_deg: float,
    j3_abs_deg: float,
) -> tuple[float, float, float]:
    """Forward kinematics: returns end-effector tip (x, y, z) in world mm."""
    j2 = math.radians(j2_deg)
    j3 = math.radians(j3_abs_deg)
    world_yaw = math.radians(arm.base_yaw_deg + j1_deg)

    r = (
        MG400_L0_R_MM
        + MG400_L1_MM * math.sin(j2)
        + MG400_L2_MM * math.cos(j3)
        + MG400_L_FLANGE_R_MM
    )
    z = (
        arm.base_center_mm[2]
        + arm.riser_height_mm
        + MG400_Z_SHOULDER_MM
        + MG400_L1_MM * math.cos(j2)
        - MG400_L2_MM * math.sin(j3)
        - arm.end_effector_length_mm
    )
    x = arm.base_center_mm[0] + r * math.cos(world_yaw)
    y = arm.base_center_mm[1] + r * math.sin(world_yaw)
    return (x, y, z)


def mg400_ik_mm(
    arm: RobotArmConfig,
    target_mm: tuple[float, float, float],
    tool_yaw_deg: float = 0.0,
) -> IKResult:
    """Analytical elbow-up Inverse Kinematics for Dobot MG400 in world mm."""
    tx, ty, tz = target_mm
    bx, by, bz = arm.base_center_mm
    dx = tx - bx
    dy = ty - by
    r_target = math.hypot(dx, dy)

    if r_target < arm.min_reach_mm:
        return IKResult(
            reachable=False,
            joints_deg=None,
            mujoco_qpos_rad=None,
            radial_dist_mm=r_target,
            reason=f"Target inside inner exclusion zone (r={r_target:.1f} mm < {arm.min_reach_mm:.1f} mm)",
        )
    if r_target > arm.max_reach_mm:
        return IKResult(
            reachable=False,
            joints_deg=None,
            mujoco_qpos_rad=None,
            radial_dist_mm=r_target,
            reason=f"Target beyond max horizontal reach (r={r_target:.1f} mm > {arm.max_reach_mm:.1f} mm)",
        )

    world_angle_deg = math.degrees(math.atan2(dy, dx))
    j1_deg = _wrap_deg(world_angle_deg - arm.base_yaw_deg)
    if not (MG400_J1_LIMITS_DEG[0] <= j1_deg <= MG400_J1_LIMITS_DEG[1]):
        return IKResult(
            reachable=False,
            joints_deg=None,
            mujoco_qpos_rad=None,
            radial_dist_mm=r_target,
            reason=f"J1={j1_deg:.1f} deg exceeds limits {MG400_J1_LIMITS_DEG} (rear cable dead-zone)",
        )

    u = r_target - MG400_L0_R_MM - MG400_L_FLANGE_R_MM
    z_origin = bz + arm.riser_height_mm + MG400_Z_SHOULDER_MM - arm.end_effector_length_mm
    v = tz - z_origin

    d = math.hypot(u, v)
    max_link_span = MG400_L1_MM + MG400_L2_MM - 1e-4
    min_link_span = abs(MG400_L1_MM - MG400_L2_MM) + 1e-4
    if d > max_link_span or d < min_link_span:
        return IKResult(
            reachable=False,
            joints_deg=None,
            mujoco_qpos_rad=None,
            radial_dist_mm=r_target,
            reason=f"2-link span d={d:.1f} mm out of range [{min_link_span:.1f}, {max_link_span:.1f}]",
        )

    cos_psi = (d * d + MG400_L1_MM**2 - MG400_L2_MM**2) / (2.0 * MG400_L1_MM * d)
    cos_psi = max(-1.0, min(1.0, cos_psi))
    gamma = math.atan2(v, u)
    psi = math.acos(cos_psi)

    # Elbow-up physical configuration of MG400
    alpha = gamma + psi
    j2_rad = (math.pi / 2.0) - alpha
    j2_deg = math.degrees(j2_rad)

    du2 = u - MG400_L1_MM * math.sin(j2_rad)
    dv2 = v - MG400_L1_MM * math.cos(j2_rad)
    j3_abs_rad = math.atan2(-dv2, du2)
    j3_abs_deg = math.degrees(j3_abs_rad)

    # Check MG400 J2 & J3 mechanical limits
    if not (MG400_J2_LIMITS_DEG[0] <= j2_deg <= MG400_J2_LIMITS_DEG[1]):
        return IKResult(
            reachable=False,
            joints_deg=None,
            mujoco_qpos_rad=None,
            radial_dist_mm=r_target,
            reason=f"J2={j2_deg:.1f} deg exceeds limits {MG400_J2_LIMITS_DEG}",
        )
    if not (MG400_J3_LIMITS_DEG[0] <= j3_abs_deg <= MG400_J3_LIMITS_DEG[1]):
        return IKResult(
            reachable=False,
            joints_deg=None,
            mujoco_qpos_rad=None,
            radial_dist_mm=r_target,
            reason=f"J3={j3_abs_deg:.1f} deg exceeds limits {MG400_J3_LIMITS_DEG}",
        )
    # Mechanical interference check between rear arm and forearm
    elbow_included_deg = 90.0 - j2_deg + j3_abs_deg
    if elbow_included_deg < 22.0 or elbow_included_deg > 165.0:
        return IKResult(
            reachable=False,
            joints_deg=None,
            mujoco_qpos_rad=None,
            radial_dist_mm=r_target,
            reason=f"Elbow angle {elbow_included_deg:.1f} deg violates linkage mechanical stop",
        )

    j4_deg = _wrap_deg(tool_yaw_deg - j1_deg)
    qpos = dobots_to_mujoco_qpos(j1_deg, j2_deg, j3_abs_deg, j4_deg)
    return IKResult(
        reachable=True,
        joints_deg=(round(j1_deg, 3), round(j2_deg, 3), round(j3_abs_deg, 3), round(j4_deg, 3)),
        mujoco_qpos_rad=qpos,
        radial_dist_mm=round(r_target, 2),
        reason="OK",
    )


def compute_trapezoidal_move_time_s(
    q_start_deg: tuple[float, float, float, float],
    q_end_deg: tuple[float, float, float, float],
    max_speed_deg_s: float = 180.0,
    accel_deg_s2: float = 360.0,
) -> float:
    """Compute realistic joint-synchronized trapezoidal-velocity travel time (s)."""
    deltas = [abs(b - a) for a, b in zip(q_start_deg[:3], q_end_deg[:3])]
    max_d = max(deltas, default=0.0)
    if max_d < 1e-3:
        return 0.15
    d_ramp = (max_speed_deg_s**2) / accel_deg_s2
    if max_d >= d_ramp:
        t_move = (max_d / max_speed_deg_s) + (max_speed_deg_s / accel_deg_s2)
    else:
        t_move = 2.0 * math.sqrt(max_d / accel_deg_s2)
    return max(0.2, t_move + 0.12)  # include controller settle latency


def interpolate_joint_waypoints(
    waypoints_deg: list[tuple[float, float, float, float]],
    steps_per_segment: int = 12,
) -> list[tuple[float, float, float, float]]:
    """Linearly interpolate joint-space waypoints for dense MuJoCo collision checking."""
    samples: list[tuple[float, float, float, float]] = []
    for i in range(len(waypoints_deg) - 1):
        q0 = np.asarray(waypoints_deg[i], dtype=float)
        q1 = np.asarray(waypoints_deg[i + 1], dtype=float)
        for alpha in np.linspace(0.0, 1.0, steps_per_segment, endpoint=(i == len(waypoints_deg) - 2)):
            q = q0 + alpha * (q1 - q0)
            samples.append((float(q[0]), float(q[1]), float(q[2]), float(q[3])))
    return samples
