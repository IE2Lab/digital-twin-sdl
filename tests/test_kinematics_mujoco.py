"""Unit & integration tests for Dobot MG400 FK/IK and MuJoCo 3D glovebox validation."""

from pathlib import Path

import numpy as np

from odacell_twin.kinematics import mg400_fk_mm, mg400_ik_mm
from odacell_twin.layout_validator import validate_layout_and_kinematics
from odacell_twin.models import LayoutConfig

CONFIGS = Path(__file__).resolve().parent.parent / "configs"


def test_mg400_ik_fk_roundtrip_accuracy():
    layout = LayoutConfig.from_yaml(CONFIGS / "glovebox_layout.yaml")
    arm = layout.robots["stacker_arm"]
    target = layout.stations["ot2_dosing_nest"].position_mm
    ik = mg400_ik_mm(arm, target)
    assert ik.reachable is True
    assert ik.joints_deg is not None
    fk_pos = mg400_fk_mm(arm, ik.joints_deg[0], ik.joints_deg[1], ik.joints_deg[2])
    err = float(np.linalg.norm(np.array(fk_pos) - np.array(target)))
    assert err < 0.05  # < 50 microns analytical precision


def test_primary_2200x900_layout_passes_all_reach_and_collision_checks():
    layout = LayoutConfig.from_yaml(CONFIGS / "glovebox_layout.yaml")
    res = validate_layout_and_kinematics(layout)
    assert res.containment_issues == []
    assert res.footprint_overlaps == []
    assert all(r.target_reachable and r.approach_reachable for r in res.reach_checks)
    assert max(r.tcp_error_mm for r in res.reach_checks) < 1.0
    assert all(t.collision_free for t in res.trajectory_checks)
    assert res.overall_pass is True
    assert len(res.kinematic_transit_s) >= 15


def test_compact_1800x780_layout_flags_physical_violations():
    layout = LayoutConfig.from_yaml(CONFIGS / "glovebox_compact_1800.yaml")
    res = validate_layout_and_kinematics(layout)
    # Compact box should catch containment, overlap, reach, or collision issues
    assert res.overall_pass is False
