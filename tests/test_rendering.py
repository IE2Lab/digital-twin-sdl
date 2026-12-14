"""Check mounting and optical geometry without a GPU or a Blender installation."""

from itertools import pairwise
from pathlib import Path

import mujoco
import numpy as np
import pytest
from PIL import Image

from odacell_twin.animator import prepare_animator
from odacell_twin.layout_validator import render_layout_views
from odacell_twin.models import LayoutConfig
from odacell_twin.mujoco_scene import compile_mujoco_model

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def assert_connected(model, data, *names):
    for a, b in pairwise(names):
        gap = mujoco.mj_geomDistance(model, data, model.geom(a).id, model.geom(b).id, 0.1, None)
        assert gap <= 1e-6, f"{a} to {b} has a {gap * 1000:.3f} mm gap"


@pytest.mark.parametrize("config", ["glovebox_layout.yaml", "glovebox_compact_1800.yaml"])
def test_supports_through_full_travel(config):
    model, data, _ = compile_mujoco_model(LayoutConfig.from_yaml(CONFIGS / config))
    for u in (0, 0.5, 1):
        for name in ("ot2_x", "ot2_y", "ot2_z", "crimper_ram_z", "ocv_probe_y", "ocv_probe_z"):
            low, high = model.joint(name).range
            data.joint(name).qpos[0] = low + u * (high - low)
        mujoco.mj_forward(model, data)
        assert_connected(
            model,
            data,
            "gb_wall_back",
            "vision_mount",
            "vision_rail",
            "vision_drop",
            "vision_camera_housing",
            "vision_camera_lens",
        )
        assert_connected(
            model,
            data,
            "ot2_top_frame",
            "ot2_y_track_0",
            "ot2_gantry_x_bar",
            "ot2_carriage_block",
            "ot2_z_guide",
            "ot2_p300_pipette",
            "ot2_pipette_tip",
        )
        assert_connected(model, data, "crimper_upper_head", "crimper_ram_shaft", "crimper_upper_piston")
        assert_connected(model, data, "ocv_triage_station_tray", "ocv_column", "ocv_probe_arm", "ocv_probe_pin")
        assert_connected(
            model,
            data,
            "glovebox_floor",
            "reject_bin_post_crimp_pedestal",
            "reject_bin_post_crimp_bottom",
            "reject_bin_post_crimp_tray",
        )
        assert_connected(
            model, data, "glovebox_floor", "gb_port_panel", "gb_antechamber_mount", "gb_antechamber_main"
        )


def test_cpu_renders_all_cameras_and_qc_center_sees_cell(tmp_path):
    layout = LayoutConfig.from_yaml(CONFIGS / "glovebox_layout.yaml")
    images = render_layout_views(layout, tmp_path, 240, 150, backend="cpu")
    assert set(images) == {"iso_overview", "top_down_layout", "handoff_closeup", "vision_qc_cam"}
    for path in images.values():
        with Image.open(path) as image:
            assert image.size == (240, 150)
            assert np.asarray(image).std() > 15
    with Image.open(images["vision_qc_cam"]) as image:
        # The disk is bordered by a white separator. A camera housing or arm across
        # the optical axis would obscure both the ring and the surrounding jig.
        center = np.asarray(image)[75]
        assert center[110].mean() > center[120].mean() + 20
        assert center[130].mean() > center[120].mean() + 20


def test_workpieces_meet_tools_and_supports():
    anim = prepare_animator(CONFIGS / "glovebox_layout.yaml", CONFIGS / "campaign_dual_mixed.yaml")
    m, d = anim.model, anim.data

    def midpoint(task):
        span = next(s for s in anim.wf.spans if s.task.startswith(task))
        anim.apply_time((span.start_s + span.end_s) / 2)

    midpoint("dose_1:")
    nest = anim.layout.stations["ot2_dosing_nest"].position_mm
    bottom = d.geom("ot2_pipette_tip").xpos * 1000
    bottom[2] -= m.geom("ot2_pipette_tip").size[1] * 1000
    np.testing.assert_allclose(bottom, np.array(nest) + [0, 0, 5], atol=0.01)
    assert_connected(m, d, "ot2_dosing_nest_tray", "active_cell_stacker_geom")
    midpoint("from_dose1:")
    assert_connected(m, d, "stacker_arm_suction_cup", "active_cell_stacker_geom")
    midpoint("crimp:")
    assert_connected(m, d, "crimper_upper_piston", "active_cell_crimper_geom", "crimper_die_pocket")
    midpoint("ocv:")
    assert_connected(m, d, "ocv_probe_pin", "active_cell_crimper_geom", "ocv_contact")
    hud = anim.apply_time(anim.wf.total_sim_time_s)
    assert sum(d.joint(f"output_cell_{i}_z").qpos[0] == 0 for i in range(48)) == hud.cells_completed
