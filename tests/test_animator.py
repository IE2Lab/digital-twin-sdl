"""Tests for live 3D MuJoCo workflow animation engine and GIF export."""

from pathlib import Path

from odacell_twin.animator import export_animation, prepare_animator

CONFIGS = Path(__file__).resolve().parent.parent / "configs"


def test_animator_evaluates_full_pipeline_motion():
    anim = prepare_animator(
        layout_path=CONFIGS / "glovebox_layout.yaml",
        campaign_path=CONFIGS / "campaign_dual_mixed.yaml",
        seed=42,
    )
    # Sample early (OT-2 formulation), mid (stacking + crimping in parallel), and end
    h0 = anim.apply_time(5.0)
    assert "formulate:" in h0.ot2_status

    h_mid = anim.apply_time(145.0)
    assert h_mid.chemistry in ("LIB_LFP", "SMB_NA_METAL")

    h_end = anim.apply_time(anim.wf.total_sim_time_s)
    assert h_end.cells_completed == anim.wf.cells_passed_ocv
    assert h_end.cells_completed > 0


def test_animator_exports_gif(tmp_path: Path):
    anim = prepare_animator(
        layout_path=CONFIGS / "glovebox_layout.yaml",
        campaign_path=CONFIGS / "campaign_lfp_lib.yaml",
        seed=42,
    )
    out = export_animation(
        animator=anim,
        output_path=tmp_path / "test_anim.gif",
        speed_x=30.0,
        fps=4,
        start_s=0.0,
        duration_s=30.0,
        width=480,
        height=300,
    )
    p = Path(out)
    assert p.exists()
    assert p.stat().st_size > 10_000
