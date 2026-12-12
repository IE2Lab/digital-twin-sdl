"""Integration tests for Layer 1 SimPy workflow, throughput, faults, and changeover."""

from pathlib import Path

from odacell_twin.models import LayoutConfig
from odacell_twin.workflow_sim import run_workflow_simulation

CONFIGS = Path(__file__).resolve().parent.parent / "configs"


def test_lfp_workflow_deterministic_no_faults():
    layout = LayoutConfig.from_yaml(CONFIGS / "glovebox_layout.yaml")
    res = run_workflow_simulation(
        layout=layout,
        campaign_path=CONFIGS / "campaign_lfp_lib.yaml",
        seed=42,
        enable_faults=False,
    )
    # 17 feasible formulations x 2 replicates = 34 cells
    assert res.formulations_feasible == 17
    assert res.cells_attempted == 34
    assert res.cells_passed_ocv == 34
    assert res.yield_pct == 100.0
    assert res.throughput_cells_per_hr_net_good > 10.0


def test_dual_mixed_campaign_executes_changeover_and_segregation():
    layout = LayoutConfig.from_yaml(CONFIGS / "glovebox_layout.yaml")
    res = run_workflow_simulation(
        layout=layout,
        campaign_path=CONFIGS / "campaign_dual_mixed.yaml",
        seed=7,
        enable_faults=True,
    )
    assert res.changeover_downtime_s > 0.0
    assert any(sp.resource == "changeover" for sp in res.spans)
    assert res.remaining_consumables["tips_li"] < 192
    assert res.remaining_consumables["tips_na"] < 192
    assert res.cells_passed_ocv > 0
    assert res.bottleneck_resource in res.utilization_pct
