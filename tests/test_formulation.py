"""Unit tests for liquid-stock electrolyte formulation solver and Li/Na segregation."""

from pathlib import Path

from odacell_twin.formulation import expand_campaign, solve_formulation_recipe
from odacell_twin.models import StockSolution, TargetFormulation

CONFIGS = Path(__file__).resolve().parent.parent / "configs"


def test_lfp_campaign_feasibility_and_infeasible_detection():
    _, batches = expand_campaign(CONFIGS / "campaign_lfp_lib.yaml")
    assert len(batches) == 1
    recipes = {r.target_name: r for r in batches[0].recipes}
    assert recipes["LFP-01"].feasible is True
    assert abs(recipes["LFP-01"].achieved_salt_M["LiPF6"] - 1.0) < 0.01
    assert recipes["LFP-10"].feasible is True  # dual-salt LiPF6 + LiFSI
    # 2.8 M LiPF6 exceeds the 2.5 M stock ceiling -> must be flagged infeasible!
    assert recipes["LFP-18-INFEASIBLE"].feasible is False
    assert "infeasible" in recipes["LFP-18-INFEASIBLE"].reason.lower()


def test_smb_campaign_feasibility_and_volatility_warnings():
    _, batches = expand_campaign(CONFIGS / "campaign_smb_na.yaml")
    recipes = {r.target_name: r for r in batches[0].recipes}
    assert recipes["NA-01"].feasible is True
    assert recipes["NA-05"].feasible is True
    # Pure DME / NaFSI in DME has high glovebox volatility -> warning emitted
    assert recipes["NA-05"].estimated_evaporation_ul_per_hr > 25.0
    assert any("volatility" in w.lower() for w in recipes["NA-05"].warnings)
    # 1.8 M NaPF6 in 40% Diglyme / 60% DME impossible from 2.0 M NaPF6 in 100% Diglyme!
    assert recipes["NA-17-INFEASIBLE"].feasible is False


def test_strict_li_na_stock_segregation():
    na_only_stock = StockSolution(
        id="NaPF6_2M_Diglyme",
        chemistry="Na",
        salt="NaPF6",
        salt_molarity_M=2.0,
        solvent_fractions={"Diglyme": 1.0},
        viscosity_cP=12.0,
        volatility_ul_per_hr=6.0,
        initial_volume_ul=20000.0,
        dead_volume_ul=1500.0,
    )
    li_target = TargetFormulation(
        name="LI-TEST", salt_M={"LiPF6": 1.0}, solvent_ratios={"Diglyme": 1.0}
    )
    recipe = solve_formulation_recipe(
        target=li_target,
        stocks=[na_only_stock],
        chemistry_family="LIB_LFP",
        batch_volume_ul=600.0,
    )
    assert recipe.feasible is False
    assert "No compatible stocks" in recipe.reason
