"""Electrolyte liquid-stock formulation feasibility solver and mixing calculator.

Solves exact volumetric mixing recipes from concentrated salt-in-solvent stock solutions,
enforces strict Li/Na segregation, OT-2 minimum pipettable volumes, viscosity estimation,
and glovebox solvent evaporation drift checks.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable

import numpy as np
from scipy.optimize import lsq_linear

from odacell_twin.models import (
    CampaignConfig,
    CellArchitecture,
    MixRecipe,
    StockSolution,
    TargetFormulation,
)


def _chemistry_tag(chemistry_family: str) -> str:
    if chemistry_family == "LIB_LFP":
        return "Li"
    if chemistry_family == "SMB_NA_METAL":
        return "Na"
    raise ValueError(f"Unsupported single-chemistry family: {chemistry_family}")


def solve_formulation_recipe(
    target: TargetFormulation,
    stocks: Iterable[StockSolution],
    chemistry_family: str,
    batch_volume_ul: float,
    min_pipette_ul: float = 20.0,
    max_pipette_ul: float = 300.0,
    salt_tol_M: float = 0.03,
    solvent_tol: float = 0.025,
) -> MixRecipe:
    """Solve stock volumes v_i (uL) to prepare a target electrolyte formulation.

    Linear system over allowed stocks (strictly matching chemistry + neutral):
      1) sum_i v_i = V_batch
      2) sum_i (C_{i,s} * v_i) = C_target_s * V_batch   for every salt s
      3) sum_i (f_{i,k} * v_i) = f_target_k * V_batch   for every solvent k
    subject to v_i >= 0.
    """
    chem_tag = _chemistry_tag(chemistry_family)
    allowed_stocks = [
        s for s in stocks if s.chemistry in (chem_tag, "neutral")
    ]
    if not allowed_stocks:
        return MixRecipe(
            target_name=target.name,
            chemistry_family=chemistry_family,
            feasible=False,
            reason=f"No compatible stocks available for chemistry '{chem_tag}'.",
            batch_volume_ul=batch_volume_ul,
        )

    # Check solvent ratio normalization
    solv_sum = sum(target.solvent_ratios.values())
    if abs(solv_sum - 1.0) > 0.01:
        return MixRecipe(
            target_name=target.name,
            chemistry_family=chemistry_family,
            feasible=False,
            reason=f"Target solvent ratios sum to {solv_sum:.3f} (expected 1.0).",
            batch_volume_ul=batch_volume_ul,
        )

    all_salts = sorted(
        set(target.salt_M.keys())
        | {s.salt for s in allowed_stocks if s.salt is not None}
    )
    all_solvents = sorted(
        set(target.solvent_ratios.keys())
        | {k for s in allowed_stocks for k in s.solvent_fractions.keys()}
    )

    n_stocks = len(allowed_stocks)
    rows: list[list[float]] = []
    rhs: list[float] = []
    weights: list[float] = []

    # Row 0: total volume fraction sum(x_i) = 1.0 (solve in volume fractions x_i = v_i / V_batch)
    rows.append([1.0] * n_stocks)
    rhs.append(1.0)
    weights.append(10.0)

    # Salt molarity equations
    for salt in all_salts:
        row = [
            s.salt_molarity_M if s.salt == salt else 0.0
            for s in allowed_stocks
        ]
        rows.append(row)
        rhs.append(target.salt_M.get(salt, 0.0))
        weights.append(5.0)

    # Solvent fraction equations
    for solv in all_solvents:
        row = [s.solvent_fractions.get(solv, 0.0) for s in allowed_stocks]
        rows.append(row)
        rhs.append(target.solvent_ratios.get(solv, 0.0))
        weights.append(3.0)

    A = np.asarray(rows, dtype=float)
    b = np.asarray(rhs, dtype=float)
    w = np.asarray(weights, dtype=float)

    res = lsq_linear(A * w[:, None], b * w, bounds=(0.0, 1.0))
    x = res.x
    # Zero out tiny numerical noise (< 0.1 uL)
    vols = x * batch_volume_ul
    vols[vols < 0.25] = 0.0
    total_v = float(np.sum(vols))

    if total_v <= 1e-6:
        return MixRecipe(
            target_name=target.name,
            chemistry_family=chemistry_family,
            feasible=False,
            reason="Solver returned zero total volume.",
            batch_volume_ul=batch_volume_ul,
        )

    # Normalize exact total volume
    vols *= batch_volume_ul / total_v
    fracs = vols / batch_volume_ul

    # Compute achieved composition
    achieved_salt: dict[str, float] = {}
    for salt in all_salts:
        val = sum(
            (s.salt_molarity_M if s.salt == salt else 0.0) * float(fracs[i])
            for i, s in enumerate(allowed_stocks)
        )
        if val > 1e-4 or salt in target.salt_M:
            achieved_salt[salt] = round(val, 4)

    achieved_solv: dict[str, float] = {}
    for solv in all_solvents:
        val = sum(
            s.solvent_fractions.get(solv, 0.0) * float(fracs[i])
            for i, s in enumerate(allowed_stocks)
        )
        if val > 1e-4 or solv in target.solvent_ratios:
            achieved_solv[solv] = round(val, 4)

    max_salt_err = max(
        (abs(achieved_salt.get(s, 0.0) - target.salt_M.get(s, 0.0)) for s in all_salts),
        default=0.0,
    )
    max_solv_err = max(
        (
            abs(achieved_solv.get(k, 0.0) - target.solvent_ratios.get(k, 0.0))
            for k in all_solvents
        ),
        default=0.0,
    )

    stock_vols = {
        allowed_stocks[i].id: round(float(vols[i]), 2)
        for i in range(n_stocks)
        if vols[i] > 0.0
    }

    # Check feasibility tolerances
    infeasible_reasons: list[str] = []
    if max_salt_err > salt_tol_M:
        infeasible_reasons.append(
            f"Salt molarity infeasible from liquid stocks (max error {max_salt_err:.3f} M > {salt_tol_M:.3f} M)"
        )
    if max_solv_err > solvent_tol:
        infeasible_reasons.append(
            f"Solvent ratio infeasible from liquid stocks (max error {max_solv_err:.3f} > {solvent_tol:.3f})"
        )

    warnings: list[str] = []
    for sid, v_ul in stock_vols.items():
        if v_ul < min_pipette_ul:
            warnings.append(
                f"Low dispense volume for {sid}: {v_ul:.1f} uL (< {min_pipette_ul:.0f} uL OT-2 P300 floor)"
            )

    # Grunberg-Nissan log-linear viscosity estimate: ln(mu_mix) = sum x_i ln(mu_i)
    ln_mu = sum(
        float(fracs[i]) * math.log(max(allowed_stocks[i].viscosity_cP, 0.1))
        for i in range(n_stocks)
        if fracs[i] > 0
    )
    est_viscosity_cP = round(math.exp(ln_mu), 2)
    est_evap = round(
        sum(
            float(fracs[i]) * allowed_stocks[i].volatility_ul_per_hr
            for i in range(n_stocks)
            if fracs[i] > 0
        ),
        2,
    )
    if est_viscosity_cP > 10.0:
        warnings.append(
            f"High viscosity ({est_viscosity_cP:.1f} cP): requires slow OT-2 aspiration & blow-out"
        )
    if est_evap > 25.0:
        warnings.append(
            f"High volatility ({est_evap:.1f} uL/hr): cap vial or minimize open dwell time"
        )

    # Compute OT-2 pipette transfers & dedicated tips (1 fresh tip per stock aspirated)
    transfers = 0
    for v_ul in stock_vols.values():
        transfers += max(1, math.ceil(v_ul / max_pipette_ul))
    # 1 tip per unique stock drawn + 1 tip for mixing & split-dosing into coin cells
    tips_required = len(stock_vols) + 1

    feasible = len(infeasible_reasons) == 0
    return MixRecipe(
        target_name=target.name,
        chemistry_family=chemistry_family,
        feasible=feasible,
        reason="; ".join(infeasible_reasons) if infeasible_reasons else "OK",
        batch_volume_ul=batch_volume_ul,
        stock_volumes_ul=stock_vols,
        achieved_salt_M=achieved_salt,
        achieved_solvent_ratios=achieved_solv,
        max_salt_error_M=round(max_salt_err, 4),
        max_solvent_error=round(max_solv_err, 4),
        estimated_viscosity_cP=est_viscosity_cP,
        estimated_evaporation_ul_per_hr=est_evap,
        pipette_transfers=transfers,
        tips_required=tips_required,
        warnings=warnings,
    )


class ExpandedSubCampaign:
    """Normalized single-chemistry batch inside a campaign (supports single or dual mixed)."""

    def __init__(
        self,
        name: str,
        chemistry_family: str,
        cell_architecture: CellArchitecture,
        stocks: list[StockSolution],
        recipes: list[MixRecipe],
    ) -> None:
        self.name = name
        self.chemistry_family = chemistry_family
        self.cell_architecture = cell_architecture
        self.stocks = stocks
        self.recipes = recipes


def expand_campaign(
    campaign_path: str | Path,
    min_pipette_ul: float = 20.0,
    max_pipette_ul: float = 300.0,
) -> tuple[CampaignConfig, list[ExpandedSubCampaign]]:
    """Load a campaign YAML (single or DUAL_MIXED) and solve all formulation recipes."""
    path = Path(campaign_path)
    cfg = CampaignConfig.from_yaml(path)

    sub_batches: list[ExpandedSubCampaign] = []

    if cfg.chemistry_family == "DUAL_MIXED":
        for entry in cfg.sub_campaigns:
            sub_path = path.parent / entry["config_file"]
            sub_cfg = CampaignConfig.from_yaml(sub_path)
            assert sub_cfg.formulation_grid is not None
            assert sub_cfg.cell_architecture is not None
            limit = entry.get("max_formulations")
            targets = (
                sub_cfg.formulation_grid.targets[:limit]
                if limit is not None
                else sub_cfg.formulation_grid.targets
            )
            recipes = [
                solve_formulation_recipe(
                    target=t,
                    stocks=sub_cfg.stock_solutions,
                    chemistry_family=sub_cfg.chemistry_family,
                    batch_volume_ul=sub_cfg.formulation_grid.batch_mix_volume_ul,
                    min_pipette_ul=min_pipette_ul,
                    max_pipette_ul=max_pipette_ul,
                )
                for t in targets
            ]
            sub_batches.append(
                ExpandedSubCampaign(
                    name=sub_cfg.name,
                    chemistry_family=sub_cfg.chemistry_family,
                    cell_architecture=sub_cfg.cell_architecture,
                    stocks=sub_cfg.stock_solutions,
                    recipes=recipes,
                )
            )
    else:
        assert cfg.formulation_grid is not None
        assert cfg.cell_architecture is not None
        recipes = [
            solve_formulation_recipe(
                target=t,
                stocks=cfg.stock_solutions,
                chemistry_family=cfg.chemistry_family,
                batch_volume_ul=cfg.formulation_grid.batch_mix_volume_ul,
                min_pipette_ul=min_pipette_ul,
                max_pipette_ul=max_pipette_ul,
            )
            for t in cfg.formulation_grid.targets
        ]
        sub_batches.append(
            ExpandedSubCampaign(
                name=cfg.name,
                chemistry_family=cfg.chemistry_family,
                cell_architecture=cfg.cell_architecture,
                stocks=cfg.stock_solutions,
                recipes=recipes,
            )
        )

    return cfg, sub_batches
