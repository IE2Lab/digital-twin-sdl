"""Pydantic schemas for hardware layouts, electrolyte formulations, and simulation KPIs."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, model_validator


class GloveboxConfig(BaseModel):
    atmosphere: Literal["Ar", "N2"] = "Ar"
    o2_ppm_max: float = 0.5
    h2o_ppm_max: float = 0.5
    width_mm: float = Field(gt=0)
    depth_mm: float = Field(gt=0)
    height_mm: float = Field(gt=0)
    wall_clearance_mm: float = 25.0
    antechamber_side: Literal["left", "right"] = "right"
    antechamber_purge_min: float = 25.0


class LiquidHandlerConfig(BaseModel):
    model: str = "Opentrons_OT2"
    origin_mm: tuple[float, float, float]
    size_mm: tuple[float, float, float]
    right_panel_removed: bool = True
    deck_z_mm: float = 120.0
    pipette_single_ul_range: tuple[float, float] = (20.0, 300.0)
    pipette_speed_mm_s: float = 180.0
    aspirate_dispense_s: float = 2.2
    tip_pickup_drop_s: float = 3.5
    mixing_cycles: int = 5
    tips_per_rack: int = 96
    li_tip_racks: int = 2
    na_tip_racks: int = 2
    mixing_wells_li: int = 24
    mixing_wells_na: int = 24


class RobotArmConfig(BaseModel):
    model: str = "Dobot_MG400"
    role: str
    base_center_mm: tuple[float, float, float]
    base_yaw_deg: float = 0.0
    riser_height_mm: float = 60.0
    base_footprint_mm: tuple[float, float] = (190.0, 190.0)
    end_effector: str
    end_effector_length_mm: float = 85.0
    min_reach_mm: float = 135.0
    max_reach_mm: float = 435.0
    max_joint_speed_deg_s: float = 180.0
    home_joints_deg: tuple[float, float, float, float] = (0.0, 15.0, 20.0, 0.0)


class CrimperConfig(BaseModel):
    model: str = "MTI_MSK_160E"
    base_center_mm: tuple[float, float, float]
    size_mm: tuple[float, float, float]
    die_position_mm: tuple[float, float, float]
    crimp_cycle_s: float = 18.0
    die_cleaning_s: float = 45.0


class VisionCameraConfig(BaseModel):
    model: str = "OpenCV_Overhead_5MP"
    position_mm: tuple[float, float, float]
    target_mm: tuple[float, float, float]
    inspection_time_s: float = 1.8


class StationConfig(BaseModel):
    position_mm: tuple[float, float, float]
    size_mm: tuple[float, float, float]
    assigned_robot: Literal["stacker_arm", "crimper_arm", "shared"]
    approach_offset_z_mm: float = 50.0
    approach_offset_xyz_mm: tuple[float, float, float] | None = None
    station_type: str
    capacity: int = 1

    def approach_position_mm(self) -> tuple[float, float, float]:
        x, y, z = self.position_mm
        if self.approach_offset_xyz_mm is not None:
            dx, dy, dz = self.approach_offset_xyz_mm
            return (x + dx, y + dy, z + dz)
        return (x, y, z + self.approach_offset_z_mm)


class LayoutConfig(BaseModel):
    name: str
    description: str = ""
    glovebox: GloveboxConfig
    liquid_handler: LiquidHandlerConfig
    robots: dict[str, RobotArmConfig]
    crimper: CrimperConfig
    vision_camera: VisionCameraConfig
    stations: dict[str, StationConfig]

    @classmethod
    def from_yaml(cls, path: str | Path) -> "LayoutConfig":
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        return cls.model_validate(raw)


class CellArchitecture(BaseModel):
    format: str = "CR2032"
    cathode: str
    anode: str
    separator: str
    electrolyte_volume_ul: float = Field(gt=0)
    split_dose_ratio: tuple[float, float] = (0.5, 0.5)
    replicates_per_formulation: int = Field(default=2, ge=1)

    @model_validator(mode="after")
    def _check_split_ratio(self) -> "CellArchitecture":
        total = sum(self.split_dose_ratio)
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"split_dose_ratio must sum to 1.0, got {total}")
        return self


class StockSolution(BaseModel):
    id: str
    chemistry: Literal["Li", "Na", "neutral"]
    salt: str | None = None
    salt_molarity_M: float = Field(default=0.0, ge=0.0)
    solvent_fractions: dict[str, float]
    viscosity_cP: float = Field(gt=0)
    volatility_ul_per_hr: float = Field(ge=0)
    initial_volume_ul: float = Field(gt=0)
    dead_volume_ul: float = Field(ge=0)

    @model_validator(mode="after")
    def _check_solvent_fractions(self) -> "StockSolution":
        total = sum(self.solvent_fractions.values())
        if abs(total - 1.0) > 1e-3:
            raise ValueError(
                f"Stock '{self.id}' solvent_fractions must sum to 1.0, got {total:.4f}"
            )
        return self


class TargetFormulation(BaseModel):
    name: str
    salt_M: dict[str, float]
    solvent_ratios: dict[str, float]


class FormulationGrid(BaseModel):
    batch_mix_volume_ul: float = Field(gt=0)
    targets: list[TargetFormulation]


class CampaignConfig(BaseModel):
    name: str
    chemistry_family: Literal["LIB_LFP", "SMB_NA_METAL", "DUAL_MIXED"]
    description: str = ""
    cell_architecture: CellArchitecture | None = None
    stock_solutions: list[StockSolution] = Field(default_factory=list)
    formulation_grid: FormulationGrid | None = None
    sub_campaigns: list[dict[str, Any]] = Field(default_factory=list)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "CampaignConfig":
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        return cls.model_validate(raw)


class MixRecipe(BaseModel):
    target_name: str
    chemistry_family: str
    feasible: bool
    reason: str = ""
    batch_volume_ul: float
    stock_volumes_ul: dict[str, float] = Field(default_factory=dict)
    achieved_salt_M: dict[str, float] = Field(default_factory=dict)
    achieved_solvent_ratios: dict[str, float] = Field(default_factory=dict)
    max_salt_error_M: float = 0.0
    max_solvent_error: float = 0.0
    estimated_viscosity_cP: float = 1.0
    estimated_evaporation_ul_per_hr: float = 0.0
    pipette_transfers: int = 0
    tips_required: int = 0
    warnings: list[str] = Field(default_factory=list)
