"""Layer 1: SimPy Discrete-Event Simulation for ODACell v2 Workflow & Throughput Twin.

Models:
- Parallel pipelined operation of Opentrons OT-2, Dobot MG400 #1 (stacker), Dobot MG400 #2 (crimper/QC),
  and MTI MSK-160E electric crimper inside an Argon glovebox
- Split-dose electrolyte dispensing + vision QC checks + post-crimp OCV triage
- Dual-chemistry (LFP LIB + Sodium Metal) strict Li/Na segregation & changeover protocols
- Chemistry-specific physical failure modes (Na-metal foil stickiness/deformation, separator static cling,
  high-viscosity pipetting inaccuracy, crimp defects, post-crimp OCV shorts)
- Consumable depletion (segregated tips, stock vials + evaporation drift, coin-cell parts, 48-cell output tray)
  and antechamber restock autonomy KPIs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import simpy

from odacell_twin.formulation import ExpandedSubCampaign, expand_campaign
from odacell_twin.hal import ActivitySpan, SimulatedDeviceClock
from odacell_twin.models import LayoutConfig, MixRecipe


@dataclass
class FaultProfile:
    """Realistic hardware/process fault probabilities (calibrated for Ar glovebox coin-cell SDLs)."""

    separator_misalign_prob: float = 0.035      # static cling on Celgard / GF-D separator
    separator_retry_success_prob: float = 0.70  # retry recovery via vision feedback
    graphite_pick_fault_prob: float = 0.008     # rigid LIB anode disk
    na_foil_stick_fault_prob: float = 0.065     # soft/sticky Na metal foil deformation or drop
    na_foil_retry_success_prob: float = 0.60
    high_visc_dose_fault_prob: float = 0.020    # additional bubble/under-dose risk when viscosity > 10 cP
    crimp_ocv_short_prob_lib: float = 0.025     # post-crimp OCV/ACIR short rate (LIB LFP)
    crimp_ocv_short_prob_smb: float = 0.055     # slightly higher short risk for soft Na metal foil


@dataclass
class CellRecord:
    cell_id: str
    formulation_name: str
    chemistry_family: str
    replicate: int
    start_s: float
    end_s: float
    status: str  # "PASSED_OCV", "REJECTED_PRE_CRIMP", "REJECTED_OCV"
    failure_mode: str | None = None
    retries: int = 0
    viscosity_cP: float = 1.0
    evap_drift_pct: float = 0.0

    @property
    def cycle_time_s(self) -> float:
        return self.end_s - self.start_s


@dataclass
class RestockEvent:
    time_s: float
    trigger_consumable: str
    cells_completed_so_far: int
    downtime_s: float


@dataclass
class WorkflowSimulationResult:
    campaign_name: str
    layout_name: str
    seed: int
    total_sim_time_s: float
    active_operating_time_s: float
    restock_downtime_s: float
    changeover_downtime_s: float
    formulations_requested: int
    formulations_feasible: int
    formulations_infeasible: list[dict[str, str]]
    cells_attempted: int
    cells_passed_ocv: int
    cells_rejected_pre_crimp: int
    cells_rejected_ocv: int
    total_retries: int
    yield_pct: float
    throughput_cells_per_hr_gross: float
    throughput_cells_per_hr_net_good: float
    unattended_autonomy_cells: int
    first_restock_trigger: str | None
    restock_events: list[RestockEvent]
    utilization_pct: dict[str, float]
    bottleneck_resource: str
    remaining_consumables: dict[str, float]
    evaporation_loss_ul: dict[str, float]
    cell_records: list[CellRecord] = field(default_factory=list)
    spans: list[ActivitySpan] = field(default_factory=list)
    recipes: list[MixRecipe] = field(default_factory=list)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "campaign_name": self.campaign_name,
            "layout_name": self.layout_name,
            "seed": self.seed,
            "total_sim_time_min": round(self.total_sim_time_s / 60.0, 2),
            "active_operating_time_min": round(self.active_operating_time_s / 60.0, 2),
            "restock_downtime_min": round(self.restock_downtime_s / 60.0, 2),
            "changeover_downtime_min": round(self.changeover_downtime_s / 60.0, 2),
            "formulations_requested": self.formulations_requested,
            "formulations_feasible": self.formulations_feasible,
            "formulations_infeasible": self.formulations_infeasible,
            "cells_attempted": self.cells_attempted,
            "cells_passed_ocv": self.cells_passed_ocv,
            "cells_rejected_pre_crimp": self.cells_rejected_pre_crimp,
            "cells_rejected_ocv": self.cells_rejected_ocv,
            "total_retries": self.total_retries,
            "yield_pct": round(self.yield_pct, 2),
            "throughput_cells_per_hr_gross": round(self.throughput_cells_per_hr_gross, 2),
            "throughput_cells_per_hr_net_good": round(self.throughput_cells_per_hr_net_good, 2),
            "unattended_autonomy_cells": self.unattended_autonomy_cells,
            "first_restock_trigger": self.first_restock_trigger,
            "num_restocks": len(self.restock_events),
            "restock_events": [
                {
                    "time_min": round(r.time_s / 60.0, 2),
                    "trigger": r.trigger_consumable,
                    "cells_completed": r.cells_completed_so_far,
                    "downtime_min": round(r.downtime_s / 60.0, 1),
                }
                for r in self.restock_events
            ],
            "utilization_pct": {k: round(v, 2) for k, v in self.utilization_pct.items()},
            "bottleneck_resource": self.bottleneck_resource,
            "remaining_consumables": {
                k: round(v, 1) for k, v in self.remaining_consumables.items()
            },
            "evaporation_loss_ul": {
                k: round(v, 1) for k, v in self.evaporation_loss_ul.items()
            },
        }


class GloveboxInventory:
    """Tracks deck consumables, segregated tip racks, mixing wells, and stock volumes."""

    def __init__(self, layout: LayoutConfig, batches: list[ExpandedSubCampaign]) -> None:
        self.layout = layout
        lh = layout.liquid_handler
        self.tips_li = lh.li_tip_racks * lh.tips_per_rack
        self.tips_na = lh.na_tip_racks * lh.tips_per_rack
        self.mix_wells_li = lh.mixing_wells_li
        self.mix_wells_na = lh.mixing_wells_na
        self.cases_cathodes = layout.stations["tray_cases_cathodes"].capacity
        self.separators = layout.stations["tray_separators"].capacity
        self.anodes = layout.stations["tray_anodes_na_li"].capacity
        self.spacers_springs_caps = layout.stations["tray_spacers_springs_caps"].capacity
        self.output_slots_free = layout.stations["output_tray_finished"].capacity

        # Stock vials (uL) & volatility tracking
        self.stock_vol_ul: dict[str, float] = {}
        self.stock_dead_ul: dict[str, float] = {}
        self.stock_init_ul: dict[str, float] = {}
        self.stock_volat_ul_hr: dict[str, float] = {}
        self.evap_loss_ul: dict[str, float] = {}
        for batch in batches:
            for st in batch.stocks:
                if st.id not in self.stock_vol_ul:
                    self.stock_vol_ul[st.id] = st.initial_volume_ul
                    self.stock_dead_ul[st.id] = st.dead_volume_ul
                    self.stock_init_ul[st.id] = st.initial_volume_ul
                    self.stock_volat_ul_hr[st.id] = st.volatility_ul_per_hr
                    self.evap_loss_ul[st.id] = 0.0
        self._last_evap_update_s = 0.0

    def update_evaporation(self, now_s: float) -> None:
        dt_hr = max(0.0, (now_s - self._last_evap_update_s) / 3600.0)
        if dt_hr <= 0.0:
            return
        for sid, rate in self.stock_volat_ul_hr.items():
            # Capped/septum-pierced stock vials inside Ar box experience ~25% of open-vial evap rate
            loss = rate * 0.25 * dt_hr
            usable = max(0.0, self.stock_vol_ul[sid] - self.stock_dead_ul[sid])
            actual_loss = min(loss, usable)
            self.stock_vol_ul[sid] -= actual_loss
            self.evap_loss_ul[sid] += actual_loss
        self._last_evap_update_s = now_s

    def check_restock_needed(
        self, chemistry_family: str, recipe: MixRecipe, cells_in_batch: int
    ) -> str | None:
        is_li = chemistry_family == "LIB_LFP"
        if is_li and self.tips_li < recipe.tips_required:
            return "tips_li_rack"
        if (not is_li) and self.tips_na < recipe.tips_required:
            return "tips_na_rack"
        if is_li and self.mix_wells_li < 1:
            return "mixing_plate_li"
        if (not is_li) and self.mix_wells_na < 1:
            return "mixing_plate_na"
        if self.cases_cathodes < cells_in_batch:
            return "tray_cases_cathodes"
        if self.separators < cells_in_batch:
            return "tray_separators"
        if self.anodes < cells_in_batch:
            return "tray_anodes_na_li"
        if self.spacers_springs_caps < cells_in_batch:
            return "tray_spacers_springs_caps"
        if self.output_slots_free < cells_in_batch:
            return "output_tray_finished"
        for sid, req_ul in recipe.stock_volumes_ul.items():
            usable = self.stock_vol_ul[sid] - self.stock_dead_ul[sid]
            if usable < req_ul:
                return f"stock_vial:{sid}"
        return None

    def perform_restock(self) -> None:
        """Operator restocks depleted trays, tips, output carrier, and low stocks via antechamber."""
        lh = self.layout.liquid_handler
        self.tips_li = lh.li_tip_racks * lh.tips_per_rack
        self.tips_na = lh.na_tip_racks * lh.tips_per_rack
        self.mix_wells_li = lh.mixing_wells_li
        self.mix_wells_na = lh.mixing_wells_na
        self.cases_cathodes = self.layout.stations["tray_cases_cathodes"].capacity
        self.separators = self.layout.stations["tray_separators"].capacity
        self.anodes = self.layout.stations["tray_anodes_na_li"].capacity
        self.spacers_springs_caps = self.layout.stations["tray_spacers_springs_caps"].capacity
        self.output_slots_free = self.layout.stations["output_tray_finished"].capacity
        for sid, init_v in self.stock_init_ul.items():
            if self.stock_vol_ul[sid] < 0.35 * init_v:
                self.stock_vol_ul[sid] = init_v

    def consume_for_formulation(self, chemistry_family: str, recipe: MixRecipe) -> None:
        if chemistry_family == "LIB_LFP":
            self.tips_li -= recipe.tips_required
            self.mix_wells_li -= 1
        else:
            self.tips_na -= recipe.tips_required
            self.mix_wells_na -= 1
        for sid, vol_ul in recipe.stock_volumes_ul.items():
            self.stock_vol_ul[sid] = max(self.stock_dead_ul[sid], self.stock_vol_ul[sid] - vol_ul)

    def snapshot(self) -> dict[str, float]:
        snap: dict[str, float] = {
            "tips_li": float(self.tips_li),
            "tips_na": float(self.tips_na),
            "mix_wells_li": float(self.mix_wells_li),
            "mix_wells_na": float(self.mix_wells_na),
            "cases_cathodes": float(self.cases_cathodes),
            "separators": float(self.separators),
            "anodes": float(self.anodes),
            "spacers_springs_caps": float(self.spacers_springs_caps),
            "output_slots_free": float(self.output_slots_free),
        }
        for sid, vol in self.stock_vol_ul.items():
            snap[f"stock_ul:{sid}"] = vol
        return snap


def run_workflow_simulation(
    layout: LayoutConfig,
    campaign_path: str | Path,
    kinematic_transit_s: dict[tuple[str, str, str], float] | None = None,
    fault_profile: FaultProfile | None = None,
    seed: int = 42,
    enable_faults: bool = True,
) -> WorkflowSimulationResult:
    """Run the full Layer 1 SimPy discrete-event simulation for a campaign."""
    rng = np.random.default_rng(seed)
    faults = fault_profile or FaultProfile()
    lh = layout.liquid_handler

    campaign_cfg, sub_batches = expand_campaign(
        campaign_path,
        min_pipette_ul=lh.pipette_single_ul_range[0],
        max_pipette_ul=lh.pipette_single_ul_range[1],
    )

    all_recipes = [r for b in sub_batches for r in b.recipes]
    infeasible = [
        {"name": r.target_name, "chemistry": r.chemistry_family, "reason": r.reason}
        for r in all_recipes
        if not r.feasible
    ]

    env = simpy.Environment()
    clock = SimulatedDeviceClock(env, layout, kinematic_transit_s=kinematic_transit_s)
    inventory = GloveboxInventory(layout, sub_batches)

    cell_records: list[CellRecord] = []
    restock_events: list[RestockEvent] = []
    changeover_downtime_s = 0.0
    restock_downtime_s = 0.0
    total_retries = 0
    cells_completed_counter = 0

    def crimper_and_ocv_pipeline(
        cell_id: str,
        recipe: MixRecipe,
        replicate: int,
        cell_start_s: float,
        retries: int,
        evap_drift_pct: float,
        jig_req_token: Any,
    ):
        """Downstream pipelined process for Dobot #2 + MTI Crimper + OCV Triage."""
        nonlocal cells_completed_counter
        chem = recipe.chemistry_family
        # Acquire Dobot #2 to pick finished stack off assembly_vision_jig
        with clock.crimper_arm.request() as arm2_req:
            yield arm2_req
            with clock.crimper.request() as crimp_req:
                yield crimp_req
                # Transfer stack from assembly jig -> crimper die
                yield from clock.arm_pick_and_place(
                    "crimper_arm",
                    "assembly_vision_jig",
                    "crimper_die",
                    pick_dwell_s=1.4,
                    place_dwell_s=1.6,
                    cell_id=cell_id,
                    task=f"load_crimper:{cell_id}",
                    chemistry=chem,
                )
                # Release shared assembly jig so Dobot #1 can immediately start the next cell!
                clock.assembly_jig.release(jig_req_token)

                # Retract arm2 clear during crimp press, wait for crimp completion
                yield from clock.run_crimper(cell_id, chem)

                # Pick crimped cell from die -> OCV triage station
                with clock.ocv_station.request() as ocv_req:
                    yield ocv_req
                    yield from clock.arm_pick_and_place(
                        "crimper_arm",
                        "crimper_die",
                        "ocv_triage_station",
                        pick_dwell_s=1.5,
                        place_dwell_s=1.2,
                        cell_id=cell_id,
                        task=f"to_ocv:{cell_id}",
                        chemistry=chem,
                    )
                    yield from clock.run_ocv_triage(cell_id, chem)

                    # Evaluate post-crimp OCV/ACIR triage fault
                    short_prob = (
                        faults.crimp_ocv_short_prob_lib
                        if chem == "LIB_LFP"
                        else faults.crimp_ocv_short_prob_smb
                    )
                    if recipe.estimated_viscosity_cP > 10.0:
                        short_prob += faults.high_visc_dose_fault_prob * 0.5

                    ocv_failed = enable_faults and (rng.random() < short_prob)
                    if ocv_failed:
                        yield from clock.arm_pick_and_place(
                            "crimper_arm",
                            "ocv_triage_station",
                            "reject_bin_post_crimp",
                            pick_dwell_s=1.2,
                            place_dwell_s=0.9,
                            cell_id=cell_id,
                            task=f"reject_ocv:{cell_id}",
                            chemistry=chem,
                        )
                        cell_records.append(
                            CellRecord(
                                cell_id=cell_id,
                                formulation_name=recipe.target_name,
                                chemistry_family=chem,
                                replicate=replicate,
                                start_s=cell_start_s,
                                end_s=env.now,
                                status="REJECTED_OCV",
                                failure_mode="post_crimp_ocv_short_or_high_acir",
                                retries=retries,
                                viscosity_cP=recipe.estimated_viscosity_cP,
                                evap_drift_pct=evap_drift_pct,
                            )
                        )
                    else:
                        yield from clock.arm_pick_and_place(
                            "crimper_arm",
                            "ocv_triage_station",
                            "output_tray_finished",
                            pick_dwell_s=1.2,
                            place_dwell_s=1.3,
                            cell_id=cell_id,
                            task=f"place_output:{cell_id}",
                            chemistry=chem,
                        )
                        inventory.output_slots_free -= 1
                        cells_completed_counter += 1
                        cell_records.append(
                            CellRecord(
                                cell_id=cell_id,
                                formulation_name=recipe.target_name,
                                chemistry_family=chem,
                                replicate=replicate,
                                start_s=cell_start_s,
                                end_s=env.now,
                                status="PASSED_OCV",
                                retries=retries,
                                viscosity_cP=recipe.estimated_viscosity_cP,
                                evap_drift_pct=evap_drift_pct,
                            )
                        )

    def fabricate_single_cell(
        cell_id: str,
        recipe: MixRecipe,
        replicate: int,
        batch: ExpandedSubCampaign,
        downstream_procs: list[simpy.events.Process],
    ):
        """Stack + split-dose + vision QC for one coin cell, then hand off to crimper pipeline."""
        nonlocal total_retries
        chem = recipe.chemistry_family
        is_na = chem == "SMB_NA_METAL"
        arch = batch.cell_architecture
        dose1_ul = arch.electrolyte_volume_ul * arch.split_dose_ratio[0]
        dose2_ul = arch.electrolyte_volume_ul * arch.split_dose_ratio[1]

        # Acquire shared assembly jig (held until Dobot #2 picks up finished stack, or released on reject)
        jig_req = clock.assembly_jig.request()
        yield jig_req
        cell_start_s = env.now
        retries = 0

        # Track glovebox open-dwell evaporation drift of mixed vial (minutes)
        evap_drift_pct = round(
            (recipe.estimated_evaporation_ul_per_hr * (10.0 / 60.0) / recipe.batch_volume_ul) * 100.0,
            2,
        )

        # 1. Pick positive case + cathode -> assembly jig + Vision QC #1
        with clock.stacker_arm.request() as arm1_req:
            yield arm1_req
            inventory.cases_cathodes -= 1
            yield from clock.arm_pick_and_place(
                "stacker_arm",
                "tray_cases_cathodes",
                "assembly_vision_jig",
                pick_dwell_s=1.4,
                place_dwell_s=1.3,
                cell_id=cell_id,
                task=f"place_case_cathode:{cell_id}",
                chemistry=chem,
            )
            yield from clock.vision_inspect(cell_id, "cathode", chem)

            # 2. Transfer to OT-2 Slot 3 dosing nest -> Split-Dose #1 -> Return to jig
            with clock.dosing_nest.request() as nest_req:
                yield nest_req
                yield from clock.arm_pick_and_place(
                    "stacker_arm",
                    "assembly_vision_jig",
                    "ot2_dosing_nest",
                    pick_dwell_s=1.2,
                    place_dwell_s=1.2,
                    cell_id=cell_id,
                    task=f"to_dose1:{cell_id}",
                    chemistry=chem,
                )
                with clock.ot2.request() as ot2_req:
                    yield ot2_req
                    yield from clock.ot2_dispense_dose(
                        dose1_ul, recipe.estimated_viscosity_cP, cell_id, 1, chem
                    )
                yield from clock.arm_pick_and_place(
                    "stacker_arm",
                    "ot2_dosing_nest",
                    "assembly_vision_jig",
                    pick_dwell_s=1.2,
                    place_dwell_s=1.2,
                    cell_id=cell_id,
                    task=f"from_dose1:{cell_id}",
                    chemistry=chem,
                )

            # 3. Pick separator -> place -> Vision QC #2 (with static-cling fault + retry)
            inventory.separators -= 1
            yield from clock.arm_pick_and_place(
                "stacker_arm",
                "tray_separators",
                "assembly_vision_jig",
                pick_dwell_s=1.8 if is_na else 1.5,  # glass-fiber thicker/softer
                place_dwell_s=1.5,
                cell_id=cell_id,
                task=f"place_separator:{cell_id}",
                chemistry=chem,
            )
            yield from clock.vision_inspect(cell_id, "separator", chem)

            if enable_faults and (rng.random() < faults.separator_misalign_prob):
                retries += 1
                total_retries += 1
                # Attempt vision-guided re-pick / re-center
                yield from clock.arm_pick_and_place(
                    "stacker_arm",
                    "assembly_vision_jig",
                    "assembly_vision_jig",
                    pick_dwell_s=2.0,
                    place_dwell_s=1.8,
                    cell_id=cell_id,
                    task=f"retry_separator:{cell_id}",
                    chemistry=chem,
                )
                yield from clock.vision_inspect(cell_id, "separator_retry", chem)
                if rng.random() > faults.separator_retry_success_prob:
                    # Scrap stack to pre-crimp reject chute
                    yield from clock.arm_pick_and_place(
                        "stacker_arm",
                        "assembly_vision_jig",
                        "reject_chute_pre_crimp",
                        pick_dwell_s=1.4,
                        place_dwell_s=1.0,
                        cell_id=cell_id,
                        task=f"reject_sep:{cell_id}",
                        chemistry=chem,
                    )
                    clock.assembly_jig.release(jig_req)
                    cell_records.append(
                        CellRecord(
                            cell_id=cell_id,
                            formulation_name=recipe.target_name,
                            chemistry_family=chem,
                            replicate=replicate,
                            start_s=cell_start_s,
                            end_s=env.now,
                            status="REJECTED_PRE_CRIMP",
                            failure_mode="separator_static_cling_misalignment",
                            retries=retries,
                            viscosity_cP=recipe.estimated_viscosity_cP,
                            evap_drift_pct=evap_drift_pct,
                        )
                    )
                    return

            # 4. Transfer to OT-2 Slot 3 -> Split-Dose #2 -> Return to jig
            with clock.dosing_nest.request() as nest_req:
                yield nest_req
                yield from clock.arm_pick_and_place(
                    "stacker_arm",
                    "assembly_vision_jig",
                    "ot2_dosing_nest",
                    pick_dwell_s=1.2,
                    place_dwell_s=1.2,
                    cell_id=cell_id,
                    task=f"to_dose2:{cell_id}",
                    chemistry=chem,
                )
                with clock.ot2.request() as ot2_req:
                    yield ot2_req
                    yield from clock.ot2_dispense_dose(
                        dose2_ul, recipe.estimated_viscosity_cP, cell_id, 2, chem
                    )
                yield from clock.arm_pick_and_place(
                    "stacker_arm",
                    "ot2_dosing_nest",
                    "assembly_vision_jig",
                    pick_dwell_s=1.2,
                    place_dwell_s=1.2,
                    cell_id=cell_id,
                    task=f"from_dose2:{cell_id}",
                    chemistry=chem,
                )

            # 5. Pick anode (Graphite fast vacuum vs. Na-metal foil gentle PTFE micro-tweezer)
            inventory.anodes -= 1
            anode_pick_dwell = 2.9 if is_na else 1.4
            anode_place_dwell = 2.4 if is_na else 1.3
            yield from clock.arm_pick_and_place(
                "stacker_arm",
                "tray_anodes_na_li",
                "assembly_vision_jig",
                pick_dwell_s=anode_pick_dwell,
                place_dwell_s=anode_place_dwell,
                cell_id=cell_id,
                task=f"place_anode:{cell_id}",
                chemistry=chem,
            )
            yield from clock.vision_inspect(cell_id, "anode", chem)

            anode_fault_p = (
                faults.na_foil_stick_fault_prob if is_na else faults.graphite_pick_fault_prob
            )
            if enable_faults and (rng.random() < anode_fault_p):
                retries += 1
                total_retries += 1
                inventory.anodes = max(0, inventory.anodes - 1)
                yield from clock.arm_pick_and_place(
                    "stacker_arm",
                    "tray_anodes_na_li",
                    "assembly_vision_jig",
                    pick_dwell_s=anode_pick_dwell + 0.8,
                    place_dwell_s=anode_place_dwell + 0.6,
                    cell_id=cell_id,
                    task=f"retry_anode:{cell_id}",
                    chemistry=chem,
                )
                yield from clock.vision_inspect(cell_id, "anode_retry", chem)
                retry_ok = faults.na_foil_retry_success_prob if is_na else 0.85
                if rng.random() > retry_ok:
                    yield from clock.arm_pick_and_place(
                        "stacker_arm",
                        "assembly_vision_jig",
                        "reject_chute_pre_crimp",
                        pick_dwell_s=1.5,
                        place_dwell_s=1.0,
                        cell_id=cell_id,
                        task=f"reject_anode:{cell_id}",
                        chemistry=chem,
                    )
                    clock.assembly_jig.release(jig_req)
                    cell_records.append(
                        CellRecord(
                            cell_id=cell_id,
                            formulation_name=recipe.target_name,
                            chemistry_family=chem,
                            replicate=replicate,
                            start_s=cell_start_s,
                            end_s=env.now,
                            status="REJECTED_PRE_CRIMP",
                            failure_mode="na_foil_adhesion_deformation" if is_na else "anode_pick_drop",
                            retries=retries,
                            viscosity_cP=recipe.estimated_viscosity_cP,
                            evap_drift_pct=evap_drift_pct,
                        )
                    )
                    return

            # 6. Pick & place Spacer -> Wave Spring -> Negative Cap (3 pick-and-place strokes)
            inventory.spacers_springs_caps -= 1
            for part in ("spacer", "spring", "neg_cap"):
                yield from clock.arm_pick_and_place(
                    "stacker_arm",
                    "tray_spacers_springs_caps",
                    "assembly_vision_jig",
                    pick_dwell_s=1.2,
                    place_dwell_s=1.1,
                    cell_id=cell_id,
                    task=f"place_{part}:{cell_id}",
                    chemistry=chem,
                )
            yield from clock.vision_inspect(cell_id, "final_stack", chem)

        # Spawn downstream Dobot #2 + Crimper + OCV pipeline asynchronously!
        proc = env.process(
            crimper_and_ocv_pipeline(
                cell_id=cell_id,
                recipe=recipe,
                replicate=replicate,
                cell_start_s=cell_start_s,
                retries=retries,
                evap_drift_pct=evap_drift_pct,
                jig_req_token=jig_req,
            )
        )
        downstream_procs.append(proc)

    def campaign_orchestrator():
        nonlocal changeover_downtime_s, restock_downtime_s
        prev_chemistry: str | None = None
        downstream_procs: list[simpy.events.Process] = []

        for batch in sub_batches:
            chem = batch.chemistry_family
            arch = batch.cell_architecture

            # Mandatory Li <-> Na Cross-Contamination Changeover Protocol
            if prev_chemistry is not None and prev_chemistry != chem:
                # Drain in-flight crimper pipeline before cleaning
                if downstream_procs:
                    yield simpy.AllOf(env, downstream_procs)
                    downstream_procs.clear()
                t0 = env.now
                changeover_s = layout.crimper.die_cleaning_s + 60.0  # crimper die wipe + end-effector PTFE swap/wipe
                yield env.timeout(changeover_s)
                changeover_downtime_s += changeover_s
                clock.log_span(
                    "changeover",
                    f"segregation_clean:{prev_chemistry}_to_{chem}",
                    t0,
                    env.now,
                    chemistry=chem,
                )

            prev_chemistry = chem
            feasible_recipes = [r for r in batch.recipes if r.feasible]

            # Pipeline: pre-mix formulation i+1 on OT-2 while assembling replicates of formulation i
            premix_proc: simpy.events.Process | None = None

            for idx, recipe in enumerate(feasible_recipes):
                inventory.update_evaporation(env.now)

                # Check consumables before starting formulation batch
                trigger = inventory.check_restock_needed(
                    chem, recipe, arch.replicates_per_formulation
                )
                if trigger is not None:
                    # Wait for any in-flight formulation/crimping to finish cleanly before operator opens box
                    if premix_proc is not None:
                        yield premix_proc
                        premix_proc = None
                    if downstream_procs:
                        yield simpy.AllOf(env, downstream_procs)
                        downstream_procs.clear()

                    t0 = env.now
                    # Antechamber purge cycle + manual operator restock inside gloves
                    downtime_s = (layout.glovebox.antechamber_purge_min + 10.0) * 60.0
                    yield env.timeout(downtime_s)
                    restock_downtime_s += downtime_s
                    inventory.perform_restock()
                    restock_events.append(
                        RestockEvent(
                            time_s=t0,
                            trigger_consumable=trigger,
                            cells_completed_so_far=cells_completed_counter,
                            downtime_s=downtime_s,
                        )
                    )
                    clock.log_span(
                        "restock",
                        f"antechamber_restock:{trigger}",
                        t0,
                        env.now,
                        chemistry=chem,
                    )

                # Ensure current recipe is mixed (if not already pre-mixed in background)
                if premix_proc is not None:
                    yield premix_proc
                    premix_proc = None
                else:
                    inventory.consume_for_formulation(chem, recipe)
                    with clock.ot2.request() as ot2_req:
                        yield ot2_req
                        yield from clock.ot2_formulate_batch(
                            recipe.pipette_transfers,
                            recipe.tips_required,
                            recipe.estimated_viscosity_cP,
                            recipe.target_name,
                            chem,
                        )

                # Kick off lookahead pre-mixing of NEXT formulation in parallel on OT-2 if consumables allow!
                if idx + 1 < len(feasible_recipes):
                    next_recipe = feasible_recipes[idx + 1]
                    if (
                        inventory.check_restock_needed(
                            chem, next_recipe, arch.replicates_per_formulation
                        )
                        is None
                    ):
                        def _premix_next(r_next: MixRecipe = next_recipe, c_next: str = chem):
                            inventory.consume_for_formulation(c_next, r_next)
                            with clock.ot2.request() as ot2_req:
                                yield ot2_req
                                yield from clock.ot2_formulate_batch(
                                    r_next.pipette_transfers,
                                    r_next.tips_required,
                                    r_next.estimated_viscosity_cP,
                                    r_next.target_name,
                                    c_next,
                                )

                        premix_proc = env.process(_premix_next())

                # Fabricate all replicates for this formulation
                for rep in range(1, arch.replicates_per_formulation + 1):
                    cid = f"{recipe.target_name}_R{rep}"
                    yield from fabricate_single_cell(
                        cell_id=cid,
                        recipe=recipe,
                        replicate=rep,
                        batch=batch,
                        downstream_procs=downstream_procs,
                    )

        # Drain remaining crimper/OCV jobs
        if downstream_procs:
            yield simpy.AllOf(env, downstream_procs)
        inventory.update_evaporation(env.now)

    env.process(campaign_orchestrator())
    env.run()

    total_time_s = max(env.now, 1e-6)
    active_time_s = max(total_time_s - restock_downtime_s - changeover_downtime_s, 1e-6)

    # Compute utilization % across active operating time for each hardware subsystem
    tracked_resources = ["ot2", "stacker_arm", "crimper_arm", "crimper", "vision_qc", "ocv_triage"]
    busy_s = {res: 0.0 for res in tracked_resources}
    for sp in clock.spans:
        if sp.resource in busy_s:
            busy_s[sp.resource] += sp.duration_s
    utilization_pct = {res: (busy_s[res] / active_time_s) * 100.0 for res in tracked_resources}
    bottleneck = max(utilization_pct.items(), key=lambda kv: kv[1])[0]

    passed = sum(1 for c in cell_records if c.status == "PASSED_OCV")
    rej_pre = sum(1 for c in cell_records if c.status == "REJECTED_PRE_CRIMP")
    rej_ocv = sum(1 for c in cell_records if c.status == "REJECTED_OCV")
    attempted = len(cell_records)
    yield_pct = (passed / attempted * 100.0) if attempted > 0 else 0.0

    gross_cph = attempted / (total_time_s / 3600.0)
    net_good_cph = passed / (total_time_s / 3600.0)

    if restock_events:
        autonomy_cells = restock_events[0].cells_completed_so_far
        first_trigger = restock_events[0].trigger_consumable
    else:
        autonomy_cells = passed
        first_trigger = None

    return WorkflowSimulationResult(
        campaign_name=campaign_cfg.name,
        layout_name=layout.name,
        seed=seed,
        total_sim_time_s=total_time_s,
        active_operating_time_s=active_time_s,
        restock_downtime_s=restock_downtime_s,
        changeover_downtime_s=changeover_downtime_s,
        formulations_requested=len(all_recipes),
        formulations_feasible=sum(1 for r in all_recipes if r.feasible),
        formulations_infeasible=infeasible,
        cells_attempted=attempted,
        cells_passed_ocv=passed,
        cells_rejected_pre_crimp=rej_pre,
        cells_rejected_ocv=rej_ocv,
        total_retries=total_retries,
        yield_pct=yield_pct,
        throughput_cells_per_hr_gross=gross_cph,
        throughput_cells_per_hr_net_good=net_good_cph,
        unattended_autonomy_cells=autonomy_cells,
        first_restock_trigger=first_trigger,
        restock_events=restock_events,
        utilization_pct=utilization_pct,
        bottleneck_resource=bottleneck,
        remaining_consumables=inventory.snapshot(),
        evaporation_loss_ul=dict(inventory.evap_loss_ul),
        cell_records=cell_records,
        spans=clock.spans,
        recipes=all_recipes,
    )
