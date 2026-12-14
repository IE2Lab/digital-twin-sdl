# 04. Dual-Chemistry Engineering: LIB (LFP) + Sodium Metal Inside an Argon Glovebox

Running both **Graphite \|\| LFP (LIB)** and **Sodium Metal (SMB)** coin-cell electrolyte campaigns on a single benchtop robotic platform introduces domain-specific chemical and mechanical constraints that are explicitly modeled in this twin.

---

## 1. Argon Atmosphere Requirement (Not Nitrogen)

- While some aqueous or Li-ion-only platforms operate in air or N₂, **Sodium metal foil** (and Li metal if later added) requires an **ultra-pure Argon (Ar) glovebox** maintained at **O₂ < 0.5 ppm, H₂O < 0.5 ppm** (`glovebox.atmosphere: "Ar"`).
- Continuous Ar recirculation inside a closed glovebox accelerates evaporation of low-boiling ethers/carbonates—especially **DME** (`volatility_ul_per_hr: 42–55 µL/hr`) and **DMC** (`35 µL/hr`). The twin models septum-capped stock evaporation drift (`GloveboxInventory.update_evaporation`) and flags high-volatility mixtures (`> 25 µL/hr`) so operators keep stock vials capped and minimize open mixing-plate dwell times.
- **Hardware protection:** A regenerable **activated-carbon solvent trap** on the glovebox purifier loop is mandatory when dispensing carbonate/ether electrolytes to avoid poisoning the copper O₂ catalyst.

---

## 2. Strict Li ↔ Na Cross-Contamination Segregation

Cross-contaminating even trace amounts of Na⁺ into a LiPF₆/LFP cell (or Li⁺ into a Na-metal cell) invalidates electrochemical screening data. The twin enforces segregation at three levels:

1. **OT-2 Deck Segregation (`configs/glovebox_layout.yaml`):**
   - Dedicated Li tip racks (`li_tip_racks: 2`, 192 tips), Li salt stock rack, and 24-well Li mixing plate.
   - Dedicated Na tip racks (`na_tip_racks: 2`, 192 tips), Na salt stock rack, and 24-well Na mixing plate.
   - Neutral co-solvent & additive racks are drawn using a **fresh chemistry-dedicated tip per stock transfer**, preventing back-contamination of shared pure solvents.
2. **Solver-Level Guard (`formulation.py`):**
   - `solve_formulation_recipe()` filters allowed stocks strictly by `chemistry in ("Li", "neutral")` or `("Na", "neutral")`, verified by unit test `test_strict_li_na_stock_segregation`.
3. **Automated Changeover Protocol (`workflow_sim.py`):**
   - Whenever a dual-chemistry campaign transitions `LIB_LFP <-> SMB_NA_METAL`, the orchestrator:
     1. Drains all in-flight crimping/OCV jobs cleanly.
     2. Executes a **105 s changeover cleaning routine** (`45 s` crimper die dry-wipe/dummy press + `60 s` Stacker Arm PTFE tip inspection/wipe) logged explicitly as a `changeover` span.

---

## 3. Sodium Metal Foil vs. Rigid LFP/Graphite Handling

| Process Step | LIB (Graphite \|\| LFP) | Sodium Metal Battery (SMB) | Modeled Twin Effect |
| :--- | :--- | :--- | :--- |
| **Separator** | Celgard 2325 (19 mm, thin polymer) | Glass Fiber GF/D (19 mm, thick absorbent) | Higher electrolyte dose (`100 µL` vs. `80 µL`), slightly longer separator pick dwell (`1.8 s` vs. `1.5 s`), `3.5%` static-cling misalign probability with vision retry (`70%` recovery) |
| **Electrolyte Dosing** | Split-dose `40 + 40 µL` (carbonates + FEC/VC) | Split-dose `50 + 50 µL` (glymes/DME/EC:PC + FEC) | Viscosity-scaled OT-2 aspiration/dispense timing (`> 10 cP` triggers slow-pipette warning and slightly higher dosing-fault risk) |
| **Anode Pick & Place** | Rigid 15 mm punched graphite disk (fast vacuum suction) | Soft, sticky 15 mm pre-punched Na-metal foil (PTFE micro-tweezer mode) | Higher pick/place dwell (`2.9 s / 2.4 s` vs. `1.4 s / 1.3 s`) and higher adhesion/deformation fault rate (`6.5%` with `60%` retry recovery vs. `0.8%` for graphite) |
| **Post-Crimp OCV / ACIR** | Pogo-pin OCV + 1 kHz ACIR check | Same (catches Na extrusion shorts pre-cycler) | Slightly higher post-crimp short rate (`5.5%` vs. `2.5%`), rejecting defective cells before they waste an external cycler channel |

---

## 4. Liquid-Stock Formulation Envelope Limits

Pure liquid handlers (like the Opentrons OT-2 without a solid powder dispenser) formulate electrolytes by blending **pre-dissolved concentrated salt-in-solvent stock solutions** with **pure co-solvents and additives**. This creates a mathematical convex hull of reachable compositions:
- You cannot formulate a salt molarity higher than the concentrated stock solution (e.g., `2.8 M LiPF₆` is impossible from a `2.5 M LiPF₆` stock -> flagged by `LFP-18-INFEASIBLE`).
- You cannot achieve low base-solvent ratios at high salt concentrations if the salt is dissolved in that base solvent (e.g., `1.8 M NaPF₆` in `40% Diglyme / 60% DME` is impossible if `NaPF₆` is only stocked as `2.0 M in 100% Diglyme`, which forces ≥90% Diglyme -> flagged by `NA-17-INFEASIBLE`).
- You must include pure co-solvent stocks for every independent solvent axis (our twin caught that omitting `Pure_EMC` made pure EMC/DMC LiFSI targets unreachable!).
- If future campaigns require arbitrary high-concentration salt/solvent ratios outside the liquid-stock convex hull, the twin's solver immediately quantifies how many targets fail—justifying whether to add a solid powder dispenser or prepare a second concentrated salt stock in a different solvent.
