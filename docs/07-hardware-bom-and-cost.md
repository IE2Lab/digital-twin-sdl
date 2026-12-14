# 07. Hardware Bill of Materials (BOM) & Cost Estimate (USD)

Estimated capital cost to build this exact **ODACell v2-class dual-chemistry (LIB LFP + Sodium Metal)** Argon glovebox robotic platform from scratch, based on 2025–2026 distributor and manufacturer reference pricing.

---

## 1. Itemized Hardware BOM (Excluding External Cyclers)

| Subsystem | Exact Hardware Modeled in Twin | Lean / Refurb Tier | Standard New Research Tier | Pricing Basis & Notes |
| :--- | :--- | ---: | ---: | :--- |
| **Liquid Handler** | Opentrons OT-2 + P300 Single-Channel GEN2 | \$8,000 | \$18,200 | Current Opentrons list: ~\$15,950 (OT-2) + \$2,250 (P300 GEN2); certified refurbished OT-2 + P300 units run ~\$7k–\$9k |
| **Robotic Arms (×2)** | 2× Dobot MG400 (4-axis desktop collaborative arms) | \$5,800 | \$7,560 | ~\$2,890–\$3,780 per arm depending on distributor |
| **End-Effectors** | Vacuum Suction Cup Kit + Mini Vacuum Pump Box + 2-Finger Electric Parallel Gripper + custom PTFE Na-foil micro-tip | \$1,950 | \$2,500 | Dobot suction kit (~\$325) + pump box (~\$520) + electric gripper (~\$800–\$1,200) + machined PTFE tips |
| **Electric Crimper** | MTI MSK-160E (CR2032 die) + digital trigger relay mod | \$3,200 | \$4,200 | Institutional quotes typically \$3,000–\$3,700 + external PLC/relay trigger wiring |
| **Vision QC + OCV/ACIR** | 5MP overhead camera + ring light + pogo-pin OCV / 1 kHz ACIR station | \$700 | \$4,200 | Lean: USB 5MP camera + YR1035+ meter (~\$60) + DIY pogo jig; Standard: industrial camera + Hioki BT3562 benchtop (~\$2,000–\$3,800) |
| **Fixtures, Compute & Prep** | Optical breadboard, 2× 60 mm CNC aluminum risers, assembly jig, trays, 48-cell carrier, control PC, E-stop, manual 14/15/19 mm punches | \$2,500 | \$4,500 | Includes 3D-printed/CNC labware fixtures and manual electrode/Na-foil punching tools |
| **Subtotal — Robotics Core** | *(If you already own a 4-glove Argon glovebox)* | **\$22,150** | **\$41,160** | Matches open-source ODACell academic build range (~\$18k–\$35k+) |
| **4-Glove Argon Glovebox** | ~2200–2400 × 900 × 900 mm, O₂ & H₂O < 1 ppm, purifier + pump + antechamber | \$16,000 | \$38,000 | MTI (~\$12k–\$18k), Mikrouna (~\$20k–\$40k), Vigor (~\$28k–\$55k), MBraun UNIlab/LABmaster (~\$45k–\$75k+) |
| **Glovebox SDL Upgrades & Freight** | Activated-carbon **solvent trap**, KF40 hermetic electrical/Ethernet/vacuum feedthroughs, crated freight & startup | \$4,500 | \$9,500 | Solvent trap is essential for DME/EMC/DMC electrolytes so vapors do not poison the O₂ purifier column |
| **Initial Chemicals & Consumables** | CR2032 cases/spacers/springs, LFP/graphite/separators, Na foil, Li/Na salts, anhydrous solvents, OT-2 tips/vials, UHP Ar cylinders | \$3,000 | \$5,500 | Sufficient for roughly the first 500–1,000 coin cells |
| **TOTAL (From Scratch)** | | **~\$45,650** | **~\$94,160** | **Premium MBraun dual-column tier: ~\$115k–\$135k+** |

---

## 2. Optional Downstream Add-On: External Battery Cyclers

Our automated scope outputs finished, OCV-verified cells into a removable 48-cell carrier for manual transfer to external cyclers. Typical cycler budgets:
- **Standard Academic (Neware BTS4000 / CT-4008, 5V/10mA–50mA):** ~\$1,800–\$2,500 per 8-channel unit → **\$7,200 – \$18,000 USD** for **32–64 channels**.
- **High-Precision / Built-in EIS (Biologic / Arbin / Maccor):** ~\$1,500–\$5,000+ per channel.

---

## 3. Practical Procurement & Budget Recommendations

1. **Glovebox is 45–55% of total CapEx:** Using an existing 4-glove Argon glovebox—or sourcing a refurbished 2400 mm MBraun/Vigor enclosure (~\$15k–\$25k)—cuts total capital cost nearly in half.
2. **Never omit the solvent trap or KF40 feedthroughs:** Volatile Sodium-metal ethers (DME) and LIB carbonates inside a recirculating Ar box rapidly degrade an unprotected copper catalyst bed, leading to expensive regeneration failures and downtime.
3. **Refurbished OT-2 is a clean \$8k–\$10k savings:** Certified secondary-market Opentrons OT-2 + P300 GEN2 systems run the exact same Python Protocol API and HTTP server as new units.
4. **Buy 2200–2400 mm width, not 1800 mm:** As proven in [06. Validation Findings](06-validation-findings.md), an 1800×780 mm box triggers wall clearance, crimper-head, and inter-arm collisions for this dual-MG400 + OT-2 topology.
