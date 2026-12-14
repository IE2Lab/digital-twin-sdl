# ODACell v2 Dual-Chemistry Digital Twin — Documentation

Welcome to the documentation for **`odacell-twin`**, a coupled **SimPy (Workflow & Throughput)** + **MuJoCo (3D Argon Glovebox Layout & Kinematics)** digital twin for an **ODACell v2-class** automated coin-cell fabrication platform supporting both **Lithium-Ion (LFP cathode)** and **Sodium Metal Battery (SMB)** electrolyte discovery.

---

## Documentation Roadmap

| Document | Focus | Key Questions Answered |
| :--- | :--- | :--- |
| **[01. Why a Digital Twin?](01-why-digital-twin.md)** | Vision, feasibility & scope | Why build a twin before buying hardware? What is high-ROI vs. the "AI discovery on a simulator" trap? Why a 3-layer architecture? |
| **[02. What You Can Do With It](02-capabilities-and-workflows.md)** | Capabilities & CLI cookbook | How do you validate layouts, test formulation grids, find bottlenecks, estimate unattended autonomy, and watch/export 3D animations? |
| **[03. Architecture & Codebase](03-architecture-and-codebase.md)** | Code & math reference | How are `configs/`, `src/odacell_twin/`, and `tests/` structured? How do the Dobot MG400 kinematics, MuJoCo MJCF builder, and SimPy DES couple together? |
| **[04. LIB (LFP) + Sodium Metal Engineering](04-chemistry-and-glovebox.md)** | Domain & glovebox realities | Why an Argon box? How are Na-metal foil stickiness, DME volatility, liquid-stock solubility ceilings, and Li↔Na cross-contamination modeled? |
| **[05. Translating to Real Hardware (Sim-to-Real)](05-sim-to-real-translation.md)** | Physical deployment blueprint | How does the exact twin software drive physical Opentrons OT-2, Dobot MG400, MTI MSK-160E, OpenCV, and OCV instruments? What is the commissioning workflow? |
| **[06. Validation Findings & Case Studies](06-validation-findings.md)** | Proof of value | What real 3D collisions, glovebox sizing failures, stock-deck gaps, and throughput bottlenecks did the twin catch before buying hardware? |
| **[07. Hardware BOM & Cost Estimate (USD)](07-hardware-bom-and-cost.md)** | Procurement & budgeting | What does this exact system cost from scratch across Lean, Standard Research, and Premium MBraun tiers, plus optional external cyclers? |

---

## Quick Orientation

```mermaid
flowchart LR
    YAML["Single Source of Truth<br/>configs/glovebox_layout.yaml<br/>configs/campaign_*.yaml"]
    L3["Layer 3: MuJoCo 3D Twin<br/>Containment, Dobot IK/FK,<br/>Trajectory Collision Sweeps"]
    L1["Layer 1: SimPy Process Twin<br/>Stock Mixing, Pipelining, Faults,<br/>Li/Na Changeover, Autonomy"]
    VIS["Outputs & Playback<br/>2D CAD Plans, Dashboards,<br/>Live 3D MuJoCo Animation & GIF"]
    REAL["Physical Lab (Sim-to-Real)<br/>Swap HAL Drivers -> Real OT-2,<br/>Dobot MG400, MSK-160E, OpenCV"]

    YAML --> L3
    YAML --> L1
    L3 -->|"Exact kinematic transit times<br/>& collision-free trajectories"| L1
    L1 --> VIS
    L3 --> VIS
    L1 -.->|"Same workflow + HAL contract"| REAL
    L3 -.->|"Validated coordinates & entry vectors"| REAL
```
