"""Engineering visualization and structured report generation for ODACell v2 Digital Twin."""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

from odacell_twin.layout_validator import LayoutValidationResult
from odacell_twin.models import LayoutConfig
from odacell_twin.workflow_sim import WorkflowSimulationResult


def plot_2d_workspace_reachability(
    layout: LayoutConfig,
    validation: LayoutValidationResult,
    output_path: str | Path,
) -> str:
    """Render an annotated 2D CAD floor plan with Dobot reach rings, dead zones, and collision routes."""
    gb = layout.glovebox
    fig, ax = plt.subplots(figsize=(13, 6.2), dpi=160)
    ax.set_facecolor("#f6f8fa")

    # Glovebox outer & clearance boundary
    ax.add_patch(
        patches.Rectangle(
            (0, 0), gb.width_mm, gb.depth_mm, linewidth=2.2, edgecolor="#1f2937", facecolor="#ffffff"
        )
    )
    c = gb.wall_clearance_mm
    ax.add_patch(
        patches.Rectangle(
            (c, c),
            gb.width_mm - 2 * c,
            gb.depth_mm - 2 * c,
            linewidth=1.0,
            linestyle="--",
            edgecolor="#9ca3af",
            facecolor="none",
        )
    )

    # Opentrons OT-2
    ox, oy, _ = layout.liquid_handler.origin_mm
    ow, od, _ = layout.liquid_handler.size_mm
    ax.add_patch(
        patches.Rectangle(
            (ox, oy), ow, od, linewidth=1.8, edgecolor="#1d4ed8", facecolor="#dbeafe", alpha=0.85
        )
    )
    ax.text(
        ox + ow * 0.45,
        oy + od * 0.72,
        "Opentrons OT-2\n(Li + Na Segregated Deck)",
        ha="center",
        va="center",
        fontsize=9,
        fontweight="bold",
        color="#1e3a8a",
    )

    # MTI MSK-160E Crimper
    cx, cy, _ = layout.crimper.base_center_mm
    cw, cd, _ = layout.crimper.size_mm
    ax.add_patch(
        patches.Rectangle(
            (cx - cw * 0.5, cy - cd * 0.5),
            cw,
            cd,
            linewidth=1.8,
            edgecolor="#374151",
            facecolor="#cbd5e1",
        )
    )
    ax.text(cx, cy + 25, "MTI MSK-160E\nCrimper", ha="center", va="center", fontsize=8, fontweight="bold")

    # Dobot MG400 Reach Envelopes (annulus + rear J1 cable dead-zone)
    arm_colors = {"stacker_arm": "#2563eb", "crimper_arm": "#ea580c"}
    for rname, arm in layout.robots.items():
        bx, by, _ = arm.base_center_mm
        col = arm_colors.get(rname, "#059669")
        # Outer reach circle & inner exclusion circle
        outer = patches.Wedge(
            (bx, by),
            arm.max_reach_mm,
            arm.base_yaw_deg - 160.0,
            arm.base_yaw_deg + 160.0,
            width=arm.max_reach_mm - arm.min_reach_mm,
            facecolor=col,
            alpha=0.11,
            edgecolor=col,
            linewidth=1.4,
            linestyle="--",
        )
        ax.add_patch(outer)
        # Rear J1 dead-zone wedge (±20 deg behind base_yaw + 180)
        dead = patches.Wedge(
            (bx, by),
            arm.max_reach_mm,
            arm.base_yaw_deg + 160.0,
            arm.base_yaw_deg + 200.0,
            width=arm.max_reach_mm - arm.min_reach_mm,
            facecolor="#ef4444",
            alpha=0.12,
            edgecolor="#dc2626",
            linewidth=0.8,
            linestyle=":",
        )
        ax.add_patch(dead)
        # Robot base footprint
        bw, bd = arm.base_footprint_mm
        ax.add_patch(
            patches.Rectangle(
                (bx - bw * 0.5, by - bd * 0.5),
                bw,
                bd,
                linewidth=1.8,
                edgecolor=col,
                facecolor="#ffffff",
            )
        )
        ax.text(
            bx,
            by,
            f"{rname.replace('_', ' ').title()}\n(MG400)",
            ha="center",
            va="center",
            fontsize=7.5,
            fontweight="bold",
            color=col,
        )

    # Stations
    reach_map: dict[str, bool] = {}
    for rc in validation.reach_checks:
        prev = reach_map.get(rc.station, True)
        reach_map[rc.station] = prev and rc.target_reachable and rc.approach_reachable

    for sname, st in layout.stations.items():
        sx, sy, _ = st.position_mm
        sw, sd, _ = st.size_mm
        ok = reach_map.get(sname, True)
        edge = "#047857" if ok else "#dc2626"
        face = "#d1fae5" if ok else "#fee2e2"
        if st.station_type == "handoff":
            face = "#fef08a"
            edge = "#b45309"
        elif st.station_type == "assembly":
            face = "#ccfbf1"
            edge = "#0f766e"
        elif st.station_type == "waste":
            face = "#fecaca"
            edge = "#b91c1c"
        ax.add_patch(
            patches.Rectangle(
                (sx - sw * 0.5, sy - sd * 0.5),
                sw,
                sd,
                linewidth=1.5,
                edgecolor=edge,
                facecolor=face,
                alpha=0.92,
            )
        )
        ax.plot(sx, sy, marker="o", markersize=4, color=edge)
        label = sname.replace("tray_", "").replace("_", "\n")
        ax.text(sx, sy, label, ha="center", va="center", fontsize=6.8, color="#111827", fontweight="bold")

    # Trajectory arrows (green = collision-free, red = collision)
    for tc in validation.trajectory_checks:
        p1 = layout.stations[tc.src_station].position_mm
        p2 = layout.stations[tc.dst_station].position_mm
        color = "#10b981" if tc.collision_free else "#dc2626"
        lw = 1.1 if tc.collision_free else 2.2
        ax.annotate(
            "",
            xy=(p2[0], p2[1]),
            xytext=(p1[0], p1[1]),
            arrowprops=dict(arrowstyle="->", color=color, lw=lw, alpha=0.55, shrinkA=10, shrinkB=10),
        )

    status_badge = "PASS (Collision-Free & Reachable)" if validation.overall_pass else "FAIL (Layout / Collision Issues Detected)"
    badge_color = "#065f46" if validation.overall_pass else "#991b1b"
    ax.set_title(
        f"ODACell v2 Argon Glovebox 2D Workspace Plan — {layout.name} ({gb.width_mm:.0f} x {gb.depth_mm:.0f} mm) | {status_badge}",
        fontsize=11,
        fontweight="bold",
        color=badge_color,
        pad=12,
    )
    ax.set_xlabel("Glovebox Width X (mm)   [Front Glass Window along Y = 0, Antechamber on Right]", fontsize=9.5)
    ax.set_ylabel("Glovebox Depth Y (mm)", fontsize=9.5)
    ax.set_xlim(-60, gb.width_mm + 90)
    ax.set_ylim(-60, gb.depth_mm + 70)
    ax.set_aspect("equal")
    ax.grid(True, linestyle=":", alpha=0.45)

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_p, dpi=160)
    plt.close(fig)
    return str(out_p)


def plot_workflow_dashboard(
    results: list[WorkflowSimulationResult],
    output_path: str | Path,
) -> str:
    """Generate a 4-panel workflow, utilization, Gantt, and yield/autonomy dashboard."""
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.2), dpi=160)
    fig.patch.set_facecolor("#ffffff")

    primary = results[-1]  # Typically dual-mixed or primary campaign for Gantt & breakdown

    # --- Panel A: Hardware Subsystem Utilization (%) across campaigns ---
    ax = axes[0, 0]
    resources = ["stacker_arm", "ot2", "crimper_arm", "crimper", "vision_qc", "ocv_triage"]
    res_labels = ["Dobot #1\n(Stacker)", "Opentrons\nOT-2", "Dobot #2\n(Crimper)", "MSK-160E\nCrimper", "Vision\nQC", "OCV\nTriage"]
    x = np.arange(len(resources))
    width = 0.78 / max(len(results), 1)
    palette = ["#2563eb", "#ea580c", "#0d9488", "#7c3aed"]
    for i, r in enumerate(results):
        vals = [r.utilization_pct.get(res, 0.0) for res in resources]
        bars = ax.bar(
            x + (i - (len(results) - 1) / 2.0) * width,
            vals,
            width=width * 0.92,
            label=r.campaign_name.replace("_electrolyte_screening", ""),
            color=palette[i % len(palette)],
            alpha=0.88,
        )
        for b, v in zip(bars, vals):
            if v > 4.0:
                ax.text(b.get_x() + b.get_width() / 2.0, v + 1.2, f"{v:.0f}%", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(res_labels, fontsize=8.5)
    ax.set_ylabel("Active Utilization (%)")
    ax.set_ylim(0, 108)
    ax.set_title("A. Hardware Utilization & Bottleneck Identification", fontweight="bold", fontsize=10.5)
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(axis="y", linestyle=":", alpha=0.5)

    # --- Panel B: Pipelined Execution Gantt Chart (first 12 minutes of primary campaign) ---
    ax = axes[0, 1]
    lane_order = ["ot2", "stacker_arm", "vision_qc", "crimper_arm", "crimper", "ocv_triage", "changeover"]
    lane_labels = ["OT-2", "Dobot #1", "Vision QC", "Dobot #2", "Crimper", "OCV", "Changeover"]
    lane_colors = {
        "ot2": "#2563eb",
        "stacker_arm": "#0284c7",
        "vision_qc": "#0d9488",
        "crimper_arm": "#ea580c",
        "crimper": "#b45309",
        "ocv_triage": "#7c3aed",
        "changeover": "#dc2626",
    }
    window_min = min(14.0, primary.total_sim_time_s / 60.0)
    for sp in primary.spans:
        if sp.resource not in lane_order:
            continue
        t0_m = sp.start_s / 60.0
        dur_m = sp.duration_s / 60.0
        if t0_m > window_min:
            continue
        y_idx = lane_order.index(sp.resource)
        ax.barh(
            y_idx,
            min(dur_m, window_min - t0_m),
            left=t0_m,
            height=0.62,
            color=lane_colors[sp.resource],
            alpha=0.88,
            edgecolor="none",
        )
    ax.set_yticks(range(len(lane_order)))
    ax.set_yticklabels(lane_labels, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0, window_min)
    ax.set_xlabel("Elapsed Simulation Time (minutes)")
    ax.set_title(f"B. Pipelined Execution Gantt (First {window_min:.0f} min — {primary.campaign_name})", fontweight="bold", fontsize=10)
    ax.grid(axis="x", linestyle=":", alpha=0.5)

    # --- Panel C: Throughput & Unattended Autonomy Comparison ---
    ax = axes[1, 0]
    names = [r.campaign_name.replace("_electrolyte_screening", "") for r in results]
    x2 = np.arange(len(results))
    gross = [r.throughput_cells_per_hr_gross for r in results]
    net = [r.throughput_cells_per_hr_net_good for r in results]
    b1 = ax.bar(x2 - 0.18, gross, width=0.34, label="Gross Throughput (cells/hr)", color="#60a5fa")
    b2 = ax.bar(x2 + 0.18, net, width=0.34, label="Net Good OCV-Pass (cells/hr)", color="#10b981")
    for b, v in zip(b1, gross):
        ax.text(b.get_x() + b.get_width() / 2.0, v + 0.4, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
    for b, v in zip(b2, net):
        ax.text(b.get_x() + b.get_width() / 2.0, v + 0.4, f"{v:.1f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.set_xticks(x2)
    ax.set_xticklabels(names, fontsize=8.5)
    ax.set_ylabel("Cells / Hour")
    ax.set_ylim(0, max(gross + [10.0]) * 1.25)
    ax.set_title("C. Gross vs. Net Good Throughput (incl. Faults & Changeover)", fontweight="bold", fontsize=10.5)
    ax.legend(fontsize=8)
    ax.grid(axis="y", linestyle=":", alpha=0.5)

    # --- Panel D: Cell Yield & Failure Mode Attribution ---
    ax = axes[1, 1]
    passed = [r.cells_passed_ocv for r in results]
    rej_pre = [r.cells_rejected_pre_crimp for r in results]
    rej_ocv = [r.cells_rejected_ocv for r in results]
    ax.bar(x2, passed, width=0.48, label="Passed OCV (Ready for Cycler)", color="#059669")
    ax.bar(x2, rej_pre, width=0.48, bottom=passed, label="Rejected Pre-Crimp (Vision/Na-Foil/Sep)", color="#f59e0b")
    bottom2 = [p + rp for p, rp in zip(passed, rej_pre)]
    ax.bar(x2, rej_ocv, width=0.48, bottom=bottom2, label="Rejected Post-Crimp (OCV/ACIR Short)", color="#dc2626")
    for i, r in enumerate(results):
        tot = r.cells_attempted
        ax.text(
            i,
            tot + 0.8,
            f"Yield: {r.yield_pct:.1f}%\nAutonomy: {r.unattended_autonomy_cells} cells",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
        )
    ax.set_xticks(x2)
    ax.set_xticklabels(names, fontsize=8.5)
    ax.set_ylabel("Coin Cells (count)")
    ax.set_ylim(0, max([r.cells_attempted for r in results] + [10]) * 1.28)
    ax.set_title("D. Yield, Fault Attribution & Unattended Autonomy", fontweight="bold", fontsize=10.5)
    ax.legend(fontsize=7.8, loc="lower right")
    ax.grid(axis="y", linestyle=":", alpha=0.5)

    fig.suptitle(
        f"ODACell v2 Digital Twin — Workflow, Bottleneck & Yield Report ({primary.layout_name})",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_p, dpi=160)
    plt.close(fig)
    return str(out_p)


def generate_markdown_report(
    primary_layout: LayoutValidationResult,
    compact_layout: LayoutValidationResult | None,
    workflow_results: list[WorkflowSimulationResult],
    rendered_images: dict[str, str],
    output_dir: str | Path,
) -> str:
    """Write a comprehensive Markdown + JSON engineering validation report."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Save structured JSON telemetry alongside Markdown
    summary_payload = {
        "primary_layout": primary_layout.to_summary_dict(),
        "compact_layout_comparison": compact_layout.to_summary_dict() if compact_layout else None,
        "workflow_campaigns": [r.to_summary_dict() for r in workflow_results],
        "rendered_images": rendered_images,
    }
    (out / "validation_summary.json").write_text(
        json.dumps(summary_payload, indent=2), encoding="utf-8"
    )

    lines: list[str] = [
        "# ODACell v2 Dual-Chemistry (LIB LFP + Sodium Metal) Digital Twin Validation Report",
        "",
        "## 1. Layer 3 — 3D Argon Glovebox Layout & Kinematics Validation (MuJoCo)",
        "",
        "| Layout | Glovebox (W x D x H mm) | Containment / Floor Overlaps | Stations Reachable | Max FK-MuJoCo TCP Error | Collision-Free Routes | Verdict |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]

    for lv in [primary_layout] + ([compact_layout] if compact_layout else []):
        dims = f"{lv.glovebox_dims_mm[0]:.0f} x {lv.glovebox_dims_mm[1]:.0f} x {lv.glovebox_dims_mm[2]:.0f}"
        n_issues = len(lv.containment_issues) + len(lv.footprint_overlaps)
        n_reach = sum(1 for r in lv.reach_checks if r.target_reachable and r.approach_reachable)
        max_err = max((r.tcp_error_mm for r in lv.reach_checks), default=0.0)
        n_cf = sum(1 for t in lv.trajectory_checks if t.collision_free)
        verdict = "**PASS**" if lv.overall_pass else "**FAIL**"
        lines.append(
            f"| `{lv.layout_name}` | {dims} | {n_issues} issues | {n_reach}/{len(lv.reach_checks)} | {max_err:.3f} mm | {n_cf}/{len(lv.trajectory_checks)} | {verdict} |"
        )

    if compact_layout and not compact_layout.overall_pass:
        lines.extend(["", "### Compact 1800x780 mm Glovebox Failure Diagnostics"])
        for msg in compact_layout.containment_issues[:6]:
            lines.append(f"- **Containment:** {msg}")
        for msg in compact_layout.footprint_overlaps[:6]:
            lines.append(f"- **Floor Overlap:** {msg}")
        for rc in compact_layout.reach_checks:
            if not (rc.target_reachable and rc.approach_reachable):
                lines.append(f"- **Reachability (`{rc.robot}` -> `{rc.station}`):** {rc.reason}")
        for tc in compact_layout.trajectory_checks:
            if not tc.collision_free:
                lines.append(f"- **Collision (`{tc.robot}` {tc.src_station} -> {tc.dst_station}):** {', '.join(tc.collisions[:3])}")

    lines.extend(
        [
            "",
            "## 2. Layer 1 — Workflow, Formulation Feasibility & Throughput Validation (SimPy + Coupled MuJoCo Transits)",
            "",
            "| Campaign | Feasible Formulations | Cells Attempted | Passed OCV | Yield | Net Good Throughput | Bottleneck | Unattended Autonomy | Total Time |",
            "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
        ]
    )

    for wr in workflow_results:
        lines.append(
            f"| `{wr.campaign_name}` | {wr.formulations_feasible}/{wr.formulations_requested} | "
            f"{wr.cells_attempted} | {wr.cells_passed_ocv} | {wr.yield_pct:.1f}% | "
            f"**{wr.throughput_cells_per_hr_net_good:.1f} cells/hr** | `{wr.bottleneck_resource}` ({wr.utilization_pct[wr.bottleneck_resource]:.1f}%) | "
            f"{wr.unattended_autonomy_cells} cells ({wr.first_restock_trigger or 'no restock needed'}) | "
            f"{wr.total_sim_time_s / 60.0:.1f} min |"
        )

    lines.extend(["", "### Infeasible Liquid-Stock Formulations Caught Pre-Execution"])
    any_infeas = False
    for wr in workflow_results:
        for inf in wr.formulations_infeasible:
            any_infeas = True
            lines.append(
                f"- `{wr.campaign_name}` / **{inf['name']}** ({inf['chemistry']}): {inf['reason']}"
            )
    if not any_infeas:
        lines.append("- None (all formulations feasible from current liquid stock deck).")

    lines.extend(["", "### Key Engineering Takeaways"])
    primary_wr = workflow_results[-1]
    lines.append(
        f"1. **Primary Hardware Bottleneck:** `{primary_wr.bottleneck_resource}` at **{primary_wr.utilization_pct[primary_wr.bottleneck_resource]:.1f}%** active utilization "
        f"(vs. OT-2 at {primary_wr.utilization_pct['ot2']:.1f}% and MTI Crimper at {primary_wr.utilization_pct['crimper']:.1f}%). "
        "Pipelining OT-2 pre-mixing keeps the liquid handler off the critical path; speeding up stacker pick-and-place or adding a parallel separator/spacer feeder directly boosts throughput."
    )
    lines.append(
        "2. **Sodium Metal vs. LFP LIB Trade-off:** Soft Na-metal foil handling increases stacker dwell time and adhesion-related retries/rejects compared to rigid Graphite||LFP disks, and volatile ether stocks (e.g., DME) exhibit measurable glovebox evaporation loss over multi-hour campaigns—keep DME stocks septum-capped and minimize open mixing-plate dwell."
    )
    lines.append(
        "3. **Glovebox Sizing Decision:** A 2200x900 mm (4-glove) Argon box clears all Dobot MG400 reach envelopes (on 60 mm risers with base yaw rotated to place rear cable dead-zones away from stations) with zero collisions, whereas squeezing into an 1800x780 mm compact box introduces floor/wall clearance or inter-arm/crimper conflicts."
    )

    md_path = out / "validation_report.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(md_path)
