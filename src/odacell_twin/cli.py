"""CLI entrypoint for the ODACell v2 Dual-Chemistry Digital Twin."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import mujoco.viewer

from odacell_twin.animator import export_animation, prepare_animator, run_live_animation
from odacell_twin.layout_validator import render_layout_views, validate_layout_and_kinematics
from odacell_twin.models import LayoutConfig
from odacell_twin.mujoco_scene import compile_mujoco_model
from odacell_twin.reporting import (
    generate_markdown_report,
    plot_2d_workspace_reachability,
    plot_workflow_dashboard,
)
from odacell_twin.workflow_sim import run_workflow_simulation


def _default_root() -> Path:
    return Path.cwd()


def cmd_validate_layout(args: argparse.Namespace) -> None:
    layout = LayoutConfig.from_yaml(args.layout)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res = validate_layout_and_kinematics(layout, save_xml_path=out_dir / f"{layout.name}.xml")
    plan_png = plot_2d_workspace_reachability(layout, res, out_dir / f"{layout.name}_2d_plan.png")
    rendered = render_layout_views(layout, out_dir, backend=args.renderer) if args.render else {}
    print(json.dumps(res.to_summary_dict(), indent=2))
    print(f"\nSaved 2D workspace plan -> {plan_png}")
    if rendered:
        for k, v in rendered.items():
            print(f"Rendered MuJoCo view [{k}] -> {v}")


def cmd_run_workflow(args: argparse.Namespace) -> None:
    layout = LayoutConfig.from_yaml(args.layout)
    # Couple Layer 3 MuJoCo kinematic transit times directly into Layer 1 SimPy!
    layout_val = validate_layout_and_kinematics(layout)
    wf = run_workflow_simulation(
        layout=layout,
        campaign_path=args.campaign,
        kinematic_transit_s=layout_val.kinematic_transit_s,
        seed=args.seed,
        enable_faults=not args.no_faults,
    )
    print(json.dumps(wf.to_summary_dict(), indent=2))


def cmd_run_all(args: argparse.Namespace) -> None:
    root = _default_root()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    primary_layout_cfg = LayoutConfig.from_yaml(args.layout)
    primary_val = validate_layout_and_kinematics(
        primary_layout_cfg, save_xml_path=out_dir / f"{primary_layout_cfg.name}.xml"
    )
    rendered = render_layout_views(primary_layout_cfg, out_dir, backend=args.renderer)
    rendered["2d_plan_primary"] = plot_2d_workspace_reachability(
        primary_layout_cfg, primary_val, out_dir / f"{primary_layout_cfg.name}_2d_plan.png"
    )

    compact_val = None
    compact_path = root / "configs" / "glovebox_compact_1800.yaml"
    if compact_path.exists():
        compact_cfg = LayoutConfig.from_yaml(compact_path)
        compact_val = validate_layout_and_kinematics(
            compact_cfg, save_xml_path=out_dir / f"{compact_cfg.name}.xml"
        )
        rendered["2d_plan_compact"] = plot_2d_workspace_reachability(
            compact_cfg, compact_val, out_dir / f"{compact_cfg.name}_2d_plan.png"
        )

    campaigns = [
        root / "configs" / "campaign_lfp_lib.yaml",
        root / "configs" / "campaign_smb_na.yaml",
        root / "configs" / "campaign_dual_mixed.yaml",
    ]
    wf_results = [
        run_workflow_simulation(
            layout=primary_layout_cfg,
            campaign_path=cpath,
            kinematic_transit_s=primary_val.kinematic_transit_s,
            seed=args.seed,
        )
        for cpath in campaigns
        if cpath.exists()
    ]

    rendered["workflow_dashboard"] = plot_workflow_dashboard(
        wf_results, out_dir / "workflow_dashboard.png"
    )
    report_md = generate_markdown_report(
        primary_layout=primary_val,
        compact_layout=compact_val,
        workflow_results=wf_results,
        rendered_images=rendered,
        output_dir=out_dir,
    )

    print(f"=== Full Digital Twin Validation Complete ===")
    print(f"Primary Layout ({primary_val.layout_name}): {'PASS' if primary_val.overall_pass else 'FAIL'}")
    if compact_val:
        print(f"Compact Layout ({compact_val.layout_name}): {'PASS' if compact_val.overall_pass else 'FAIL'}")
    for wr in wf_results:
        print(
            f"Campaign {wr.campaign_name}: {wr.cells_passed_ocv}/{wr.cells_attempted} good "
            f"({wr.yield_pct:.1f}% yield), {wr.throughput_cells_per_hr_net_good:.1f} good cells/hr, "
            f"bottleneck={wr.bottleneck_resource} ({wr.utilization_pct[wr.bottleneck_resource]:.1f}%)"
        )
    print(f"Report written -> {report_md}")


def cmd_viewer(args: argparse.Namespace) -> None:
    layout = LayoutConfig.from_yaml(args.layout)
    model, data, _ = compile_mujoco_model(layout)
    print(f"Launching interactive MuJoCo 3D viewer for {layout.name}...")
    mujoco.viewer.launch(model, data)


def cmd_animate(args: argparse.Namespace) -> None:
    animator = prepare_animator(
        layout_path=args.layout,
        campaign_path=args.campaign,
        seed=args.seed,
    )
    if args.export:
        out_path = export_animation(
            animator=animator,
            output_path=args.export,
            speed_x=args.speed,
            fps=args.fps,
            start_s=args.start_s,
            duration_s=args.duration_s if args.duration_s is not None else 180.0,
            camera=args.camera,
            backend=args.renderer,
        )
        print(f"Exported animated 3D workflow -> {out_path}")
    else:
        run_live_animation(
            animator=animator,
            speed_x=args.speed,
            start_s=args.start_s,
            duration_s=args.duration_s,
            loop=args.loop,
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="odacell-twin",
        description="ODACell v2 Dual-Chemistry (LIB LFP + Sodium Metal) Digital Twin CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_val = sub.add_parser("validate-layout", help="Validate 3D glovebox layout, IK, and MuJoCo collisions")
    p_val.add_argument("--layout", default="configs/glovebox_layout.yaml")
    p_val.add_argument("--output-dir", default="outputs")
    p_val.add_argument("--render", action="store_true", help="Render 3D MuJoCo camera views")
    p_val.set_defaults(func=cmd_validate_layout)

    p_wf = sub.add_parser("run-workflow", help="Run coupled SimPy workflow & throughput simulation")
    p_wf.add_argument("--layout", default="configs/glovebox_layout.yaml")
    p_wf.add_argument("--campaign", default="configs/campaign_dual_mixed.yaml")
    p_wf.add_argument("--seed", type=int, default=42)
    p_wf.add_argument("--no-faults", action="store_true")
    p_wf.set_defaults(func=cmd_run_workflow)

    p_all = sub.add_parser("run-all", help="Run full Layer 3 + Layer 1 coupled validation suite & reports")
    p_all.add_argument("--layout", default="configs/glovebox_layout.yaml")
    p_all.add_argument("--output-dir", default="outputs")
    p_all.add_argument("--seed", type=int, default=42)
    p_all.set_defaults(func=cmd_run_all)

    p_view = sub.add_parser("viewer", help="Open static interactive 3D MuJoCo viewer for the glovebox")
    p_view.add_argument("--layout", default="configs/glovebox_layout.yaml")
    p_view.set_defaults(func=cmd_viewer)

    p_anim = sub.add_parser(
        "animate",
        help="Play live interactive 3D workflow animation in MuJoCo (or export GIF/MP4)",
    )
    p_anim.add_argument("--layout", default="configs/glovebox_layout.yaml")
    p_anim.add_argument("--campaign", default="configs/campaign_dual_mixed.yaml")
    p_anim.add_argument("--speed", type=float, default=5.0, help="Playback speed multiplier (e.g. 1.0, 5.0, 12.0)")
    p_anim.add_argument("--start-s", type=float, default=0.0, help="Simulation start time in seconds")
    p_anim.add_argument("--duration-s", type=float, default=None, help="Simulated duration in seconds to play/export")
    p_anim.add_argument("--seed", type=int, default=42)
    p_anim.add_argument("--loop", action="store_true", help="Loop live playback continuously")
    p_anim.add_argument(
        "--export",
        default=None,
        help="Export animation to .gif (or .mp4 if ffmpeg installed) instead of launching live window",
    )
    p_anim.add_argument("--fps", type=int, default=12, help="Frames per second for exported GIF/MP4")
    p_anim.add_argument(
        "--camera",
        default="iso_overview",
        choices=["iso_overview", "top_down_layout", "handoff_closeup", "vision_qc_cam"],
        help="Camera angle for exported animation",
    )
    p_anim.set_defaults(func=cmd_animate)

    for command in (p_val, p_all, p_anim):
        command.add_argument(
            "--renderer",
            choices=["auto", "blender", "mujoco", "cpu"],
            default="auto",
            help="Auto prefers Blender for stills and native MuJoCo for animation. CPU needs no OpenGL.",
        )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
