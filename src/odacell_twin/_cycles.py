"""Standalone Blender background script. The input is a snapshot of MuJoCo geoms in metres."""

import json
import math
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Matrix, Vector

scene = bpy.context.scene
materials = {}


def finish(name, color):
    """Map the MJCF display palette to lab finishes, keeping the model's accent colors."""
    rgb = tuple(round(c, 3) for c in color[:3])
    metal, roughness, glow = 0, 0.38, 0
    if name.endswith(("_led", "light_strip")):
        glow = 3
    elif any(
        s in name
        for s in (
            "_disk_",
            "cell_",
            "jig_anode",
            "bolt_",
            "piston",
            "shaft",
            "_flange",
            "pocket",
            "jig_stop",
            "jig_cr2032",
        )
    ):
        metal, roughness = 0.86, 0.25
    elif name.startswith("gb_wall") or name == "glovebox_floor":
        metal, roughness = 0.58, 0.43
    elif rgb in {(0.68, 0.73, 0.78), (0.84, 0.87, 0.9)} or name.endswith(("_riser", "_pedestal")):
        metal, roughness = 0.75, 0.31
    elif "arm_" in name or "_tray" in name or "crimper" in name:
        metal, roughness = 0.19, 0.29
    key = rgb, metal, roughness, glow
    if key not in materials:
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        linear = (*(c**2.2 for c in rgb), 1)
        bsdf.inputs["Base Color"].default_value = linear
        bsdf.inputs["Metallic"].default_value = metal
        bsdf.inputs["Roughness"].default_value = roughness
        if metal > 0.5:
            # Fine variation breaks up perfectly uniform machined reflections.
            nodes, links = mat.node_tree.nodes, mat.node_tree.links
            tex = nodes.new("ShaderNodeTexCoord")
            grain = nodes.new("ShaderNodeTexNoise")
            grain.inputs["Scale"].default_value = 1800
            grain.inputs["Detail"].default_value = 2
            bump = nodes.new("ShaderNodeBump")
            bump.inputs["Strength"].default_value = 0.18
            bump.inputs["Distance"].default_value = 0.00004
            links.new(tex.outputs["Object"], grain.inputs["Vector"])
            links.new(grain.outputs["Fac"], bump.inputs["Height"])
            links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
        if glow:
            bsdf.inputs["Emission Color"].default_value = linear
            bsdf.inputs["Emission Strength"].default_value = glow
        if color[3] < 0.5:
            bsdf.inputs["Transmission Weight"].default_value = 0.93
            bsdf.inputs["Roughness"].default_value = 0.08
        materials[key] = mat
    return materials[key]


def solid(name, kind, size, color):
    # Model-space dimensions before bevelling keep fillets circular on long thin parts.
    bm = bmesh.new()
    if kind == "box":
        bmesh.ops.create_cube(bm, size=2, matrix=Matrix.Diagonal((*size, 1)))
        radius = min(size) * 0.15
    else:
        r, half, _ = size
        bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=64, radius1=r, radius2=r, depth=2 * half)
        for face in bm.faces:
            face.smooth = len(face.verts) == 4
        radius = min(r, half) * 0.13
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    scene.collection.objects.link(obj)
    obj.data.materials.append(finish(name, color))
    bevel = obj.modifiers.new("Edge radius", "BEVEL")
    bevel.width = min(0.009 if "_arm_" in name else 0.004, radius)
    bevel.segments = 4
    bevel.harden_normals = True
    return obj


def label(obj, text, pos, height, front=False, ink=(0.1, 0.15, 0.21)):
    curve = bpy.data.curves.new(text, "FONT")
    curve.body = text
    curve.size = height
    curve.align_x = "CENTER"
    curve.align_y = "CENTER"
    curve.materials.append(finish("ink", (*ink, 1)))
    letters = bpy.data.objects.new(text, curve)
    scene.collection.objects.link(letters)
    letters.parent = obj
    letters.location = pos
    if front:
        letters.rotation_euler.x = math.pi / 2


def markings(obj, size):
    x, y, z = size
    if obj.name == "ot2_fascia":
        label(obj, "opentrons   /   OT-2", (-x + 0.155, -y - 0.0001, 0), 0.029, True)
    elif obj.name == "crimper_display":
        label(obj, "MSK-160E", (0, -y - 0.0001, 0), 0.011, True, (0.39, 0.91, 0.98))
    elif obj.name == "jig_face":
        label(obj, "CR2032    /    VISION", (0, -0.031, z + 0.00005), 0.0037)
        label(obj, "01", (0, 0.031, z + 0.00005), 0.005)
    elif obj.name.endswith("_arm_base"):
        label(obj, "MG400", (0, -0.073, z + 0.0001), 0.014)
    elif obj.name.endswith("_tray"):
        text = {
            "tray_anodes_na_li_tray": "ANODES",
            "tray_spacers_springs_caps_tray": "HARDWARE",
            "tray_cases_cathodes_tray": "CATHODES",
            "tray_separators_tray": "SEPARATORS",
            "assembly_vision_jig_tray": "ASSEMBLY",
            "output_tray_finished_tray": "OUTPUT",
            "ocv_triage_station_tray": "OCV",
            "reject_bin_post_crimp_tray": "REJECT",
            "reject_chute_pre_crimp_tray": "REJECT",
        }.get(obj.name)
        if text:
            label(obj, text, (0, -y - 0.0001, 0), 0.011, True, (0.98, 0.99, 1))


def softbox(pos, target, width, length, watts, tint):
    data = bpy.data.lights.new("Softbox", "AREA")
    data.shape = "RECTANGLE"
    data.size, data.size_y = width, length
    data.energy, data.color = watts, tint
    obj = bpy.data.objects.new(data.name, data)
    scene.collection.objects.link(obj)
    obj.location = pos
    obj.rotation_euler = (Vector(target) - Vector(pos)).to_track_quat("-Z", "Y").to_euler()


def pose(obj, transform):
    pos, rotation = transform
    obj.matrix_world = Matrix.Translation(pos) @ Matrix([rotation[i : i + 3] for i in (0, 3, 6)]).to_4x4()


def render(job):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    global scene
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = job["samples"]
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 6
    scene.render.use_persistent_data = True
    scene.render.resolution_x, scene.render.resolution_y = job["resolution"]
    scene.render.resolution_percentage = 100
    scene.render.image_settings.color_mode = "RGB"
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.world = bpy.data.worlds.new("Studio")
    scene.world.color = (0.45, 0.52, 0.62)
    objects = {}
    for name, kind, size, color in job["geoms"]:
        obj = solid(name, kind, size, color)
        objects[name] = obj
        markings(obj, size)
    softbox((0.3, -0.75, 2.4), (1, 0.4, 0.2), 2.4, 1.1, 130, (1, 0.94, 0.88))
    softbox((2.6, 0.5, 1.7), (1, 0.3, 0.15), 1.8, 0.55, 72, (0.82, 0.92, 1))
    softbox((1.15, 0.78, 0.87), (1.15, 0.1, 0.1), 1.95, 0.09, 18, (0.9, 0.96, 1))
    solid("Studio floor", "box", (50, 50, 0.01), (0.77, 0.8, 0.84, 1)).location.z = -0.031
    cam = bpy.data.cameras.new("Inspection")
    cam.clip_start = 0.001
    cam.sensor_fit = "VERTICAL"
    scene.camera = bpy.data.objects.new(cam.name, cam)
    scene.collection.objects.link(scene.camera)
    for frame in job["frames"]:
        for name, transform in frame["changes"].items():
            pose(objects[name], transform)
            objects[name].hide_render = transform[0][2] < -0.02
        pose(scene.camera, frame["pose"])
        cam.lens = cam.sensor_height / (2 * math.tan(math.radians(frame["fovy"]) / 2))
        scene.render.filepath = frame["file"]
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    render(json.loads(Path(sys.argv[-1]).read_text()))
