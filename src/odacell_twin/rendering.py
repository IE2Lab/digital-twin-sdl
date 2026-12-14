"""Render named MuJoCo cameras with the same poses in every backend."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import tempfile
import warnings
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image


def _blender_path():
    mac_app = Path("/Applications/Blender.app/Contents/MacOS/Blender")
    return shutil.which("blender") or (str(mac_app) if mac_app.is_file() else None)


def _cycles(executable, model, data, cameras, width, height, update):
    """Submit a batch in one isolated Blender process, sending only changed poses after frame 0."""
    geoms = []
    visible = np.flatnonzero(model.geom_rgba[:, 3] > 0)
    kind = {int(mujoco.mjtGeom.mjGEOM_BOX): "box", int(mujoco.mjtGeom.mjGEOM_CYLINDER): "cylinder"}
    for i in visible:
        geoms.append(
            (
                model.geom(i).name,
                kind[model.geom_type[i]],
                model.geom_size[i].tolist(),
                model.geom_rgba[i].tolist(),
            )
        )
    with tempfile.TemporaryDirectory() as tmp:
        frames = []
        previous = {}
        for index, camera in enumerate(cameras):
            if update:
                update(index)
            changes = {}
            for i, (name, *_) in zip(visible, geoms):
                transform = (data.geom_xpos[i].tolist(), data.geom_xmat[i].tolist())
                if previous.get(name) != transform:
                    changes[name] = previous[name] = transform
            cid = model.camera(camera).id
            frames.append(
                dict(
                    file=str(Path(tmp) / f"{index}.png"),
                    changes=changes,
                    pose=[data.cam_xpos[cid].tolist(), data.cam_xmat[cid].tolist()],
                    fovy=float(model.cam_fovy[cid]),
                )
            )
        path = Path(tmp) / "scene.json"
        path.write_text(
            json.dumps(dict(geoms=geoms, frames=frames, resolution=[width, height], samples=6 if update else 32))
        )
        script = Path(__file__).with_name("_cycles.py")
        proc = subprocess.run(
            [
                executable,
                "-b",
                "--factory-startup",
                "--python-exit-code",
                "1",
                "--python",
                str(script),
                "--",
                str(path),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        if proc.returncode:
            raise RuntimeError(f"Blender failed ({proc.returncode}): {proc.stdout[-1500:]}")
        images = []
        for frame in frames:
            with Image.open(frame["file"]) as image:
                images.append(image.convert("RGB"))
        return images


def render_frames(model, data, cameras, width, height, backend="auto", update=None):
    """Prefer Cycles for stills and interactive-speed MuJoCo for animations."""
    if backend not in ("auto", "blender", "mujoco", "cpu"):
        raise ValueError(f"Unknown renderer {backend}")
    if backend == "blender" or (backend == "auto" and update is None):
        blender = _blender_path()
        if blender:
            try:
                return _cycles(blender, model, data, cameras, width, height, update)
            except (OSError, RuntimeError) as exc:
                if backend == "blender":
                    raise
                warnings.warn(f"{exc}. Falling back to MuJoCo.")
        elif backend == "blender":
            raise FileNotFoundError("Install Blender or put blender on PATH.")
    renderer = None
    if backend != "cpu":
        try:
            renderer = mujoco.Renderer(model, height=height, width=width)
        except Exception as exc:
            if backend == "mujoco":
                raise
            warnings.warn(f"OpenGL unavailable ({exc}). Using CPU ray casting.")
    images = []
    try:
        for i, camera in enumerate(cameras):
            if update:
                update(i)
            if renderer is None:
                images.append(_raycast(model, data, camera, width, height))
            else:
                renderer.update_scene(data, camera=camera)
                images.append(Image.fromarray(renderer.render()))
    finally:
        if renderer is not None:
            renderer.close()
    return images


def _raycast(model, data, camera, width, height):
    """Headless pinhole renderer. Trace against the oriented MJCF solids, including their caps."""
    cid = model.camera(camera).id
    eye = data.cam_xpos[cid]
    rotation = data.cam_xmat[cid].reshape(3, 3)
    focal = 0.5 * height / math.tan(math.radians(model.cam_fovy[cid]) / 2)
    image = np.empty((height, width, 3), dtype=np.uint8)
    light = np.array([-0.36, -0.48, 0.8])
    # Bound memory for high resolution renders. Older MuJoCo bindings return no normals.
    for start in range(0, height, 64):
        rows = image[start : start + 64]
        count = rows.shape[0] * width
        y, x = np.mgrid[start : start + len(rows), :width]
        rays = np.stack((x + 0.5 - width / 2, height / 2 - y - 0.5, np.full_like(x, -focal, dtype=float)), axis=-1)
        rays = rays.reshape(-1, 3) @ rotation.T
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        ids = np.empty(count, dtype=np.int32)
        distance = np.empty(count)
        normals = np.empty_like(rays)
        args = (model, data, eye, rays.ravel(), None, True, -1, ids, distance)
        if "normal:" in (mujoco.mj_multiRay.__doc__ or ""):
            mujoco.mj_multiRay(*args, normals.ravel(), count, 20.0)
        else:
            mujoco.mj_multiRay(*args, count, 20.0)
            # Determine the nearest face in local coordinates for the 3.x API.
            rot = data.geom_xmat[ids].reshape(-1, 3, 3)
            point = eye + rays * distance[:, None] - data.geom_xpos[ids]
            local = np.einsum("ni,nij->nj", point, rot)
            size = model.geom_size[ids]
            axis = np.argmax(abs(local) - size, axis=1)
            n = np.eye(3)[axis] * np.sign(local)
            cylinder = model.geom_type[ids] == int(mujoco.mjtGeom.mjGEOM_CYLINDER)
            wall = cylinder & (abs(local[:, 2]) < size[:, 1] - 1e-7)
            n[cylinder] = 0
            n[cylinder, 2] = np.sign(local[cylinder, 2])
            n[wall, :2] = local[wall, :2] / size[wall, :1]
            n[wall, 2] = 0
            normals[:] = np.einsum("nij,nj->ni", rot, n)
        hit = ids >= 0
        rows[:] = [221, 228, 234]
        n = normals[hit]
        diffuse = 0.52 + 0.51 * np.maximum(n @ light, 0) + 0.17 * np.maximum(n[:, 0], 0)
        half = light - rays[hit]
        half /= np.linalg.norm(half, axis=1, keepdims=True)
        spec = 0.22 * np.maximum((n * half).sum(axis=1), 0) ** 28
        rgb = model.geom_rgba[ids[hit], :3] * diffuse[:, None] + spec[:, None]
        rows.reshape(-1, 3)[hit] = np.clip(rgb * 255, 0, 255).astype(np.uint8)
    return Image.fromarray(image)
