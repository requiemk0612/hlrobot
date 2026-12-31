"""Re-photograph real MuJoCo samples. No interpolated poses or simulation edits.

The edit list is for the verified test3 #11 replay. Only 'choice' shows a
separate, explicitly labelled pair of training runs. Angles are in degrees.
"""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("LP_NUM_THREADS", "1")
import argparse
import math
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image

from hl.experiment import digest
from hl.scene import ROOT, add

from .compare import observe
from .course import Course, point
from .display import TRACK, place, scene_model
from .experiment import read
from .render import load

FPS = 30
# Clip name, out point on the timeline, first and last simulation seconds.
CUTS = [
    ("hero", 2, 19.10, 20.84),
    ("start", 4.5, 0, 5.8),
    ("crank", 5.5, 13.055, 14.055),
    ("speed", 8, 18.45, 21.65),
    ("left", 12, 31.12, 45.89),
    ("pad", 14, 50.57, 56.67),
    ("sweep", 16, 59.55, 65.15),
    ("choice", 20, 50.78, 55.56),
    ("hill", 22, 97.79, 98.65),
    ("ledge", 24.5, 111.89, 113.30),
    ("drop", 26, 114.54, 116.54),
    ("right", 29.5, 122.48, 136.92),
    ("single", 32, 142.98, 147.70),
    ("stop", 34, 163.54, 169.35),
    ("end", 36, 169.35, 172.04),
]


def edit():
    shots = []
    for name, end, lo, hi in CUTS:
        n = round(end * FPS) - len(shots)
        for j in range(n):
            u = j / (n - 1)
            shots.append((name, u, round((lo + (hi - lo) * u) * 1000)))
    return shots


def look(root):
    """Visual materials only. Leave all geometry at its simulated location."""
    asset = root.find("asset")
    world = root.find("worldbody")
    add(
        asset,
        "texture",
        name="grain",
        type="2d",
        builtin="flat",
        width=384,
        height=384,
        rgb1=[0.94, 0.95, 0.94],
        mark="random",
        random=0.13,
        markrgb=[0.75, 0.77, 0.77],
    )
    add(
        asset,
        "material",
        name="road",
        texture="grain",
        texuniform="true",
        texrepeat=[0.35, 0.35],
        specular=0.035,
        shininess=0.12,
    )
    for geom in world.iter("geom"):
        rgb = geom.get("rgba")
        if rgb == TRACK:
            geom.set("material", "road")
            geom.set("rgba", ".32 .365 .375 1")
        elif rgb in (".05 .60 .50 1", ".015 .66 .57 1"):
            geom.set("rgba", ".74 .96 .035 1")
        elif geom.get("name") == "ground":
            geom.set("rgba", ".36 .49 .29 1")
        elif rgb == ".91 .79 .53 1":
            geom.set("rgba", ".99 .86 .50 1")
    root.find("visual/quality").set("shadowsize", "2048")
    root.find("visual/headlight").attrib.update(
        ambient=".40 .44 .50", diffuse=".44 .46 .50", specular=".15 .15 .16"
    )
    root.find("visual/map").attrib.update(
        fogstart="1.95", fogend="8.1", shadowclip="2.1"
    )
    root.find("visual/rgba").set("fog", ".72 .84 .90 1")
    world.find("light").attrib.update(dir=".49 -.62 -1", diffuse=".74 .68 .56")


def lens(name, u, s, t, i, grid, common):
    a = t[i]
    h = math.degrees(a.heading)
    x, y = a.x, a.y
    az, el, d, lead, z, offset = 95, -12, 3.0, 0.25, 0.63, 0.0
    ease = u * u * (3 - 2 * u)
    if name == "hero":
        az, el, d, lead, z, offset = (
            144 - 50 * ease,
            -6 - 5 * u,
            2.96 - 0.32 * u,
            0.13,
            0.655,
            -0.50,
        )
    elif name == "start":
        az, el, d, lead, z, offset = (
            -110 + 40 * ease,
            -17 + 8 * u,
            3.42 - 0.25 * u,
            0.23,
            0.66,
            -0.16,
        )
    elif name == "crank":
        az, el, d, lead, z = 87 + 18 * u, -12, 1.49 - 0.25 * u, 0.325, 0.34
    elif name == "speed":
        az, el, d, lead, z = (
            76 - 37 * ease,
            -8 - 10 * ease,
            2.90 + 0.95 * ease,
            0.28,
            0.62,
        )
    elif name in ("left", "right"):
        left = name == "left"
        az = math.degrees(s.angle) * 0.5 + (90 if left else -90)
        el = -56 - 17 * ease if left else -81 + 42 * ease
        d = 7.4 + 2.9 * math.sin(u * math.pi) if left else 10.8 - 4.1 * ease
        lead, z = 0.68, 0.28
    elif name in ("pad", "sweep"):
        az = math.degrees(s.angle) + (
            7 - 9 * ease if name == "pad" else -14 + 19 * ease
        )
        el = -23 - 19 * ease if name == "pad" else -23 - 10 * ease
        d = 6.8 - 1.65 * ease if name == "pad" else 7.7 - 2.0 * ease
        lead, z = 1.48 - 0.74 * ease, 0.4
    elif name == "choice":
        az = math.degrees(s.angle)
        x, y, _ = point(grid, common, s.obstacles[0][1] * (0.6 + 0.4 * ease))
        el, d, lead, z = -27 - 36 * ease, 8.0 - 2.42 * ease, 1.55 - 1.13 * ease, 0.38
    elif name == "hill":
        az, el, d, lead, z = h - 24 + 11 * ease, -13, 3.78, 0.74, 0.64
    elif name == "ledge":
        az, el, d, lead, z = (
            h + 83 + 9 * ease,
            -6.5,
            2.02 + 0.64 * ease,
            0.48 - 0.48 * ease,
            0.415 + 0.15 * ease,
        )
    elif name == "drop":
        az, el, d, lead, z = h + 123 + 24 * ease, -9 - 5 * ease, 3.32, 0.20, 0.55
    elif name == "single":
        az, el, d, lead, z = 66 + 28 * ease, -11, 3.12 - 0.47 * ease, 0.30, 0.62
    elif name == "stop":
        az, el, d, lead, z, offset = (
            -65 - 21 * ease,
            -17 + 7 * ease,
            3.30,
            0.20,
            0.69,
            -0.30 * ease,
        )
    elif name == "end":
        az, el, d, lead, z, offset = (
            -86 - 43 * ease,
            -10,
            3.30 + 0.30 * ease,
            0.20,
            0.69,
            -0.45 - 0.40 * ease,
        )
    alpha = math.radians(az)
    camera = mj.MjvCamera()
    camera.type = mj.mjtCamera.mjCAMERA_FREE
    camera.azimuth, camera.elevation, camera.distance = az, el, d
    camera.lookat[:] = [
        x + lead * math.cos(a.heading) + offset * math.sin(alpha),
        y + lead * math.sin(a.heading) - offset * math.cos(alpha),
        a.z + z,
    ]
    return camera


def line(scene, p, q, kind, r, color):
    geom = scene.geoms[scene.ngeom]
    mj.mjv_initGeom(
        geom,
        kind,
        np.zeros(3),
        np.zeros(3),
        np.eye(3).ravel(),
        np.array(color, np.float32),
    )
    mj.mjv_connector(geom, kind, r, np.array(p), np.array(q))
    scene.ngeom += 1


def annotate(scene, name, t, i, d):
    a = t[i]
    if name in ("left", "right"):
        # A tail drawn through the measured chassis path, under the bicycle.
        first = max(i - 4600, 0)
        for j in range(first, i - 185, 60):
            k = j + 60
            line(
                scene,
                [t.x[j], t.y[j], 0.013],
                [t.x[k], t.y[k], 0.013],
                mj.mjtGeom.mjGEOM_CAPSULE,
                0.033,
                [0.79, 0.99, 0.055, 0.89],
            )
    if name == "hill" and a.push:
        anchor = d.xpos[16].copy()
        normal = np.array([-math.sin(a.heading), math.cos(a.heading), 0]) * np.sign(
            a.push
        )
        line(
            scene,
            anchor - normal * 0.96,
            anchor - normal * 0.17,
            mj.mjtGeom.mjGEOM_ARROW,
            0.046,
            [1, 0.28, 0.015, 1],
        )


def prepare(archive):
    global primary, pair
    s, t, q = load(archive)
    row = read(ROOT / "trail_evidence/test3/results.jsonl")[11]
    if s.seed != row["seed"] or digest(memoryview(t).cast("B")) != row["trace_sha256"]:
        raise ValueError("Use the verified test3 #11 replay")
    primary = (s, t, q, None)
    dev = Course(**read(ROOT / "trail_evidence/transfer/scenarios.jsonl")[0]["course"])
    pair = []
    for side in (1, -1):
        tt, poses, signals, _ = observe(dev, side, "transfer")
        pair.append((dev, tt, poses, signals))
    np.testing.assert_array_equal(pair[0][1][:47727], pair[1][1][:47727])


def render(job):
    folder, frames, w, h = job
    shots = edit()
    dual = shots[frames[0]][0] == "choice"
    for j, (s, t, q, signals) in enumerate(pair if dual else [primary]):
        width = w // 2 if dual else w
        grid = s.grid()
        m = scene_model(s, width, h, style=look)
        d = mj.MjData(m)
        with mj.Renderer(m, h, width, max_geom=4500) as view:
            for k in frames:
                name, u, i = shots[k]
                station = (
                    (pair[0][1].station[i] + pair[1][1].station[i]) / 2 if dual else 0.0
                )
                place(m, d, s, grid, q[i], t[i], signal_offsets=signals)
                view.update_scene(d, camera=lens(name, u, s, t, i, grid, station))
                annotate(view.scene, name, t, i, d)
                path = folder / f"{k:04d}-{j}.jpg"
                Image.fromarray(view.render()).save(path, quality=97, subsampling=0)
    return len(frames)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--width", type=int, default=1920)
    p.add_argument("--jobs", type=int, default=12)
    p.add_argument("--preview", action="store_true")
    p.add_argument("--only", nargs="+")
    args = p.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    prepare(args.archive)
    tasks = []
    shots = edit()
    for dual in (False, True):
        frames = [
            j
            for j, (name, u, i) in enumerate(shots)
            if (name == "choice") == dual
            and (not args.only or name in args.only)
            and (not args.preview or j % 15 == 7)
        ]
        if frames:
            for batch in np.array_split(frames, max(1, math.ceil(len(frames) / 30))):
                tasks.append((args.folder, batch, args.width, args.width * 9 // 16))
    # Fork only before starting any GL context, to share immutable arrays.
    with ProcessPoolExecutor(args.jobs, mp_context=mp.get_context("fork")) as pool:
        print("Rendered", sum(pool.map(render, tasks)), "frames", flush=True)


if __name__ == "__main__":
    main()
