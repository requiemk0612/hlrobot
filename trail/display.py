"""Visual-only scenery for the saved, physically simulated trajectory."""

import itertools
import math
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from hl.scene import add
from replay import BLACK, GOLD, WHITE, item, style_rider

from .course import gap, point
from .rules import R
from .signals import LIGHT_RANGE, PAD_HALF, PAD_LENGTH, lights
from .world import xml

PINE = ".08 .28 .21 1"
FERN = ".16 .40 .27 1"
STONE = ".51 .53 .48 1"
TRACK = ".47 .415 .34 1"
CLAY = ".77 .65 .47 1"
RED = ".91 .17 .046 1"
TEAL = ".0 .55 .64 1"


def scene_model(s, width, height, *, style=None):
    root = xml(s)
    style_rider(root, width, height, False)
    w = root.find("worldbody")
    root.find("visual/map").attrib.update(
        fogstart="3.8", fogend="10", zfar="30", znear=".035", shadowclip="1.65"
    )
    root.find("visual/quality").attrib.update(shadowsize="1536")
    root.find("visual/rgba").attrib.update(fog=".73 .82 .86 1")
    w.find("geom[@name='ground']").attrib.update(
        type="box", pos="20 0 -.12", size="260 310 .11", rgba=".32 .47 .265 1"
    )
    for j in (0, 1):
        w.find(f"geom[@name='slope{j}']").set("rgba", TRACK)
    w.find("geom[@name='stone']").set("rgba", ".54 .54 .49 1")
    grid = s.grid()

    def stripe(at, y, z, dx, dy, dz, color, pitch=0):
        x0, y0, a = point(grid, at, y)
        c, t = math.cos(a / 2), math.sin(a / 2)
        p, q = math.cos(pitch / 2), math.sin(pitch / 2)
        item(
            w,
            "box",
            [dx, dy, dz],
            color,
            pos=[x0, y0, z],
            quat=[p * c, -t * q, c * q, t * p],
        )

    # The road is built around the exact centreline. Never ramp over the riser.
    a, b, c = np.array(R.hill) + s.middle
    lo, hi, h = s.stone
    edges = [
        -8.0,
        *s.bends[:2],
        a,
        b,
        c,
        lo,
        hi,
        *s.bends[2:],
        s.final + 6,
        s.final + 23,
        s.final + 74,
        s.final + 86,
        s.final + 96,
    ]
    for start, end in itertools.pairwise(edges):
        curved = start in s.bends[::2]
        n = math.ceil((end - start) / (0.72 if curved else 5.0))
        span = (end - start) / n
        for l in range(n):
            u = start + (l + 0.5) * span
            z = float(s.height(u))
            pitch = -math.atan(s.grade) * (1 if u < b else -1) if a < u < c else 0
            radius = (span / 2 + 0.01) / math.cos(pitch)
            if z == 0:
                stripe(
                    u,
                    0,
                    -0.021 - 0.0015 * (l % 2),
                    radius * (1.35 if curved else 1),
                    R.half_width,
                    0.021,
                    TRACK,
                )
            for side in (-1, 1):
                length = radius * (
                    1 - side * R.half_width * grid[round(u / R.grid_step), 4]
                )
                stripe(
                    u,
                    side * 2.37,
                    z + 0.004 + 0.001 * (l % 2),
                    length,
                    0.044,
                    0.003,
                    WHITE,
                    pitch,
                )
                stripe(
                    u,
                    side * 2.56,
                    z - 0.063 + 0.001 * (l % 2),
                    length,
                    0.15,
                    0.065,
                    CLAY,
                    pitch,
                )
                if a < u < c:
                    stripe(
                        u, side * 2.57, z / 2 - 0.025, length, 0.14, z / 2, STONE, pitch
                    )
            if curved or not lo < u < hi:
                stripe(
                    u,
                    0,
                    z + 0.004,
                    min(0.56, 0.49 * radius),
                    0.022,
                    0.003,
                    ".91 .79 .53 1",
                    pitch,
                )
            if start == s.final + 74:
                stripe(u, 0, 0.006, radius, 1.9, 0.003, ".17 .53 .42 1")
    for u in np.arange(lo + 0.45, hi, 0.68):
        stripe(u, 0, h + 0.001, 0.009, 2.32, 0.001, ".32 .33 .30 1")
    for u, side in [(lo, -1), (hi, 1)]:
        stripe(u + 0.002 * side, 0, h / 2, 0.003, 2.36, h / 2, RED)
        stripe(u - 0.028 * side, 0, h + 0.002, 0.028, 2.33, 0.002, GOLD)
    for u in s.gates:
        for side in (-1, 1):
            x, y, _ = point(grid, u, side * 1.30)
            z = s.height(u)
            item(w, "cylinder", [0.045, 0.72], GOLD, pos=[x, y, z + 0.72])
            for k in (0.16, 1.14):
                item(w, "cylinder", [0.046, 0.06], BLACK, pos=[x, y, z + k])
            stripe(u, side * 1.44, z + 1.36, 0.02, 0.15, 0.08, GOLD)
    for side in (-1, 1):
        stripe(s.final + 14.5, side * 0.76, 0.16, 3.5, 0.04, 0.15, RED)
        stripe(s.final + 14.5, side * 0.76, 0.315, 3.5, 0.04, 0.007, WHITE)
        for u in np.linspace(s.grip[0], s.grip[1], 12):
            stripe(u, side * 2.25, 0.007, 0.16, 0.08, 0.005, TEAL)
    # Obstacles are the same conservative no-entry volumes as in the judge.
    for j, obs in enumerate(s.obstacles):
        x, y, a0 = point(grid, obs[0])
        body = add(
            w,
            "body",
            name=f"obstacle{j}",
            pos=[x, y, 0],
            mocap="true",
            euler=[0, 0, a0],
        )
        color = TEAL if obs[2] else RED
        for side in (-1, 1):
            inner = R.window * side
            if lights(s) and not j % 2:
                y = side * abs(lights(s)[j // 2])
                item(
                    body,
                    "box",
                    [PAD_LENGTH / 2, PAD_HALF, 0.003],
                    BLACK,
                    pos=[0, y, 0.009],
                    name=f"pad{j}_{side}",
                )
                item(
                    body,
                    "box",
                    [0.07, 0.15, 0.11],
                    BLACK,
                    pos=[0, inner + side * 0.17, 1.27],
                )
                item(
                    body,
                    "sphere",
                    0.095,
                    BLACK,
                    pos=[-0.063, inner + side * 0.17, 1.27],
                    name=f"lamp{j}_{side}",
                )
            item(
                body,
                "box",
                [R.barrier_half, 1.42, 0.58],
                color,
                pos=[0, inner + side * 1.42, 0.58],
            )
            item(
                body,
                "box",
                [0.142, 1.42, 0.065],
                WHITE,
                pos=[0, inner + side * 1.42, 0.84],
            )
            item(
                body,
                "box",
                [0.141, 0.042, 0.58],
                BLACK,
                pos=[0, inner + side * 0.043, 0.58],
            )
            item(
                body,
                "box",
                [0.144, 0.043, 0.122],
                GOLD,
                pos=[0, inner + side * 0.045, 1.04],
            )
            for k in range(4):
                item(
                    body,
                    "box",
                    [0.143, 0.055, 0.245],
                    WHITE,
                    pos=[0, inner + side * (0.3 + 0.55 * k), 0.36],
                    euler=[side * 0.58, 0, 0],
                )
    # Low-poly trees, exposed rock and distant ridges. These carry no contacts.
    rng = np.random.default_rng(7330)
    asset = root.find("asset")
    for k, (rad, ht) in enumerate(
        [(0.57, 1.36), (0.84, 2.25), (1.12, 2.65), (7, 9), (13, 16)]
    ):
        theta = np.arange(8) * np.pi / 4
        vertices = np.vstack(
            [
                np.column_stack(
                    (rad * np.cos(theta), rad * np.sin(theta), np.zeros_like(theta))
                ),
                [0, 0, ht],
            ]
        )
        add(asset, "mesh", name=f"crown{k}", vertex=vertices.ravel().tolist())
    for side in (-1, 1):
        for u in np.arange(-6.0, s.final + 96, 4.3):
            x, y, _ = point(grid, u + rng.uniform(-1, 1), side * rng.uniform(4.2, 8.0))
            size = int(rng.integers(3))
            trunk = 0.67 + size * 0.14
            item(
                w,
                "cylinder",
                [0.088, trunk / 2],
                ".32 .21 .14 1",
                pos=[x, y, trunk / 2],
            )
            for layer in (0, 1):
                item(
                    w,
                    "mesh",
                    1.0,
                    PINE if not layer else FERN,
                    mesh=f"crown{max(0, size - layer)}",
                    pos=[x, y, trunk + layer * (0.6 + 0.39 * size)],
                )
            x, y, _ = point(grid, u + 1.2, side * rng.uniform(3.1, 4.6))
            r = rng.uniform(0.16, 0.64)
            item(
                w,
                "ellipsoid",
                [r, 0.62 * r, 0.63 * r],
                STONE,
                pos=[x, y, 0.04],
                euler=[0.14, -0.15, u],
            )
        for u in np.arange(0, s.final + 95, 14):
            x, y, _ = point(grid, u, side * rng.uniform(15.0, 23.0))
            if np.min(np.linalg.norm(grid[::40, :2] - [x, y], axis=1)) < 16:
                continue
            item(
                w,
                "mesh",
                1.0,
                ".23 .365 .34 1",
                mesh=f"crown{int(rng.integers(3, 5))}",
                pos=[x, y, -2],
            )
    if style:
        style(root)
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def place(m, d, s, grid, pose, a, *, signal_offsets=None):
    d.qpos[:] = pose
    for i, b in enumerate(s.obstacles):
        x, y, _ = point(grid, b[0], gap(b, a.time))
        d.mocap_pos[i] = [x, y, 0]
    for j, offset in enumerate(lights(s) if signal_offsets is None else signal_offsets):
        if s.obstacles[2 * j][0] - a.station <= LIGHT_RANGE:
            side = 1 if offset > 0 else -1
            for name in ("pad", "lamp"):
                m.geom(f"{name}{2 * j}_{side}").rgba[:] = [0.02, 0.99, 0.32, 1]
    m.light_pos[0] = [a.x, a.y, a.z + 5]
    m.stat.center[:] = [a.x, a.y, a.z + 0.55]
    mj.mj_forward(m, d)
