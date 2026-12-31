"""MuJoCo physics. The riser is a single box with a vertical face."""

import math
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from hl.scene import FLOOR, add, bike, robot, shape

from .course import point
from .rules import R


def xml(s, bicycle_only=False):
    root = ET.Element("mujoco", model="G1 mountain course")
    add(root, "compiler", angle="radian", autolimits="true")
    add(
        root,
        "option",
        timestep=R.dt,
        integrator="implicitfast",
        cone="elliptic",
        impratio=50,
        iterations=15,
        tolerance=1e-9,
    )
    add(add(root, "default"), "geom", solref=[0.004, 1], solimp=[0.93, 0.98, 0.001])
    w = add(root, "worldbody")
    add(w, "light", pos=[0, 0, 5], dir=[0.4, -0.3, -1], directional="true")
    shape(w, "ground", "plane", [0, 0, 0.1], [0, 0, 0], FLOOR, ".67 .70 .74 1")
    grid = s.grid()

    def block(name, u, v, z, thick, grade, color):
        pitch = -math.atan(grade)
        x, y, yaw = point(grid, (u + v) / 2 - thick * math.sin(pitch))
        c, t = math.cos(yaw / 2), math.sin(yaw / 2)
        p, q = math.cos(pitch / 2), math.sin(pitch / 2)
        shape(
            w,
            name,
            "box",
            [(v - u) / 2 / math.cos(pitch), R.half_width + 0.1, thick],
            [x, y, z - thick * math.cos(pitch)],
            FLOOR,
            color,
            quat=[c * p, -t * q, c * q, t * p],
        )

    a, b, c = np.array(R.hill) + s.middle
    for i, (u, v) in enumerate(((a, b), (b, c))):
        block(
            "slope" + str(i),
            u,
            v,
            (b - a) * s.grade / 2,
            0.08,
            (-1) ** i * s.grade,
            ".65 .63 .59 1",
        )
    u, v, h = s.stone
    block("stone", u, v, h, h / 2, 0.0, ".49 .46 .42 1")
    if not bicycle_only:
        robot(root, w)
    bike(root, w)
    return root


def model(s, bicycle_only=False):
    return mj.MjModel.from_xml_string(
        ET.tostring(xml(s, bicycle_only), encoding="unicode")
    )
