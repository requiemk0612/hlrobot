"""Build a two-free-body scene. Only the G1's joints have motors."""

import math
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from .rules import RULES as R

ROOT = Path(__file__).resolve().parents[1]
SPEED = np.array(
    [32, 20, 32, 20, 30, 30] * 2
    + [32, 30, 30]
    + [37] * 5
    + [22] * 2
    + [37] * 5
    + [22] * 2
)
TORQUE = np.array(
    [88, 139, 88, 139, 35, 35] * 2 + [88, 35, 35] + ([25] * 5 + [5, 5]) * 2
)
RADIUS, GEAR, ARM = 0.24, 2.35, 0.092
CRANK = np.array([0.396, 0, 0.232])
HANDLE = np.array([0.333, 0, 0.938])
SADDLE = 0.53
SEATED = SADDLE + 0.14
PEDAL_Y, GRIP_Y = 0.132, 0.156
# Collision classes. No filtering between human and bicycle.
FLOOR, HUMAN, FRAME, TIRE, DRIVE, LINK = (1, 2, 4, 8, 16, 32)
STEEL, SKY, DARK, AMBER, MINT = (
    ".30 .36 .42 1",
    ".30 .66 .94 1",
    ".10 .13 .16 1",
    ".97 .52 .10 1",
    ".05 .60 .50 1",
)


def vec(x):
    return " ".join(map(str, x))


def add(parent, tag, **kwargs):
    return ET.SubElement(
        parent,
        tag,
        {
            k: vec(v) if isinstance(v, (list, tuple, np.ndarray)) else str(v)
            for k, v in kwargs.items()
        },
    )


def shape(b, name, kind, size, pos=None, group=HUMAN, color=STEEL, mu=1.0, **kw):
    mask = {
        FLOOR: 62,
        HUMAN: FLOOR | FRAME | TIRE | DRIVE | LINK,
        FRAME: FLOOR,
        TIRE: FLOOR | DRIVE,
        DRIVE: FLOOR,
        LINK: FLOOR,
    }
    if pos is not None:
        kw["pos"] = pos
    return add(
        b,
        "geom",
        name=name,
        type=kind,
        size=size,
        contype=group,
        conaffinity=mask[group],
        rgba=color,
        friction=[mu, 0.003, 0.0001],
        **kw,
    )


def rod(b, name, a, c, r, group=HUMAN, color=STEEL):
    return shape(b, name, "capsule", r, group=group, color=color, fromto=[*a, *c])


def sphere(b, name, p, r, **kw):
    return shape(b, name, "sphere", r, p, **kw)


def robot(root, world):
    base = ET.parse(ROOT / "assets/g1/g1.xml").find("worldbody/body")
    base.attrib.pop("childclass")
    world.append(base)
    for b in base.iter("body"):
        for e in list(b):
            if e.tag in ("geom", "site"):
                b.remove(e)

    def body(name):
        return base.find(f".//body[@name='{name}_link']")

    for s in ("left", "right"):

        def link(part, s=s):
            return body(f"{s}_{part}")

        sign = 1 if s == "left" else -1
        sphere(
            link("hip_pitch"), s + "_hip", [0, sign * 0.036, -0.03], 0.040, color=DARK
        )
        rod(link("hip_roll"), s + "_thigh_top", [0, 0, 0], [0.019, 0, -0.115], 0.045)
        rod(
            link("hip_yaw"),
            s + "_thigh",
            [0, 0, 0],
            [-0.078, 0, -0.177],
            0.044,
            color=SKY,
        )
        rod(link("knee"), s + "_shin", [0, 0, 0], [0, 0, -0.282], 0.039)
        foot = link("ankle_roll")
        shape(
            foot,
            s + "_shoe",
            "box",
            [0.089, 0.036, 0.021],
            [0.035, 0, -0.014],
            mu=1.3,
            color=DARK,
        )
        add(foot, "site", name=s + "_sole", size=0.004, pos=[0.035, 0, -0.035])
        rod(
            link("shoulder_roll"),
            s + "_upper",
            [0, 0, 0],
            [0, 0, -0.103],
            0.035,
            color=SKY,
        )
        rod(
            link("shoulder_yaw"),
            s + "_bicep",
            [0, 0, 0],
            [0.016, 0, -0.08],
            0.032,
            color=SKY,
        )
        rod(link("elbow"), s + "_forearm", [0, 0, 0], [0.17, 0, -0.01], 0.028)
        hand = link("wrist_yaw")
        rod(hand, s + "_wrist", [0, 0, 0], [0.071, 0, 0], 0.017)
        sphere(hand, s + "_palm", [0.072, 0, 0], 0.032, mu=1.25, color=DARK)
        add(hand, "site", name=s + "_hand", size=0.004, pos=[0.072, 0, 0])
    rod(
        base,
        "seat_contact",
        [-0.02, -0.053, -0.075],
        [-0.02, 0.053, -0.075],
        0.065,
        color=DARK,
    )
    torso = body("torso")
    shape(torso, "chest", "box", [0.078, 0.098, 0.123], [0, 0, 0.15], color=SKY)
    sphere(torso, "head", [0.01, 0, 0.366], 0.096, color=DARK)
    # Keep mutually distant parts collidable. Overlapping proxies within a
    # single limb (e.g. the shin and its own shoe) cover a common joint.
    for node in base.iter("geom"):
        name = node.get("name")
        if name.startswith(("left_", "right_")):
            leg = name.endswith(("hip", "top", "thigh", "shin", "shoe"))
            bit = (64 if leg else 256) * (1 if name.startswith("left_") else 2)
            node.set("contype", str(HUMAN | bit))
            node.set(
                "conaffinity",
                str(int(node.get("conaffinity")) | ((64 | 128 | 256 | 512) ^ bit)),
            )
        if name in ("chest", "head"):
            node.set("conaffinity", str(int(node.get("conaffinity")) | 64 | 128))
    motors = add(root, "actuator")
    for j, cap in zip(base.iter("joint"), TORQUE, strict=True):
        assert float(j.get("actuatorfrcrange").split()[1]) >= cap
        j.set("actuatorfrcrange", vec([-cap, cap]))
        j.set("armature", ".01")
        j.set("frictionloss", ".3")
        add(
            motors,
            "motor",
            name=j.get("name"),
            joint=j.get("name"),
            ctrlrange=[-cap, cap],
        )
    return base


def bike(root, world):
    b = add(world, "body", name="bike")
    add(b, "freejoint", name="chassis")
    add(b, "inertial", pos=[0.196, 0, 0.34], mass=7.5, diaginertia=[0.50, 1.58, 1.25])

    def tube(name, p, q, r=0.018):
        rod(b, name, p, q, r, FRAME, MINT)

    tube("stay", [-0.32, 0, 0.24], [-0.05, 0, 0.49])
    tube("seatpost", [-0.04, 0, 0.51], [-0.04, 0, 0.071])
    tube("low", [-0.04, 0, 0.071], [0.384, 0, 0.071])
    tube("bracket", [0.384, 0, 0.071], CRANK)
    tube("down", CRANK, [0.794, 0, 0.447])
    tube("stem", [0.794, 0, 0.447], [0.65, 0, 0.878])
    tube("reach", [0.65, 0, 0.878], [0.333, 0, 0.878], 0.016)
    shape(
        b,
        "saddle",
        "box",
        [0.050, 0.038, 0.024],
        [-0.037, 0, SADDLE - 0.024],
        FRAME,
        DARK,
        mu=1.15,
    )
    shape(
        b,
        "back",
        "box",
        [0.018, 0.082, 0.096],
        [-0.103, 0, SADDLE + 0.083],
        FRAME,
        DARK,
        mu=0.70,
    )
    eq = add(root, "equality")

    def couple(j1, j2, ratio):
        add(
            eq,
            "joint",
            joint1=j1,
            joint2=j2,
            polycoef=[0, ratio, 0, 0, 0],
            solref=[0.003, 1],
            solimp=[0.998, 0.998, 0.001],
        )

    def hinge(base, name, p, axis, mass, diag, damp, **kw):
        h = add(base, "body", name=name, pos=p)
        add(h, "inertial", pos=[0, 0, 0], mass=mass, diaginertia=diag)
        add(h, "joint", name=name, axis=axis, damping=damp, **kw)
        return h

    def wheel(base, name, p):
        w = hinge(base, name, p, [0, 1, 0], 1.35, [0.029, 0.055, 0.029], 0.019)
        shape(
            w,
            name + "_tire",
            "cylinder",
            [RADIUS, 0.035],
            [0, 0, 0],
            TIRE,
            DARK,
            quat=[1, 1, 0, 0],
            priority=1,
            mu=1.05,
        )
        for i in range(4):
            x, z = 0.222 * math.cos(i * math.pi / 4), 0.222 * math.sin(i * math.pi / 4)
            add(
                w,
                "geom",
                type="capsule",
                size=0.006,
                fromto=[-x, 0.036, -z, x, 0.036, z],
                contype=0,
                conaffinity=0,
                rgba=STEEL,
            )

    wheel(b, "rear", [-0.32, 0, RADIUS])
    fork = hinge(
        b,
        "fork",
        [0.845, 0, 0.45],
        [0, 0, 1],
        0.68,
        [0.022, 0.022, 0.006],
        0.28,
        range=[-0.52, 0.52],
    )
    rod(fork, "blade", [0, 0, 0], [-0.025, 0, -0.21], 0.018, LINK)
    wheel(fork, "front", [-0.025, 0, -0.21])
    bar = hinge(
        b, "bar", HANDLE, [0, 0, 1], 0.45, [0.009, 0.002, 0.01], 0.38, stiffness=0.9
    )
    rod(bar, "handle", [0, -0.208, -0.053], [0, 0.208, -0.053], 0.013, LINK)
    couple("fork", "bar", 1)
    crank = hinge(b, "crank", CRANK, [0, 1, 0], 0.62, [0.008, 0.006, 0.01], 0.04)
    couple("rear", "crank", GEAR)
    rod(crank, "spindle", [0, -0.054, 0], [0, 0.054, 0], 0.010, DRIVE)
    for side, i in [("left", 1), ("right", -1)]:
        y = GRIP_Y * i
        shape(
            bar,
            side + "_grip",
            "box",
            [0.049, 0.046, 0.012],
            [0, y, -0.044],
            LINK,
            AMBER,
            mu=1.2,
        )
        for k in [-1, 1]:
            shape(
                bar,
                side + "_lip" + str(k),
                "box",
                [0.009, 0.047, 0.014],
                [k * 0.043, y, -0.026 if k == 1 else -0.037],
                LINK,
                DARK,
            )
        rod(
            crank,
            side + "_arm",
            [0, i * 0.054, 0],
            [i * ARM, i * 0.054, 0],
            0.010,
            DRIVE,
        )
        name = side + "_pedal"
        rod(
            crank,
            side + "_axle",
            [i * ARM, i * 0.054, 0],
            [i * ARM, i * 0.080, 0],
            0.008,
            DRIVE,
        )
        h = hinge(
            crank,
            name,
            [i * ARM, i * PEDAL_Y, 0],
            [0, 1, 0],
            0.21,
            [0.0004, 0.0007, 0.001],
            0.002,
        )
        shape(
            h,
            side + "_tread",
            "box",
            [0.092, 0.058, 0.013],
            [0, 0, 0],
            DRIVE,
            AMBER,
            mu=1.4,
        )
        # Passive 1:1 counter-rotation like paired sprockets on a timing belt.
        couple(name, "crank", -1)


def model(grade=0.035, *, bicycle_only=False, flat=False):
    root = ET.Element("mujoco", model="HL city bicycle")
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
    a, b, c = R.hill
    if flat:
        a, b, c = a + 200, b + 200, c + 200
    for j, (u, v, g) in enumerate([(a, b, grade), (b, c, -grade)]):
        angle = -math.atan(g)
        length = (v - u) / math.cos(angle)
        thick = 0.08
        shape(
            w,
            "slope" + str(j),
            "box",
            [length / 2, 12, thick],
            [
                (u + v) / 2 - thick * math.sin(angle),
                0,
                (b - a) * grade / 2 - thick * math.cos(angle),
            ],
            FLOOR,
            ".64 .67 .72 1",
            euler=[0, angle, 0],
        )
    if not bicycle_only:
        robot(root, w)
    bike(root, w)
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
