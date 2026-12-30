"""Compile and call the headless controller against the installed MuJoCo wheel."""

import ctypes as ct
import math
import os
import subprocess
from dataclasses import astuple, dataclass
from pathlib import Path

import mujoco as mj
import numpy as np

from .rules import RULES as R
from .scene import GEAR, RADIUS, ROOT, SPEED, model


@dataclass(frozen=True)
class Params:
    variant: float = 1
    drive: float = 1
    steer: float = 1
    power: float = 1.27
    rise: float = 0
    kroll: float = 0.85
    damping: float = 0.24
    preload: float = 15
    boost: float = 100
    offset: float = 0.05
    press: float = 14
    shove: float = 0
    lean: float = 0
    grasp: float = 10
    bends: float = 3.15
    bank: float = 4
    single: float = 130
    hold: float = 0.80
    cruise: float = 4.1
    exitShift: float = 0.05
    exitLean: float = 0.31
    step: float = 0
    back: float = 0
    liftAdvance: float = 0
    returnSpeed: float = 0
    returnPressure: float = 0
    exitRate: float = 0.8
    bypass: float = 0.724


def build():
    path = Path(mj.__file__).parent
    source = ROOT / "hl"
    target = source / "core.so"
    if (
        not target.exists()
        or max((source / file).stat().st_mtime for file in ("core.cpp", "policy.h"))
        > target.stat().st_mtime
    ):
        tmp = target.with_suffix(f".{os.getpid()}.so")
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-fPIC",
                "-O3",
                "-shared",
                "-I" + str(path / "include"),
                str(source / "core.cpp"),
                str(path / ("libmujoco.so." + mj.__version__)),
                "-o",
                str(tmp),
            ],
            check=True,
        )
        tmp.replace(target)
    lib = ct.CDLL(str(target))
    pointer = ct.c_void_p
    lib.create.argtypes = [pointer, pointer]
    lib.create.restype = pointer
    lib.destroy.argtypes = [pointer]
    lib.init.argtypes = [pointer, pointer, ct.c_int]
    lib.control.argtypes = [pointer, pointer]
    lib.layout.restype = ct.c_int
    if lib.layout() != len(astuple(Params())) or R.control_steps != 2 or R.dt != 0.001:
        raise RuntimeError("controller ABI/timestep mismatch")
    return lib


lib = build()
DEFAULT = Params()


class Session:
    def __init__(self, s, params=DEFAULT, m=None):
        self.m = m or model(s.grade, flat=bool(s.speed))
        m = self.m
        self.d = d = mj.MjData(m)
        mj.mj_resetData(m, d)
        self.p = lib.create(
            m._address, np.array(astuple(params), float).ctypes.data_as(ct.c_void_p)
        )
        a = s.phase
        w = s.speed / (RADIUS * GEAR)
        d.qpos[43:] = [GEAR * a, 0, GEAR * a, 0, a, -a, -a]
        d.qvel[41:] = [GEAR * w, 0, GEAR * w, 0, w, -w, -w]
        origin = np.array([s.x, s.y, 0.0])
        c, r = math.cos(s.heading / 2), math.sin(s.heading / 2)
        y = np.array([c, 0.0, 0.0, r])
        tilt = np.array([math.cos(s.tilt / 2), math.sin(s.tilt / 2), 0.0, 0.0])
        q = np.zeros(4)
        mj.mju_mulQuat(q, y, tilt)
        d.qpos[36:39] = origin
        d.qpos[38] = 0.035 * abs(math.sin(s.tilt)) - 0.00003
        d.qpos[39:43] = tilt
        lib.init(self.p, d._address, int(bool(w)))
        d.qpos[39:43] = q
        qr = q if w else y
        mj.mju_rotVecQuat(d.qpos[:3], d.qpos[:3].copy(), qr)
        d.qpos[:3] += d.qpos[36:39] if w else origin
        d.qpos[3:7] = qr
        d.qvel[35:38] = d.qvel[:3] = [
            s.speed * math.cos(s.heading),
            s.speed * math.sin(s.heading),
            0,
        ]
        mj.mj_forward(m, d)

    def __del__(self):
        if getattr(self, "p", None):
            lib.destroy(self.p)


COLUMNS = [
    "time",
    "x",
    "y",
    "z",
    "vx",
    "vy",
    "vz",
    "yaw",
    "roll",
    "rate",
    "steer",
    "phase",
    "cadence",
    "rear",
    "front",
    "hipx",
    "hipy",
    "hipz",
    "torso",
    "ly",
    "ry",
    "lz",
    "rz",
    "lc",
    "rc",
    "lg",
    "rg",
    "backwheel",
    "frontwheel",
    "lf",
    "rf",
    "lh",
    "rh",
    "seat",
    "lp",
    "rp",
    "lw",
    "rw",
    "illegal",
    "limit",
    "speed",
    "saturation",
    "mode",
    "effort",
    "turn",
    "edge",
    "gate",
    "narrow",
    "space",
]
lib.simulate.argtypes = [ct.c_void_p] * 3 + [ct.c_int] + [ct.c_void_p] * 5
lib.simulate.restype = ct.c_int


def simulate(s, params=DEFAULT, seconds=R.finish_by, states=False):
    sim = Session(s, params)
    n = round(seconds / R.dt)
    values = np.zeros((n, len(COLUMNS)))
    poses = np.empty((n, sim.m.nq)) if states else None
    limits = SPEED.astype(float)
    g = np.array(s.grip)
    from .scenario import road_data

    road = road_data(s)
    init = sim.d.qpos.copy()
    num = lib.simulate(
        sim.p,
        sim.m._address,
        sim.d._address,
        n,
        values.ctypes.data,
        poses.ctypes.data if states else None,
        limits.ctypes.data,
        g.ctypes.data,
        road.ctypes.data,
    )
    return (
        values[: abs(num)]
        .view([(k, "f8") for k in COLUMNS])
        .reshape(-1)
        .view(np.recarray),
        num < 0,
        init,
        poses[: abs(num)] if states else None,
    )
