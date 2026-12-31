"""Batch and replay share this simulation. No policy state survives a reset."""

import ctypes as ct
import os
import subprocess
from dataclasses import astuple, dataclass
from pathlib import Path

import mujoco as mj
import numpy as np

from hl.experiment import CANDIDATES
from hl.native import COLUMNS, Session
from hl.scene import ROOT, SPEED

from .rules import R
from .world import model


@dataclass(frozen=True)
class Gains:
    corner: float = 2.15
    traverse: float = 2.75
    ledge: float = 2.15
    feed: float = 1.16
    bank: float = 2.0
    preview: float = 0.45
    cross: float = 0.075
    yaw: float = 0.56
    anticipate: float = 1.0
    sensing: float = 1.0
    sync: float = -1.0
    balance: float = 0.0


DEFAULT = Gains()
BASE = CANDIDATES["smooth"]
FIELDS = COLUMNS + [
    "station",
    "cross",
    "heading",
    "along",
    "frontZ",
    "rearZ",
    "frontStone",
    "rearStone",
    "push",
    "mu",
    "target",
]


def build():
    path = Path(mj.__file__).parent
    src = ROOT / "trail/sim.cpp"
    so = src.with_suffix(".so")
    if (
        not so.exists()
        or max(
            f.stat().st_mtime
            for f in (
                src,
                src.with_name("policy.h"),
                ROOT / "hl/core.cpp",
                ROOT / "hl/policy.h",
            )
        )
        > so.stat().st_mtime
    ):
        tmp = src.with_suffix(f".{os.getpid()}.so")
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-fPIC",
                "-O3",
                "-shared",
                "-I" + str(path / "include"),
                str(src),
                str(path / ("libmujoco.so." + mj.__version__)),
                "-o",
                str(tmp),
            ],
            check=True,
        )
        tmp.replace(so)
    lib = ct.CDLL(str(so))
    lib.runtrail.argtypes = (
        [ct.c_void_p] * 3 + [ct.c_int] + [ct.c_void_p] * 6 + [ct.c_double, ct.c_int]
    )
    lib.runtrail.restype = ct.c_int
    return lib


lib = build()


def data(s):
    return np.array(
        [
            *s.bends,
            *s.gates,
            *s.stone,
            *np.ravel(s.obstacles),
            *np.ravel(s.pushes),
            *s.grip,
            R.sight,
            s.final + R.narrow[0],
            s.final + R.narrow[1],
            R.narrow_half,
            R.gate_half,
            R.window,
            R.barrier_half,
            R.guard,
            R.grid_step,
            R.max_station,
        ],
        dtype=float,
    )


def simulate(
    s,
    gains=DEFAULT,
    params=BASE,
    seconds=R.finish_by,
    states=False,
    stop_early=True,
    initial_station=None,
):
    sim = Session(s, params, model(s))
    n = round(seconds / R.dt)
    table = np.zeros((n, len(FIELDS)))
    poses = np.empty((n, sim.m.nq)) if states else None
    limits = SPEED.astype(float)
    road, grid, law = data(s), s.grid(), np.array(astuple(gains), float)
    assert (
        len(road) == 63
        and len(FIELDS) == 60
        and len(law) == 12
        and R.control_steps == 2
        and R.dt == 0.001
    )
    init = np.r_[sim.d.qpos, sim.d.qvel]
    num = lib.runtrail(
        sim.p,
        sim.m._address,
        sim.d._address,
        n,
        table.ctypes.data,
        poses.ctypes.data if states else None,
        limits.ctypes.data,
        road.ctypes.data,
        grid.ctypes.data,
        law.ctypes.data,
        s.x if initial_station is None else initial_station,
        stop_early,
    )
    trace = (
        table[: abs(num)]
        .view([(k, "f8") for k in FIELDS])
        .reshape(-1)
        .view(np.recarray)
    )
    return trace, num < 0, init, poses[: abs(num)] if states else None
