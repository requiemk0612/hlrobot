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
from .signals import LIGHT_RANGE, lights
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
    aimPad: float = 0.0
    brakeAt: float = 57.0
    exitDamping: float = 0.0
    returnLead: float = 0.0
    holdTime: float = 3.16
    supportDamping: float = 0.0
    footBias: float = 0.0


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
    "frontStation",
    "frontCross",
    "rearStation",
    "rearCross",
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
        [ct.c_void_p] * 3
        + [ct.c_int]
        + [ct.c_void_p] * 6
        + [ct.c_double, ct.c_int, ct.c_void_p]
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
            *(lights(s) or (0.0, 0.0, 0.0)),
            LIGHT_RANGE,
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
        len(road) == 67
        and len(FIELDS) == 64
        and len(law) == 19
        and R.control_steps == 2
        and R.dt == 0.001
    )
    init = np.r_[sim.d.qpos, sim.d.qvel]
    # End the new evaluations when the measured braking and standing
    # windows are complete. Archived v1/v2 runs retained a diagnostic tail.
    terminal = np.array(
        [
            s.final + R.trick[1],
            s.final + R.stop[0],
            s.final + R.stop[1],
            R.brake_work,
            R.brake_travel,
            R.stop_speed,
            round(R.stopped / R.dt),
            R.foot_side,
            R.start_side,
            R.stand_height,
            R.stand_speed,
            R.stand_torso,
            R.stand_roll,
            round(R.stand / R.dt),
        ],
        dtype=float,
    )
    trim = stop_early and s.split.endswith(("3", "4")) and not s.speed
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
        terminal.ctypes.data if trim else None,
    )
    trace = (
        table[: abs(num)]
        .view([(k, "f8") for k in FIELDS])
        .reshape(-1)
        .view(np.recarray)
    )
    return trace, num < 0, init, poses[: abs(num)] if states else None
