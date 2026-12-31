"""Compare re-engagement variants after an identical *training* approach."""

import argparse
import ctypes as ct
import subprocess
from concurrent.futures import ProcessPoolExecutor
from dataclasses import astuple, replace
from pathlib import Path

import mujoco as mj
import numpy as np

from hl.experiment import digest, encode, write_json
from hl.judge import longest
from hl.native import Session
from hl.scene import ROOT, SPEED

from .course import Course
from .experiment import LOADED, RIDERS, read, snapshot
from .native import FIELDS, data, lib
from .rules import R
from .world import model

HERE = Path(__file__).parent
TRAIN = ROOT / "trail_evidence/train3"
GAIN = RIDERS["medium"][0]


def build():
    path = Path(mj.__file__).parent
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-shared",
            "-O3",
            "-fPIC",
            "-I" + str(path / "include"),
            str(HERE / "practice_tail.cpp"),
            str(path / ("libmujoco.so." + mj.__version__)),
            "-o",
            str(HERE / "practice_tail.so"),
        ],
        check=True,
    )


def rollout(sim, s, g, start, n):
    limits, grid, road = SPEED.astype(float), s.grid(), data(s)
    law = np.array(astuple(g), float)
    table = np.zeros((n, len(FIELDS)))
    steps = lib.runtrail(
        sim.p,
        sim.m._address,
        sim.d._address,
        n,
        table.ctypes.data,
        None,
        limits.ctypes.data,
        road.ctypes.data,
        grid.ctypes.data,
        law.ctypes.data,
        start,
        1,
        None,
    )
    if steps < 0:
        raise RuntimeError("diverged")
    return table[:steps].view([(k, "f8") for k in FIELDS]).reshape(-1).view(np.recarray)


def settings():
    return [
        ({"footBias": f}, {"returnSpeed": v})
        for v in (4.25, 4.0, 3.8)
        for f in (0, -1.5, -3.0, 1.5)
    ] + [
        ({"supportDamping": 0.65}, {}),
        ({"supportDamping": 0.35}, {"returnSpeed": 4.0}),
    ]


def variants(task):
    i, row, configs = task
    s = Course(**row["course"])
    assert s.split.startswith("train")
    copy = ct.CDLL(str(HERE / "practice_tail.so")).copy_training_state
    copy.argtypes = [ct.c_void_p] * 4
    m = model(s)
    prefix = Session(s, LOADED, m)
    t = rollout(prefix, s, GAIN, s.x, 134000)
    assert t.mode[-1] == 1 and t.station[-1] > s.stone[1]
    # The two impulses have already happened. A new call does not remember
    # their timestamps. Put the triggers out of reach to avoid a second pulse.
    suffix = replace(s, pushes=((900, 0, 0), (900, 0, 0)))
    results = []
    for j, (g, p) in enumerate(configs):
        sim = Session(s, replace(LOADED, **p), m)
        assert copy(sim.p, prefix.p, sim.d._address, prefix.d._address)
        trace = rollout(sim, suffix, replace(GAIN, **g), t.station[-1], 21000)
        b = trace[(trace.mode == 3) & (trace.station <= s.final + R.trick[1])]
        good = (
            (b.along >= R.trick_speed)
            & (b.frontwheel > 0)
            & (b.backwheel > 0)
            & (abs(b.roll) <= R.trick_roll)
        )
        contact = np.where(good, np.minimum(b.lp, b.rp), 0)
        n = round(R.recover / R.dt)
        margin = (
            float(
                np.lib.stride_tricks.sliding_window_view(contact, n).min(axis=1).max()
            )
            if len(b) >= n
            else 0
        )
        results.append(
            {
                "index": i,
                "seed": s.seed,
                "variant": j,
                "seconds": longest(contact > 0),
                "minimum": margin,
                "minimum_speed": float(np.min(b.along, initial=10)),
                "met": bool(margin > 0),
                "left_gaps": int(np.sum(b.lp[700:] <= 0)),
                "right_gaps": int(np.sum(b.rp[700:] <= 0)),
            }
        )
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--jobs", type=int, default=18)
    args = parser.parse_args()
    build()
    configs = settings()
    args.folder.mkdir(parents=True)
    samples = read(TRAIN / "scenarios.jsonl")
    write_json(
        args.folder / "setup.json",
        {
            "train": TRAIN.name,
            "source": {
                f.name: digest(f.read_bytes())
                for f in [HERE / "practice_tail.py", HERE / "practice_tail.cpp"]
            },
            "version": snapshot(["medium"]),
            "configs": configs,
        },
    )
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = [
            r
            for group in pool.map(
                variants, [(i, s, configs) for i, s in enumerate(samples)]
            )
            for r in group
        ]
    (args.folder / "outcomes.jsonl").write_text("".join(encode(r) + "\n" for r in rows))
    for j, cfg in enumerate(configs):
        cases = [r for r in rows if r["variant"] == j]
        print(
            j,
            cfg,
            sum(r["met"] for r in cases),
            len(cases),
            np.round(
                [
                    min(r["minimum"] for r in cases),
                    np.median([r["minimum"] for r in cases]),
                    np.mean([r["seconds"] for r in cases]),
                ],
                2,
            ),
            [r["index"] for r in cases if not r["met"]],
            flush=True,
        )


if __name__ == "__main__":
    main()
