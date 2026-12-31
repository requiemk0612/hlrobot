"""Estimate support-force margin over an entire three-second pedal window."""

import argparse
import secrets
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from hl.experiment import encode, write_json
from hl.judge import longest

from .course import generate, point, search_rng
from .experiment import PHASED, RETURN, snapshot
from .native import simulate
from .rules import R


def drill(job):
    s, idx, cfg = job
    rng = np.random.default_rng(np.random.SeedSequence([s.seed, 882]))
    at = s.final + 9.0
    x, y, _ = point(s.grid(), at, rng.uniform(-0.24, 0.24))
    case = replace(
        s,
        x=x,
        y=y,
        tilt=0,
        phase=rng.uniform(0, 2 * np.pi),
        speed=rng.uniform(3.55, 4.22),
        heading=rng.uniform(-0.02, 0.02),
        pushes=((900, 0, 0), (900, 0, 0)),
    )
    gains = replace(PHASED, **cfg[0])
    params = replace(RETURN, **cfg[1])
    t, w, _, _ = simulate(case, gains, params, seconds=15, initial_station=at)
    good = (
        (t.along >= R.trick_speed)
        & (t.station <= s.final + 62)
        & (t.frontwheel > 0)
        & (t.backwheel > 0)
        & (abs(t.roll) < R.trick_roll)
    )
    solo = longest(
        good & (t.rp == 0) & (t.rc >= R.free_height) & (t.rg >= R.free_distance)
    )
    mask = t.mode == 3
    contact = np.where(good[mask], np.minimum(t.lp[mask], t.rp[mask]), 0.0)
    n = round(R.recover / R.dt)
    window = longest(contact > 0)
    # The worst force in the most stable three seconds. No smoothing.
    margin = 0.0
    if len(contact) >= n:
        margin = float(
            np.lib.stride_tricks.sliding_window_view(contact, n).min(axis=1).max()
        )
    return {
        "seed": s.seed,
        "variant": idx,
        "minimum": margin,
        "duration": window,
        "free": solo,
        "met": bool(not w and solo >= 3 and margin > 0),
        "seated": float(np.mean(t.seat[mask] > 0)) if mask.any() else 0.0,
    }


def settings(name):
    if name == "pressure":
        return [
            ({}, {"returnPressure": p})
            for p in (0.10, 0.30, 0.50, 0.70, 0.85, 0.95, 1.10, 1.25)
        ]
    if name == "phase":
        return [
            ({"sync": s}, {"returnPressure": p})
            for s in (-1.0, 1.0, 2.5, 4.35)
            for p in (0.9, 1.10)
        ]
    if name == "damping":
        return [
            ({"supportDamping": d}, {"returnPressure": p})
            for p in (0.8, 1.0)
            for d in (0.24, 0.35, 0.50, 0.65)
        ]
    if name == "bias":
        return [
            ({"footBias": f}, {"returnPressure": 0.85})
            for f in (-2, -1, 0.0, 1.0, 2.0, 3.0)
        ]
    raise ValueError(name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--master", type=int)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--mode", default="pressure")
    args = parser.parse_args()
    master = args.master or secrets.randbits(128)
    scenarios = list(generate(master, "train3", args.count))
    configs = settings(args.mode)
    args.folder.mkdir(parents=True)
    write_json(
        args.folder / "setup.json",
        {
            "master": master,
            "version": snapshot(["phased"]),
            "seeds": [s.seed for s in scenarios],
            "configs": configs,
        },
    )
    jobs = [(s, i, cfg) for i, cfg in enumerate(configs) for s in scenarios]
    search_rng(master, "train3").shuffle(jobs)
    with (
        ProcessPoolExecutor(args.jobs) as pool,
        (args.folder / "outcomes.jsonl").open("x") as out,
    ):
        rows = []
        for r in pool.map(drill, jobs):
            out.write(encode(r) + "\n")
            out.flush()
            rows.append(r)
    for k, c in enumerate(configs):
        v = [r for r in rows if r["variant"] == k]
        print(
            k,
            c,
            sum(r["met"] for r in v),
            len(v),
            np.round(
                [
                    min(r["minimum"] for r in v),
                    np.median([r["minimum"] for r in v]),
                    np.mean([r["duration"] for r in v]),
                    np.mean([r["seated"] for r in v]),
                ],
                3,
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
