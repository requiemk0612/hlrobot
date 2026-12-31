"""Small paired parameter search. Simulate the last straight only, never scored."""

import argparse
import secrets
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from hl.experiment import encode, write_json
from hl.judge import longest

from .course import generate, point, search_rng
from .experiment import FIRM, SLOW, snapshot
from .native import simulate
from .rules import R


def trial(item):
    s, variant, config = item
    rate, pressure, lead, pause, damping, sync = config
    g = replace(SLOW, brakeAt=60.0, returnLead=lead, exitDamping=damping, sync=sync)
    p = replace(FIRM, returnPressure=pressure, returnSpeed=rate)
    at = s.final + 11
    x, y, _ = point(s.grid(), at, s.y / 3)
    case = replace(
        s,
        speed=4.0,
        x=x,
        y=y,
        heading=s.heading / 4,
        tilt=0,
        phase=s.phase * 7,
        pushes=((800, 0, 0), (800, 0, 0)),
    )
    t, warning, _, _ = simulate(
        case, g, p, seconds=36 if pause else 14, initial_station=at
    )
    good = (
        (t.along >= R.trick_speed)
        & (t.station <= s.final + 62)
        & (t.frontwheel > 0)
        & (t.backwheel > 0)
    )
    recover = longest(good & (t.mode == 3) & (t.lp > 0) & (t.rp > 0))
    solo = longest(
        good & (t.rp == 0) & (t.rc >= R.free_height) & (t.rg >= R.free_distance)
    )
    stand = longest(
        (t.mode == 5)
        & (t.lf > 0)
        & (t.rf > 0)
        & (abs(t.roll) <= R.stand_roll)
        & (t.hipz >= R.stand_height)
        & (t.torso < R.stand_torso)
        & (t.lh + t.rh > 0)
    )
    return {
        "seed": s.seed,
        "variant": variant,
        "continuous": recover,
        "free": solo,
        "stand": stand,
        "warning": warning,
        "met": bool(
            not warning and recover >= 3 and solo >= 3 and (not pause or stand >= 3)
        ),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--master", type=int)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--jobs", type=int, default=16)
    args = parser.parse_args()
    master = args.master or secrets.randbits(128)
    scenarios = list(generate(master, "train2", args.count))
    if args.full:
        configs = [(4.15, 0.9, 0, 1, k, -1) for k in (0, 0.4, 0.9, 1.3)]
    else:
        configs = [
            (rate, pressure, lead, 0, 0, sync)
            for rate, pressure, lead, sync in [
                (4.15, 0.9, 0, -1),
                (4.32, 1.05, 0, -1),
                (4.15, 0.9, -1, -1),
                (4.15, 0.9, 1, -1),
                (4.25, 0.95, 0, 1.35),
                (4.25, 0.95, 0, 4.35),
                (4.2, 0.98, 0, 0.0),
                (4.3, 1.0, 0, 2.4),
            ]
        ]
    args.folder.mkdir(parents=True)
    write_json(
        args.folder / "setup.json",
        {
            "master": master,
            "version": snapshot(["firm"]),
            "seeds": [s.seed for s in scenarios],
            "configs": configs,
            "full": args.full,
        },
    )
    jobs = [(s, i, cfg) for i, cfg in enumerate(configs) for s in scenarios]
    search_rng(master, "train2").shuffle(jobs)
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = list(pool.map(trial, jobs))
    (args.folder / "outcomes.jsonl").write_text("".join(encode(r) + "\n" for r in rows))
    for k, c in enumerate(configs):
        v = [r for r in rows if r["variant"] == k]
        print(
            k,
            c,
            sum(r["met"] for r in v),
            len(v),
            np.round(
                [
                    sum(r["continuous"] >= 3 for r in v),
                    sum(r["stand"] >= 3 for r in v),
                    min(r["continuous"] for r in v),
                    np.mean([r["continuous"] for r in v]),
                ],
                3,
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
