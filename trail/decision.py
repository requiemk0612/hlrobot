"""Counterfactual rolling drill. Change only the lamp, compare actual tire tracks."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from hl.experiment import digest, write_json
from hl.judge import first

from .course import Course, point
from .experiment import RIDERS, read
from .native import data, simulate
from .signals import LIGHT_RANGE, MIN_PAD_LOAD, PAD_HALF, lights


def pair(s):
    # Reuse a training layout and launch pose, but enter the first straight
    # already on the bike. This isolates a single decision from later phases.
    at = s.middle + 1.0
    x, y, a = point(s.grid(), at, s.y / 4)
    case = replace(
        s, x=x, y=y, heading=a + s.heading / 4, tilt=0.0, speed=2.85, phase=s.phase * 7
    )
    other = case
    while lights(other)[0] * lights(case)[0] > 0:
        other = replace(other, seed=other.seed + 1)
    np.testing.assert_array_equal(data(other)[:-4], data(case)[:-4])
    trajectories = []
    outcomes = []
    door, base = case.obstacles[0][:2]
    for trial, policy in ((case, "phased"), (other, "phased"), (case, "no_lamp")):
        t, w, init, _ = simulate(trial, *RIDERS[policy], seconds=12, initial_station=at)
        assert not w
        trajectories.append(t)
        offset = lights(trial)[0]
        errors = []
        positions = []
        for station, cross, load in [
            (t.frontStation, t.frontCross, t.frontwheel),
            (t.rearStation, t.rearCross, t.backwheel),
        ]:
            j = first(station >= door)
            assert j < len(t) and load[j] > MIN_PAD_LOAD
            positions.append(cross[j])
            errors.append(abs(cross[j] - base - offset))
        outcomes.append(
            {
                "policy": policy,
                "offset": offset,
                "positions": positions,
                "max_error": max(errors),
                "hit": bool(max(errors) <= PAD_HALF),
                "state": digest(init.tobytes()),
            }
        )
    i = first(trajectories[0].station >= door - LIGHT_RANGE)
    for t in trajectories[1:]:
        np.testing.assert_array_equal(trajectories[0][:i], t[:i])
    assert len({r["state"] for r in outcomes}) == 1
    return {
        "seed": s.seed,
        "other_lamp_seed": other.seed,
        "identical_steps": i,
        "outcomes": outcomes,
        "rear_difference": abs(
            outcomes[0]["positions"][1] - outcomes[1]["positions"][1]
        ),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    samples = [Course(**row["course"]) for row in read(args.folder / "scenarios.jsonl")]
    assert all(s.split.startswith("train") for s in samples)
    with ProcessPoolExecutor(args.jobs) as pool:
        outcomes = list(pool.map(pair, samples))
    write_json(args.output, outcomes)
    print(
        "original, opposite, lamp masked",
        [sum(o["outcomes"][i]["hit"] for o in outcomes) for i in range(3)],
    )
    print("difference in rear track", np.mean([o["rear_difference"] for o in outcomes]))
