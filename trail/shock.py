"""Exploratory paired crosswind sweep. Rolling starts never count as rides."""

import argparse
import secrets
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from hl.experiment import digest, encode, write_json
from hl.judge import achieved, first

from .course import generate, point
from .experiment import RIDERS, snapshot
from .native import simulate
from .rules import R

FORCES = (0, 20, 32, 45, 60, 80, 110)
STEPS = 180


def trial(args, *, replay=False):
    s, site_index, load, policy = args
    site, original, _ = s.pushes[site_index]
    sign = 1 if original > 0 else -1
    force = sign * load
    start = site - 5
    x, y, yaw = point(s.grid(), start, s.y / 3)
    # Place both free bodies together, on initially flat ground before each pulse.
    if site_index == 1:
        start = s.middle + 141
        x, y, yaw = point(s.grid(), start, s.y / 3)
    pushes = [(1000.0, 0.0, 0), (1000.0, 0.0, 0)]
    pushes[site_index] = (site, force, STEPS)
    case = replace(
        s,
        x=x,
        y=y,
        heading=yaw + s.heading * 0.25,
        phase=s.phase * 7,
        speed=2.85,
        pushes=tuple(pushes),
    )
    t, w, q, poses = simulate(
        case,
        *RIDERS[policy],
        seconds=12,
        initial_station=start,
        stop_early=False,
        states=replay,
    )
    lo = first(t.station >= site)
    hi = lo + STEPS
    end = hi + round(R.recovery_by / R.dt)
    valid = t[:end]
    error = abs(valid.yaw - valid.heading)
    settled = (
        (valid.backwheel > 0)
        & (valid.frontwheel > 0)
        & (abs(valid.roll) < R.settled_roll)
        & (error < R.settled_heading)
        & (abs(valid.cross) < R.settled_error)
        & (valid.along >= R.launch_speed)
    )
    fall = (
        (valid.illegal > 0)
        | (valid.lf + valid.rf > 0)
        | (valid.hipz < R.min_height)
        | (valid.torso > R.torso_limit)
        | (abs(valid.roll) > R.roll_limit)
    )
    violation = (
        fall
        | (valid.limit < -R.limit_tol)
        | (valid.speed > 1 + R.limit_tol)
        | (valid.saturation > 1 + R.limit_tol)
        | (valid.gate < 0)
        | (valid.edge > R.half_width)
        | (error > R.heading_limit)
    )
    recovery = achieved(settled[hi:], R.settled)
    accepted = bool(
        len(t) >= end and not violation.any() and recovery < len(settled[hi:]) and not w
    )
    upto = min(first(violation) + 1, len(valid))
    result = {
        "seed": s.seed,
        "site": site_index,
        "force": force,
        "state": digest(q.round(10).tobytes()),
        "start": start,
        "at": site,
        "success": accepted,
        "roll_deg": float(np.degrees(np.max(abs(valid.roll[lo:upto]), initial=0))),
        "offset": float(np.max(abs(valid.cross[lo:upto]), initial=0)),
        "tilt_rate": float(np.max(abs(valid.rate[lo:upto]), initial=0)),
        "restored_in": (recovery + 1) * R.dt if accepted else None,
        "fell": bool(np.any(fall)),
        "warning": w,
    }
    if replay:
        return result, case, t[:upto], poses[:upto]
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--policy", default="firm", choices=RIDERS)
    p.add_argument("--master", type=int)
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--split", default="train1")
    args = p.parse_args()
    assert args.split.startswith("train")
    master = args.master if args.master is not None else secrets.randbits(128)
    samples = list(generate(master, args.split, 12))
    folder = args.output
    folder.mkdir(exist_ok=False, parents=True)
    write_json(
        folder / "sweep.json",
        {
            "master": master,
            "split": args.split,
            "policy": args.policy,
            "version": snapshot([args.policy]),
            "source": digest(Path(__file__).read_bytes()),
            "steps": STEPS,
            "loads": FORCES,
            "samples": [asdict(s) for s in samples],
        },
    )
    tasks = [(s, i, f, args.policy) for s in samples for i in range(2) for f in FORCES]
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = list(pool.map(trial, tasks))
    assert len({r["state"] for r in rows}) == 2 * len(samples)
    (folder / "rows.jsonl").write_text("".join(encode(r) + "\n" for r in rows))
    groups = []
    for load in FORCES:
        pairs = [r for r in rows if abs(r["force"]) == load]
        wins = sum(r["success"] for r in pairs)
        groups.append(
            {
                "N": load,
                "wins": wins,
                "n": len(pairs),
                "flat": sum(r["success"] for r in pairs if r["site"] == 0),
                "hill": sum(r["success"] for r in pairs if r["site"] == 1),
                "roll_median": float(np.median([r["roll_deg"] for r in pairs])),
                "peak_offset": max(r["offset"] for r in pairs),
                "falls": sum(r["fell"] for r in pairs),
            }
        )
        print(groups[-1])
    write_json(folder / "summary.json", groups)


if __name__ == "__main__":
    main()
