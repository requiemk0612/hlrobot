"""Generate manifests before simulation. Score every row, including crashes."""

import json
import secrets
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from hl.experiment import digest, encode, revision, summary, wilson, write_json
from hl.native import Params, Session
from hl.scene import ROOT

from .course import SPLITS, Course, check, generate
from .judge import PHASES, judge
from .native import BASE, DEFAULT, Gains, simulate
from .rules import R
from .signals import lights
from .world import model

STEADY = replace(DEFAULT, cross=0.20, yaw=0.94, feed=1.32, bank=1.3, corner=2.02)
SYNC = replace(STEADY, sync=2.5)
PRESS = replace(BASE, returnPressure=1.0)
RIDGE = replace(STEADY, bank=1.60, corner=1.85, balance=3.0)
SLOW = replace(RIDGE, balance=0.0)
FIRM = replace(BASE, returnSpeed=4.32, returnPressure=1.05)
SIGNAL = replace(SLOW, aimPad=1.0, brakeAt=60.0, exitDamping=0.4)
PHASED = replace(SIGNAL, sync=4.35)
RETURN = replace(BASE, returnSpeed=4.25, returnPressure=0.95)
DAMPED = replace(PHASED, supportDamping=0.65)
LOADED = replace(RETURN, returnPressure=1.0)
TRANSFER = replace(DAMPED, supportDamping=0.50, footBias=1.5)
REJOIN = replace(LOADED, returnSpeed=4.0)
RIDERS = {
    "transfer": (TRANSFER, REJOIN),
    "offset": (replace(TRANSFER, footBias=2.5), REJOIN),
    "level": (replace(TRANSFER, footBias=0.0), REJOIN),
    "damped": (DAMPED, LOADED),
    "medium": (replace(DAMPED, supportDamping=0.5), LOADED),
    "quiet": (
        replace(DAMPED, supportDamping=0.50),
        replace(RETURN, returnPressure=0.8),
    ),
    "biased": (replace(DAMPED, supportDamping=0.50, footBias=1.5), LOADED),
    "signal": (SIGNAL, FIRM),
    "phased": (PHASED, RETURN),
    "no_lamp": (replace(PHASED, aimPad=0.0), RETURN),
    "ridge": (RIDGE, BASE),
    "equal": (replace(RIDGE, balance=5.0), BASE),
    "slower": (SLOW, BASE),
    "firm": (SLOW, FIRM),
    "firm_blind": (replace(SLOW, sensing=0), FIRM),
    "firm_reactive": (replace(SLOW, anticipate=0), FIRM),
    "initial": (DEFAULT, BASE),
    "moderate": (
        replace(DEFAULT, cross=0.16, yaw=0.74, feed=1.3, bank=1.6, corner=2.08),
        BASE,
    ),
    "quick": (
        replace(DEFAULT, cross=0.13, yaw=0.74, feed=1.35, bank=1.86, corner=2.24),
        BASE,
    ),
    "steady": (STEADY, BASE),
    "sync": (SYNC, PRESS),
    "blind": (replace(SLOW, sensing=0), BASE),
    "reactive": (replace(SLOW, anticipate=0), BASE),
    "no_steering": (replace(SLOW, bank=0), replace(BASE, steer=0)),
    "no_pedals": (SLOW, replace(BASE, drive=0)),
    "off": (SLOW, replace(BASE, variant=-1)),
}


def snapshot(names):
    meta = revision()
    for f in (
        "__init__.py",
        "course.py",
        "experiment.py",
        "judge.py",
        "native.py",
        "policy.h",
        "rules.py",
        "sim.cpp",
        "signals.py",
        "world.py",
    ):
        meta["sources"]["trail/" + f] = digest((ROOT / "trail" / f).read_bytes())
    meta["rules"] = asdict(R)
    meta["policies"] = {name: [asdict(p) for p in RIDERS[name]] for name in names}
    return meta


def initial(s):
    sim = Session(s, BASE, model(s))
    d, m = sim.d, sim.m
    pairs = {
        tuple(sorted(m.geom(g).name for g in contact.geom))
        for contact in d.contact
        if contact.dist <= 0
    }
    need = [("ground", j + "_tire") for j in ("front", "rear")]
    for hand in ("left", "right"):
        need.extend([("ground", hand + "_shoe"), (hand + "_palm", hand + "_grip")])
    if (
        any(tuple(sorted(p)) not in pairs for p in need)
        or np.min(d.contact.dist) < -0.002
        or np.any(d.qvel)
    ):
        raise ValueError("invalid initial support or velocity")
    q = np.r_[d.qpos, d.qvel]
    return {
        "state": digest(q.round(10).tobytes()),
        "qpos": d.qpos.tolist(),
        "qvel": d.qvel.tolist(),
    }


def summary_all(rows):
    out = summary(rows)
    out["phases"] = {}
    for k in (
        *PHASES,
        *(["signals"] if any("signals" in r.get("phases", {}) for r in rows) else []),
    ):
        wins = sum(r.get("phases", {}).get(k, False) for r in rows)
        out["phases"][k] = {
            "wins": wins,
            "n": len(rows),
            "rate": wins / len(rows),
            "ci": wilson(len(rows), wins),
        }
    return out


def report(rows):
    result = {}
    for name in sorted({r["policy"] for r in rows}):
        items = [r for r in rows if r["policy"] == name]
        result[name] = summary_all(items)
        result[name]["difficulty"] = {
            level: summary_all([r for r in items if r["difficulty"] == level])
            for level in sorted({r["difficulty"] for r in items})
        }
    return result


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def judged_prefix(trace, result):
    """Include the first invalid sample for failure analysis, never the tail."""
    return trace[: 1 + round(result["seconds"] / R.dt)]


def score(task, output=None):
    j, row, name, params = task
    s = Course(**row["course"])
    info = {
        "index": j,
        "seed": s.seed,
        "state": row["state"],
        "policy": name,
        "difficulty": s.difficulty,
    }
    try:
        check(s)
        t, warning, init, poses = simulate(
            s, Gains(**params[0]), Params(**params[1]), states=output is not None
        )
        if digest(init.round(10).tobytes()) != row["state"]:
            raise ValueError("state mismatch")
        result = judge(s, t, warning)
        prefix = judged_prefix(t, result)
        info["trace_sha256"] = digest(memoryview(prefix).cast("B"))
        if output:
            output.parent.mkdir(exist_ok=True, parents=True)
            np.savez_compressed(
                output,
                course=encode(row["course"]),
                result=encode(result),
                trace=prefix,
                poses=poses[: len(prefix)],
            )
        info.update(result)
        encode(info)
    except Exception as e:
        if output:
            raise
        return {
            "index": j,
            "seed": s.seed,
            "state": row["state"],
            "policy": name,
            "difficulty": s.difficulty,
            "success": False,
            "reason": "simulation_error",
            "error": repr(e),
        }
    return info


def manifest(master, split, count):
    rows = []
    seen = set()
    for s in generate(master, split, count):
        init = initial(s)
        if s.seed in seen or init["state"] in seen:
            raise ValueError("duplicate seed or state")
        seen.update([s.seed, init["state"]])
        rows.append(
            dict(
                course=asdict(s),
                **init,
                **({"signals": lights(s)} if lights(s) else {}),
            )
        )
    return rows


def freeze(path, name, round_no):
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    write_json(
        path,
        dict(
            snapshot([name]),
            splits=[f"test{round_no}", f"stress{round_no}"],
            count=R.test_count,
        ),
    )


def run(args):
    folder = args.dir
    if folder.exists():
        raise FileExistsError(folder)
    names = args.policies
    n = args.count
    if args.split.startswith(("test", "stress")):
        if not args.frozen:
            raise ValueError("Freeze before drawing a holdout")
        meta = json.loads(args.frozen.read_text())
        names = list(meta["policies"])
        if (
            args.split not in meta["splits"]
            or len(names) != 1
            or n != meta["count"]
            or n != R.test_count
        ):
            raise ValueError("split or size differs from freeze")
        now = snapshot(names)
        if any(
            encode(now[k]) != encode(meta[k])
            for k in (
                "sources",
                "rules",
                "dependencies",
                "policies",
                "mujoco",
                "compiler",
            )
        ):
            raise ValueError("freeze mismatch")
    else:
        meta = snapshot(names)
    master = secrets.randbits(128) if args.seed is None else args.seed
    folder.mkdir(parents=True)
    meta.update(master=master, split=args.split, count=n, rejections=[])
    write_json(folder / "manifest.json", meta)
    scenarios = manifest(master, args.split, n)
    path = folder / "scenarios.jsonl"
    path.write_text("".join(encode(s) + "\n" for s in scenarios))
    meta["scenarios_sha256"] = digest(path.read_bytes())
    write_json(folder / "manifest.json", meta)
    tasks = [
        (j, row, name, meta["policies"][name])
        for j, row in enumerate(scenarios)
        for name in names
    ]
    rows = []
    with (
        (folder / "results.jsonl").open("x") as f,
        ProcessPoolExecutor(args.jobs) as pool,
    ):
        for row in pool.map(score, tasks):
            f.write(encode(row) + "\n")
            f.flush()
            rows.append(row)
            if len(rows) % 10 == 0:
                print(folder, len(rows), Counter(x["reason"] for x in rows), flush=True)
    results = report(rows)
    write_json(folder / "summary.json", results)
    for name, r in results.items():
        print(name, r["wins"], "/", r["n"], r["failures"])


def replay(args):
    meta = json.loads((args.dir / "manifest.json").read_text())
    name = args.policy or next(iter(meta["policies"]))
    scenarios = read(args.dir / "scenarios.jsonl")
    row = score(
        (args.index, scenarios[args.index], name, meta["policies"][name]), args.output
    )
    expected = next(
        x
        for x in read(args.dir / "results.jsonl")
        if x["index"] == args.index and x["policy"] == name
    )
    if "trace_sha256" not in expected:  # Older archives predate per-sample hashing.
        row.pop("trace_sha256", None)
    if encode(row) != encode(expected):
        raise ValueError("replay differs from saved outcome")
    print(encode(row))


def main():
    parser = ArgumentParser()
    cmd = parser.add_subparsers(dest="cmd", required=True)
    lock = cmd.add_parser("freeze")
    lock.add_argument("file", type=Path)
    lock.add_argument("policy", choices=RIDERS)
    lock.add_argument("--round", type=int, choices=range(1, 5), default=1)
    batch = cmd.add_parser("run")
    batch.add_argument("dir", type=Path)
    batch.add_argument("--split", choices=SPLITS, default="train1")
    batch.add_argument("--count", type=int, default=R.test_count)
    batch.add_argument("--jobs", type=int, default=16)
    batch.add_argument("--policies", choices=RIDERS, nargs="+", default=["steady"])
    batch.add_argument("--seed", type=int)
    batch.add_argument("--frozen", type=Path)
    play = cmd.add_parser("replay")
    play.add_argument("dir", type=Path)
    play.add_argument("index", type=int)
    play.add_argument("output", type=Path)
    play.add_argument("--policy")
    args = parser.parse_args()
    if args.cmd == "run":
        run(args)
    elif args.cmd == "replay":
        replay(args)
    else:
        freeze(args.file, args.policy, args.round)


if __name__ == "__main__":
    main()
