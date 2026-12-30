"""Generate scenarios before running. Resume/replay only from saved records."""

import json
import math
import os
import platform
import statistics
import subprocess
import sys
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from hashlib import sha256
from importlib import metadata
from pathlib import Path

import mujoco as mj
import numpy as np

from .judge import PHASES, judge
from .native import Params, Session, simulate
from .rules import RULES as R
from .scenario import Scenario, generate, master_seed, sightline
from .scene import ROOT

ADAPT = Params(
    kroll=1,
    bends=2.95,
    bank=2,
    step=0.06,
    back=0.012,
    liftAdvance=0.45,
    returnSpeed=4.40,
    returnPressure=0.94,
    exitRate=0.68,
)
SETTLE = replace(
    ADAPT,
    bypass=0.61,
    returnSpeed=4.2,
    returnPressure=0.9,
    exitRate=0.9,
    exitShift=0.055,
)
CANDIDATES = {
    "settle": SETTLE,
    "smooth": replace(
        SETTLE, exitRate=0.8, exitShift=0.05, exitLean=0.35, returnSpeed=4.15
    ),
    "adapt": ADAPT,
    "gentle": replace(ADAPT, exitLean=0.27, exitRate=0.74),
    "balanced": replace(
        ADAPT, exitLean=0.27, exitRate=0.74, returnSpeed=4.6, returnPressure=1.1
    ),
    "steady": replace(ADAPT, exitRate=0.8, returnSpeed=4.4, returnPressure=1.1),
    "clear": replace(ADAPT, exitRate=0.8, returnSpeed=0, returnPressure=0),
    "rider": Params(),
    "straight": Params(variant=0, bank=0),
    "no_roll": Params(kroll=0),
    "mild": Params(kroll=1.0, bends=2.95, bank=2.0),
    "lift": Params(kroll=1.0, bends=2.95, bank=2.0, step=0.049, back=0.026),
    "secure": Params(
        kroll=1.0, bends=2.95, bank=2.0, step=0.060, back=0.028, hold=0.90
    ),
    "no_bank": Params(bank=0),
    "no_pressure": Params(press=0),
    "no_pedals": Params(drive=0),
    "off": Params(variant=-1),
}


def plain(x):
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(str(type(x)))


def encode(x):
    return json.dumps(
        x, ensure_ascii=False, sort_keys=True, default=plain, allow_nan=False
    )


def write_json(path, value):
    path.write_text(
        json.dumps(
            value,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            default=plain,
            allow_nan=False,
        )
        + "\n"
    )


def digest(data):
    return sha256(data).hexdigest()


def git(*args):
    run = subprocess.run(
        ["git", "-C", str(ROOT), *args], text=True, capture_output=True, check=False
    )
    return run.stdout.strip() if run.returncode == 0 else None


def revision():
    files = ["requirements.txt", "assets/g1/g1.xml"]
    files += sorted(
        str(p.relative_to(ROOT))
        for p in (ROOT / "hl").iterdir()
        if p.suffix in (".py", ".cpp", ".h")
    )
    packages = {
        line.split("==")[0]: metadata.version(line.split("==")[0])
        for line in (ROOT / "requirements.txt").read_text().splitlines()
        if "==" in line
    }
    return {
        "git": git("rev-parse", "HEAD"),
        "sources": {f: digest((ROOT / f).read_bytes()) for f in files},
        "dependencies": packages,
        "python": platform.python_version(),
        "mujoco": mj.mj_versionString(),
        "compiler": subprocess.check_output(
            ["g++", "-dumpfullversion"], text=True
        ).strip(),
        "asset": "cda5236f98383f6fbaa4820c6b18dba892cd087f",
        "rules": asdict(R),
    }


def wilson(n, k):
    z = 1.959963984540054
    f = k / n
    den = 1 + z * z / n
    mid = (f + z * z / (2 * n)) / den
    err = z * math.sqrt(f * (1 - f) / n + z * z / (4 * n * n)) / den
    return [max(0, mid - err), min(1, mid + err)]


def summary(rows):
    n = len(rows)

    def rate(k):
        return {"wins": k, "n": n, "rate": k / n, "ci": wilson(n, k)}

    def avg(k):
        return statistics.fmean(x.get(k, 0) for x in rows)

    failures = Counter(x["reason"] for x in rows if not x["success"])
    result = rate(sum(x["success"] for x in rows))
    result.update(
        failures=dict(failures),
        distance=avg("distance"),
        riding=avg("riding"),
        fast=avg("fast"),
        work=avg("work"),
        final_speed=avg("final_speed"),
        errors={
            k: failures[k] for k in ("simulation_error", "divergence", "nonfinite")
        },
    )
    if any(x.get("phases") for x in rows):
        result["phases"] = {
            k: rate(sum(x.get("phases", {}).get(k, False) for x in rows))
            for k in PHASES
        }
    return result


def report(rows):
    out = {}
    for name in sorted({x["policy"] for x in rows}):
        group = [x for x in rows if x["policy"] == name]
        entry = summary(group)
        entry["difficulty"] = {
            level: summary([x for x in group if x["difficulty"] == level])
            for level in sorted({x["difficulty"] for x in group})
        }
        out[name] = entry
    return out


def initial(s):
    env = Session(s)
    d, m = env.d, env.m
    contact = {
        tuple(sorted([m.geom(a).name, m.geom(b).name])) for a, b in d.contact.geom
    }
    required = [
        ("ground", "front_tire"),
        ("ground", "rear_tire"),
        ("left_palm", "left_grip"),
        ("right_palm", "right_grip"),
    ]
    required.extend(
        [
            (side + "_shoe", side + "_tread" if s.speed else "ground")
            for side in ("left", "right")
        ]
    )
    if any(tuple(sorted(pair)) not in contact for pair in required):
        raise ValueError(f"initial contact missing: {s.seed} {contact}")
    if min(d.contact.dist) < -0.002 or (not s.speed and np.any(d.qvel)):
        raise ValueError(f"invalid initial geometry or velocity: {s.seed}")
    vector = np.r_[d.qpos, d.qvel]
    return {
        "state": digest(vector.round(10).tobytes()),
        "qpos": d.qpos.tolist(),
        "qvel": d.qvel.tolist(),
    }


def plan(seed, split, n, rolling):
    batch = []
    for s in generate(seed, split, n, rolling):
        checks = sightline(s) if not rolling else []
        if any(
            width < R.spare or visible <= 0 or time < R.reaction
            for width, visible, time in checks
        ):
            raise ValueError(f"unsafe course {s.seed}")
        batch.append(dict(scenario=asdict(s), validity=checks, **initial(s)))
    return batch


def isolate(batches):
    seen = set()
    families = {}
    for batch in batches:
        for row in batch:
            s = row["scenario"]
            keys = [("seed", s["seed"]), ("state", row["state"])]
            if seen.intersection(keys):
                raise ValueError("duplicate seed or realized initial state")
            seen.update(keys)
            for field in ["family", "pattern"]:
                if families.setdefault((field, s[field]), s["split"]) != s["split"]:
                    raise ValueError(f"{field} crossed splits")


def evaluate(job):
    item, name, params = job
    s = Scenario(**item["scenario"])
    row = {
        "seed": s.seed,
        "difficulty": s.difficulty,
        "state": item["state"],
        "policy": name,
    }
    try:
        t, w, q, _ = simulate(s, params, R.drill_seconds if s.speed else R.finish_by)
        if not np.array_equal(q, item["qpos"]):
            raise RuntimeError("initial pose mismatch")
        row.update(judge(s, t, w))
        row["trace"] = digest(t.tobytes())
        encode(row)
    except Exception as e:  # noqa: BLE001 - preserve every failed episode
        row = {
            "seed": s.seed,
            "difficulty": s.difficulty,
            "state": item["state"],
            "policy": name,
            "success": False,
            "reason": "simulation_error",
            "error": repr(e),
        }
    return row


def readlines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def execute(folder, split, n, seed, params, workers, rolling, against=()):
    folder.mkdir(parents=True, exist_ok=False)
    info = revision()
    info.update(
        split=split,
        count=n,
        seed=seed,
        rolling=rolling,
        candidates={name: asdict(p) for name, p in params.items()},
        search_stream=[seed, 1],
        rejections=[],
    )
    write_json(folder / "manifest.json", info)
    batch = plan(seed, split, n, rolling)
    isolate([*[readlines(path / "scenarios.jsonl") for path in against], batch])
    (folder / "scenarios.jsonl").write_text("".join(encode(r) + "\n" for r in batch))
    jobs = [(row, name, p) for row in batch for name, p in params.items()]
    outcomes = []
    with (
        (folder / "episodes.jsonl").open("x") as f,
        ProcessPoolExecutor(workers) as pool,
    ):
        for row in pool.map(evaluate, jobs):
            f.write(encode(row) + "\n")
            f.flush()
            outcomes.append(row)
            if len(outcomes) % 10 == 0:
                print(folder, len(outcomes), "/", len(jobs), flush=True)
    stats = report(outcomes)
    write_json(folder / "summary.json", stats)
    for name, r in stats.items():
        print(
            name,
            r["wins"],
            "/",
            n,
            "Wilson",
            np.round(r["ci"], 4),
            r["failures"],
            flush=True,
        )
    return stats


SELECTED = "smooth"
CANDIDATES["coast"] = replace(CANDIDATES[SELECTED], drive=0)
CANDIDATES["disabled"] = replace(CANDIDATES[SELECTED], variant=-1)
HOLDOUTS = ("test3", "stress3")


def freeze(path):
    if path.exists():
        raise FileExistsError(path)
    write_json(
        path,
        {
            "revision": revision(),
            "name": SELECTED,
            "policy": asdict(CANDIDATES[SELECTED]),
            "count": R.test_count,
            "threshold": R.pass_rate,
            "splits": HOLDOUTS,
        },
    )


def accept(folder, lock, workers, against, split=HOLDOUTS[0]):
    f = json.loads(lock.read_text())
    if (
        encode(f["revision"]) != encode(revision())
        or f["name"] != SELECTED
        or f["policy"] != asdict(CANDIDATES[SELECTED])
        or f["count"] != R.test_count
        or f["threshold"] != R.pass_rate
        or f["splits"] != list(HOLDOUTS)
        or split not in HOLDOUTS
    ):
        raise ValueError("frozen sources, environment or parameters changed")
    stats = execute(
        folder,
        split,
        f["count"],
        master_seed(),
        {SELECTED: CANDIDATES[SELECTED]},
        workers,
        False,
        against,
    )
    r = stats[SELECTED]
    ok = (
        r["rate"] >= f["threshold"]
        and all(x["rate"] >= f["threshold"] for x in r["difficulty"].values())
        and all(x["rate"] >= f["threshold"] for x in r["phases"].values())
    )
    print("PASS" if ok else "FAIL")
    return ok


def replay(folder, index, name, output):
    info = json.loads((folder / "manifest.json").read_text())
    spec = readlines(folder / "scenarios.jsonl")[index]
    s = Scenario(**spec["scenario"])
    if name is None:
        name = next(
            k
            for k in (SELECTED, "mild", "rider", *info["candidates"])
            if k in info["candidates"]
        )
    p = Params(**info["candidates"][name])
    t, w, _q, poses = simulate(
        s, p, R.drill_seconds if s.speed else R.finish_by, states=True
    )
    record = next(
        r
        for r in readlines(folder / "episodes.jsonl")
        if r["seed"] == s.seed and r["policy"] == name
    )
    result = judge(s, t, w)
    if digest(t.tobytes()) != record.get("trace") or any(
        record.get(k) != v for k, v in result.items()
    ):
        raise RuntimeError("replay differs from saved trajectory or metrics")
    end = max(1, round(result["seconds"] / R.dt))
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output, poses=poses[:end], metrics=t[:end], scenario=encode(asdict(s))
    )
    print("exact replay", s.seed, output, encode(result))


def main():
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument(
        "--split",
        choices=[
            "train",
            "validation",
            "stress",
            "train2",
            "validation2",
            "train3",
            "validation3",
        ],
        default="train",
    )
    run.add_argument("-n", type=int, default=12)
    run.add_argument("--seed", type=int)
    run.add_argument("--rolling", action="store_true")
    run.add_argument(
        "--search",
        type=int,
        default=0,
        help="extra training candidates for bend speed, lean and steering gains",
    )
    run.add_argument(
        "--policies", nargs="+", choices=sorted(CANDIDATES), default=[SELECTED]
    )
    test = sub.add_parser("test")
    test.add_argument("--split", choices=HOLDOUTS, default=HOLDOUTS[0])
    for p in (run, test):
        p.add_argument("folder", type=Path)
        p.add_argument("--against", nargs="*", type=Path, default=[])
        p.add_argument("-j", type=int, default=min(16, os.cpu_count() or 1))
    for p in (sub.add_parser("freeze"), test):
        p.add_argument("lock", type=Path)
    rep = sub.add_parser("replay")
    rep.add_argument("folder", type=Path)
    rep.add_argument("index", type=int)
    rep.add_argument("--policy")
    rep.add_argument("--out", type=Path, default=Path("runs/replay.npz"))
    a = parser.parse_args()
    if a.command == "freeze":
        freeze(a.lock)
    elif a.command == "test":
        sys.exit(0 if accept(a.folder, a.lock, a.j, a.against, a.split) else 1)
    elif a.command == "run":
        if a.n < 1 or a.j < 1:
            parser.error("positive count and workers required")
        if a.search and (not a.split.startswith("train") or a.rolling):
            parser.error("search uses full training rides")
        seed = a.seed if a.seed is not None else master_seed()
        rng = np.random.default_rng([seed, 1])
        candidates = {k: CANDIDATES[k] for k in a.policies}
        for i in range(a.search):
            candidates[f"candidate_{i}"] = replace(
                Params(),
                kroll=rng.uniform(0.45, 1.2),
                bank=rng.uniform(1.0, 5.0),
                bends=rng.uniform(2.9, 3.7),
            )
        execute(
            a.folder,
            a.split,
            a.n,
            seed,
            candidates,
            a.j,
            a.rolling,
            a.against,
        )
    else:
        replay(a.folder, a.index, a.policy, a.out)


if __name__ == "__main__":
    main()
