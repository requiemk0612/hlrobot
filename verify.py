"""Audit the archived experiments without launching a new acceptance batch."""

import argparse
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor

from hl.experiment import (
    HOLDOUTS,
    SELECTED,
    digest,
    encode,
    evaluate,
    isolate,
    plan,
    readlines,
    report,
    revision,
)
from hl.judge import PHASES
from hl.native import Params
from hl.rules import RULES as R
from hl.scenario import Scenario
from hl.scene import ROOT


def check(condition, what):
    if not condition:
        raise ValueError(what)


def check_success(row):
    # Cross-check the necessary scalar bounds without trusting success labels.
    return (
        set(row["phase_times"]) == set(PHASES)
        and all(row["phases"][p] for p in PHASES)
        and row["distance"] >= 100
        and row["seconds"] <= R.finish_by
        and row["gates"] == len(R.gate_x)
        and row["phase_times"]["mount"] <= R.mount_by
        and row["phase_times"]["speed"] <= R.speed_by
        and row["phase_times"]["course"] <= R.course_by
        and row["phase_times"]["trick"] <= R.trick_by
        and row["fast"] >= R.sustain
        and row["turns"] >= R.min_turns
        and row["active"] >= R.pedal_fraction
        and row["single_duration"] >= R.one_foot
        and row["single_work"] >= R.single_work
        and row["brake_work"] >= R.brake_work
        and row["stand"] >= R.stand
        and abs(row["final_speed"]) <= R.stand_speed
        and row["clearance"] > 0
        and min(row["gate_clearance"], row["narrow_clearance"]) >= 0
        and row["peak_roll"] <= R.roll_limit
        and row["peak_speed"] <= R.max_speed
        and row["max_joint_fraction"] <= 1 + R.limit_tol
        and row["max_actuator_fraction"] <= 1 + R.limit_tol
        and row["min_joint_margin"] >= -R.limit_tol
    )


def check_folder(path, history):
    info = json.loads((path / "manifest.json").read_text())
    batch = readlines(path / "scenarios.jsonl")
    rows = readlines(path / "episodes.jsonl")
    stats = json.loads((path / "summary.json").read_text())
    if history:
        for name, expected in info["sources"].items():
            data = subprocess.check_output(
                ["git", "show", info["git"] + ":" + name], cwd=ROOT
            )
            check(digest(data) == expected, (path, "source", name))
    regenerated = plan(info["seed"], info["split"], info["count"], info["rolling"])
    check(encode(regenerated) == encode(batch), (path, "scenarios, contacts or states"))
    check(not info["rejections"], (path, "unexpected rejection"))
    expected = {
        (item["scenario"]["seed"], name): item
        for item in batch
        for name in info["candidates"]
    }
    for row in rows:
        item = expected.pop((row["seed"], row["policy"]))
        scenario = Scenario(**item["scenario"])
        check(row["state"] == item["state"], (path, "initial state"))
        check(row["difficulty"] == scenario.difficulty, (path, "difficulty"))
        check(row["success"] == (row["reason"] == "success"), (path, "outcome"))
        if row["success"] and not info["rolling"]:
            check(check_success(row), (path, row["seed"], "winning metrics"))
    check(not expected, (path, "missing episodes"))
    check(encode(report(rows)) == encode(stats), (path, "summary"))
    print(f"{path.name:14s} {len(batch):3d} scenarios, {len(rows):3d} episodes")
    return info, batch, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--replay-failures",
        action="store_true",
        help="replay every final failure and verify the exact trace and outcome",
    )
    parser.add_argument(
        "--history",
        action="store_true",
        help="also check every revision against Git history",
    )
    args = parser.parse_args()
    base = ROOT / "evidence"
    batches = []
    manifests = {}
    for path in sorted(base.glob("*/manifest.json")):
        info, batch, stats = check_folder(path.parent, args.history)
        batches.append(batch)
        manifests[path.parent.name] = (info, stats)
    isolate(batches)
    check(
        len({info["seed"] for info, _ in manifests.values()}) == len(manifests),
        "reused master seed",
    )
    for filename, splits in [
        ("frozen.json", ("test", "stress")),
        ("frozen2.json", ("test2", "stress2")),
        ("frozen3.json", HOLDOUTS),
    ]:
        lock = json.loads((base / filename).read_text())
        frozen = lock["revision"]
        if filename == "frozen3.json":
            check(
                lock["name"] == SELECTED and lock["splits"] == list(HOLDOUTS),
                "selected policy",
            )
            check(
                revision()["sources"] == frozen["sources"],
                "current sources differ from final policy",
            )
        check(
            lock["count"] == R.test_count and lock["threshold"] == R.pass_rate,
            "protocol",
        )
        for name in splits:
            info, stats = manifests[name]
            check(info["split"] == name and not info["rolling"], name)
            check(
                all(info[k] == v for k, v in frozen.items()), (name, "frozen version")
            )
            check(
                info["candidates"] == {lock["name"]: lock["policy"]},
                (name, "frozen controller"),
            )
            result = stats[lock["name"]]
            check(result["n"] == lock["count"], (name, "test size"))
            rates = [result["rate"]] + [
                v["rate"]
                for key in ["difficulty", "phases"]
                for v in result[key].values()
            ]
            print(
                name,
                result["wins"],
                "/",
                result["n"],
                "lowest rate",
                f"{min(rates):.1%}",
            )
            if name in HOLDOUTS:
                check(min(rates) >= lock["threshold"], (name, "below threshold"))
    if args.replay_failures:
        pending = []
        for split in HOLDOUTS:
            info, _ = manifests[split]
            cases = readlines(base / split / "scenarios.jsonl")
            rows = readlines(base / split / "episodes.jsonl")
            for case, row in zip(cases, rows, strict=True):
                if not row["success"]:
                    job = (case, SELECTED, Params(**info["candidates"][SELECTED]))
                    pending.append((job, row))
        with ProcessPoolExecutor(max_workers=8) as pool:
            for (_, saved), actual in zip(
                pending, pool.map(evaluate, [job for job, _ in pending]), strict=True
            ):
                check(
                    encode(saved) == encode(actual), (saved["seed"], "replay mismatch")
                )
        print(f"{len(pending)} final failures replayed exactly")
    print("Record audit passed.")


if __name__ == "__main__":
    main()
