"""Audit the frozen protocol, sampling, every result row and uncertainty estimates."""

import argparse
import json
import subprocess
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from hl.experiment import digest, encode
from hl.scene import ROOT

from .course import SPLITS
from .experiment import manifest, read, report, score, snapshot
from .judge import PHASES
from .rules import R
from .signals import MIN_PAD_LOAD, PAD_HALF, PATTERNS


def verify(root, round_no, replay_failures=False, jobs=4, history=True):
    frozen = json.loads((root / f"frozen{round_no}.json").read_text())
    assert (
        frozen["count"] == R.test_count >= 100
        and frozen["rules"]["pass_rate"] == R.pass_rate >= 0.90
    )
    current = snapshot(list(frozen["policies"]))
    for key in ("sources", "policies", "rules", "compiler", "dependencies", "mujoco"):
        assert encode(current[key]) == encode(frozen[key]), key
    if not history:
        print("Skipping historical Git objects. Checking all current source hashes.")
    previous = {}
    for path in sorted(root.glob("frozen*.json")):
        old = json.loads(path.read_text())
        if history and old["git"] != frozen["git"]:
            for name, expected in old["sources"].items():
                assert (
                    digest(
                        subprocess.check_output(
                            ["git", "show", old["git"] + ":" + name], cwd=ROOT
                        )
                    )
                    == expected
                )
        previous.update({k: old for k in old["splits"]})
    seen = set()
    buckets = {}
    reruns = []
    successes = {}
    for p in sorted(root.glob("*/manifest.json")):
        folder = p.parent
        meta = json.loads(p.read_text())
        name = meta["split"]
        n = meta["count"]
        lock = previous.get(name)
        if lock:
            assert n == R.test_count
            for key in (
                "sources",
                "policies",
                "rules",
                "compiler",
                "dependencies",
                "mujoco",
                "git",
            ):
                assert meta[key] == lock[key]
        assert (
            digest((folder / "scenarios.jsonl").read_bytes())
            == meta["scenarios_sha256"]
        )
        samples = read(folder / "scenarios.jsonl")
        assert len(samples) == n and not meta["rejections"]
        # Rebuild the actual MuJoCo start at zero velocity from the recorded master.
        assert encode(samples) == encode(manifest(meta["master"], name, n))
        for row in samples:
            course = row["course"]
            if not name.endswith("1"):
                seq = sum(1 << j for j, x in enumerate(row["signals"]) if x > 0)
                assert seq in PATTERNS[SPLITS.index(name) % 4]

            token = (
                course["seed"],
                row["state"],
                encode(course["obstacles"]),
                encode(course["bends"]),
            )
            assert all(k not in seen for k in token)
            seen.update(token)
            assert course["split"] == name
            for field in ("family", "pattern"):
                group = course[field]
                assert group % R.parts == SPLITS.index(name)
                assert buckets.setdefault((field, group), name) == name
            # Audit the numeric angle and both sweep frequencies, independent of labels.
            for value, bounds in [
                (abs(np.degrees(course["angle"])), R.angle_deg),
                *((o[3], R.moving_hz) for o in course["obstacles"] if o[2]),
            ]:
                tag = int((value - bounds[0]) / np.ptp(bounds) * R.parts * R.bins)
                assert tag % R.parts == SPLITS.index(name)
        for path in folder.glob("resume-*.json"):
            history = json.loads(path.read_text())
            prefix = (folder / "results.jsonl").read_bytes().splitlines(keepends=True)
            assert (
                digest(b"".join(prefix[: history["retained"]]))
                == history["prefix_sha256"]
            )
            assert history["retained"] + history["pending"] == n
        results = read(folder / "results.jsonl")
        assert len(results) == n * len(meta["policies"])
        assert Counter((r["index"], r["policy"]) for r in results) == Counter(
            (i, k) for i in range(n) for k in meta["policies"]
        )
        for entry in results:
            sample = samples[entry["index"]]
            s = sample["course"]
            assert entry["state"] == sample["state"] and entry["seed"] == s["seed"]
            assert entry["success"] == (entry["reason"] == "success")
            if name in frozen["splits"]:
                if round_no >= 3 and entry["reason"] != "simulation_error":
                    assert len(bytes.fromhex(entry["trace_sha256"])) == 32
                if replay_failures and not entry["success"]:
                    policy = entry["policy"]
                    reruns.append(
                        (
                            (entry["index"], sample, policy, meta["policies"][policy]),
                            entry,
                        )
                    )
            if entry["success"]:
                assert all(entry["phases"][k] for k in PHASES)
                if not name.endswith("1"):
                    assert entry["phases"]["signals"] and len(entry["pads"]) == 3
                    for pad in entry["pads"]:
                        assert (
                            max(map(abs, pad["errors"])) <= PAD_HALF
                            and min(pad["loads"]) > MIN_PAD_LOAD
                        )
                assert entry["distance"] >= s["bends"][-1] + R.stop[0] - s["x"]
                assert entry["fast"] >= R.sustain and entry["stand"] >= R.stand
                assert len(entry["bends"]) == 2 and all(
                    b["yaw"] >= R.yaw_change and b["fork_seconds"] >= R.fork_duration
                    for b in entry["bends"]
                )
                assert (
                    entry["gates"] == 12
                    and entry["clearance"] > 0
                    and entry["narrow_clearance"] >= 0
                )
                assert min(entry["step_load_seconds"]) >= R.top_time
                assert len(entry["pushes"]) == 2
                for push, (_, force, steps) in zip(
                    entry["pushes"], s["pushes"], strict=True
                ):
                    assert (
                        push["impulse"] == force * steps * R.dt
                        and push["seconds"] <= R.recovery_by
                    )
                assert (
                    entry["turns"] >= R.min_turns
                    and entry["active"] >= R.pedal_fraction
                )
                assert (
                    entry["single_duration"] >= R.one_foot
                    and entry["single_work"] >= R.single_work
                )
                assert (
                    entry["max_actuator_fraction"] <= 1 + R.limit_tol
                    and entry["max_joint_fraction"] <= 1 + R.limit_tol
                    and entry["min_joint_margin"] >= -R.limit_tol
                    and entry["brake_work"] >= R.brake_work
                    and entry["seconds"] <= R.finish_by
                )
        out = report(results)
        if name in frozen["splits"]:
            successes[name] = next(iter(out.values()))["rate"]
        assert encode(out) == encode(json.loads((folder / "summary.json").read_text()))
        print(
            folder.name, ", ".join(f"{k} {r['wins']}/{r['n']}" for k, r in out.items())
        )
    assert all((root / name / "summary.json").exists() for name in frozen["splits"])
    print(
        len(seen) // 4,
        "unique seeds, initial states, bend layouts and obstacle patterns",
    )
    if replay_failures:
        with ProcessPoolExecutor(jobs) as pool:
            for row, (_, expected) in zip(
                pool.map(score, (x[0] for x in reruns)), reruns, strict=True
            ):
                if "trace_sha256" not in expected:
                    row.pop("trace_sha256", None)
                assert encode(row) == encode(expected), (
                    expected["seed"],
                    expected["index"],
                )
        print(len(reruns), "failure replays verified")
    primary = successes[f"test{round_no}"]
    print(
        "Standard ride criterion", "PASS" if primary >= R.pass_rate else "FAIL", primary
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--round",
        type=int,
        default=max(
            int(p.stem[-1]) for p in (ROOT / "trail_evidence").glob("frozen*.json")
        ),
    )
    parser.add_argument("--replay-failures", action="store_true")
    parser.add_argument(
        "--history",
        action=argparse.BooleanOptionalAction,
        default=(ROOT / ".git").exists(),
        help="also check older source revisions (on by default in a Git checkout)",
    )
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    verify(
        ROOT / "trail_evidence",
        args.round,
        args.replay_failures,
        args.jobs,
        args.history,
    )
