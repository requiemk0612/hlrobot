"""Audit the frozen protocol, sampling, every result row and uncertainty estimates."""

import argparse
import json
from collections import Counter

import numpy as np

from hl.experiment import digest, encode
from hl.scene import ROOT

from .course import SPLITS
from .experiment import manifest, read, report, snapshot
from .judge import PHASES
from .rules import R


def verify(root, round_no=1):
    frozen = json.loads((root / f"frozen{round_no}.json").read_text())
    assert (
        frozen["count"] == R.test_count >= 100
        and frozen["rules"]["pass_rate"] == R.pass_rate >= 0.90
    )
    current = snapshot(list(frozen["policies"]))
    for key in ("sources", "policies", "rules", "compiler", "dependencies", "mujoco"):
        assert encode(current[key]) == encode(frozen[key]), key
    seen = set()
    buckets = {}
    for p in sorted(root.glob("*/manifest.json")):
        folder = p.parent
        meta = json.loads(p.read_text())
        name = meta["split"]
        n = meta["count"]
        lock = name in frozen["splits"]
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
                assert meta[key] == frozen[key]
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
            if entry["success"]:
                assert all(entry["phases"][k] for k in PHASES)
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
                )
        out = report(results)
        assert encode(out) == encode(json.loads((folder / "summary.json").read_text()))
        print(
            folder.name, ", ".join(f"{k} {r['wins']}/{r['n']}" for k, r in out.items())
        )
    assert all((root / name / "summary.json").exists() for name in frozen["splits"])
    print(
        len(seen) // 4,
        "unique seeds, initial states, bend layouts and obstacle patterns",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--round", type=int, default=1)
    args = parser.parse_args()
    verify(ROOT / "trail_evidence", args.round)
