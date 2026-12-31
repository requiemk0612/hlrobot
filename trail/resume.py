"""Append only missing manifest rows after an interrupted evaluation."""

import argparse
import fcntl
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from hl.experiment import digest, encode, write_json

from .experiment import read, report, score, snapshot
from .rules import R


def resume(folder, frozen, jobs):
    meta = json.loads((folder / "manifest.json").read_text())
    lock = json.loads(frozen.read_text())
    current = snapshot(list(lock["policies"]))
    for key in ("sources", "policies", "rules", "compiler", "mujoco", "dependencies"):
        if not encode(lock[key]) == encode(meta[key]) == encode(current[key]):
            raise ValueError(f"{key} mismatch")
    if (
        meta["split"] not in lock["splits"]
        or meta["count"] != lock["count"]
        or meta["count"] != R.test_count
    ):
        raise ValueError("holdout specification mismatch")
    source = folder / "scenarios.jsonl"
    cases = read(source)
    if (
        digest(source.read_bytes()) != meta["scenarios_sha256"]
        or len(cases) != R.test_count
    ):
        raise ValueError("changed sample list")
    saved = folder / "results.jsonl"
    with saved.open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rows = read(saved)
        expected = [
            (i, r, k, p)
            for i, r in enumerate(cases)
            for k, p in meta["policies"].items()
        ]
        if len(rows) >= len(expected):
            raise ValueError("already finished")
        for old, (i, r, k, _) in zip(rows, expected, strict=False):
            if (old["index"], old["policy"], old["seed"], old["state"]) != (
                i,
                k,
                r["course"]["seed"],
                r["state"],
            ):
                raise ValueError("unexpected prior row")
        with (folder / f"resume-{len(rows)}.json").open("x") as history:
            history.write(
                encode(
                    {
                        "retained": len(rows),
                        "prefix_sha256": digest(saved.read_bytes()),
                        "pending": len(expected) - len(rows),
                    }
                )
                + "\n"
            )
        with ProcessPoolExecutor(jobs) as pool:
            for row in pool.map(score, expected[len(rows) :]):
                f.write(encode(row) + "\n")
                f.flush()
                rows.append(row)
                print(folder.name, len(rows), row["reason"], flush=True)
        write_json(folder / "summary.json", report(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("frozen", type=Path)
    parser.add_argument("--jobs", type=int, default=10)
    args = parser.parse_args()
    resume(args.folder, args.frozen, args.jobs)
