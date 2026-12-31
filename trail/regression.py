"""Revisit every previous re-engagement failure after retiring the round."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from hl.experiment import digest, write_json
from hl.scene import ROOT

from .experiment import read, score, snapshot


def revisit(output, jobs):
    # This list is deliberately selected for failures. Its only purpose is
    # regression testing. Never use it to estimate chances on a new course.
    folder = ROOT / "trail_evidence" / "test2"
    cases = read(folder / "scenarios.jsonl")
    previous = read(folder / "results.jsonl")
    source = [r for r in previous if r["reason"] == "recovery"]
    meta = snapshot(["transfer"])
    tasks = [
        (r["index"], cases[r["index"]], "transfer", meta["policies"]["transfer"])
        for r in source
    ]
    with ProcessPoolExecutor(jobs) as pool:
        results = list(pool.map(score, tasks))
    for before, after in zip(source, results, strict=True):
        assert before["seed"] == after["seed"] and before["state"] == after["state"]
        for key in ("bends", "pushes", "pads", "barrier_positions", "fast"):
            assert before.get(key) == after.get(key)
    write_json(
        output,
        {
            "selection": "retired test2, every failure labelled recovery, development only",
            "original": digest((folder / "results.jsonl").read_bytes()),
            "version": meta,
            "rows": results,
        },
    )
    print(len(results), Counter(r["reason"] for r in results))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--jobs", type=int, default=4)
    args = p.parse_args()
    revisit(args.output, args.jobs)
