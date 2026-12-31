"""Reproduce a recorded failure and render its last seconds with 1 ms checks."""

import argparse
import os

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("LP_NUM_THREADS", "2")
import json
import tempfile
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import ImageDraw

from hl.experiment import digest, encode, write_json
from hl.judge import first, longest, within
from hl.native import Params
from hl.scene import RADIUS

from .course import Course
from .experiment import judged_prefix, read
from .judge import judge
from .native import Gains, simulate
from .render import mixed_label, render_frames
from .rules import R


def inspect(folder, index, output, policy=None):
    expected = next(
        r
        for r in read(folder / "results.jsonl")
        if r["index"] == index and (not policy or policy == r["policy"])
    )
    if expected["success"]:
        raise ValueError("select an actual failure")
    params = json.loads((folder / "manifest.json").read_text())["policies"][
        expected["policy"]
    ]
    record = read(folder / "scenarios.jsonl")[index]["course"]
    s = Course(**record)
    t, w, _, q = simulate(s, Gains(**params[0]), Params(**params[1]), states=True)
    actual = judge(s, t, w)
    if any(encode(expected[k]) != encode(v) for k, v in actual.items()):
        raise RuntimeError("replay did not reproduce the archived episode")
    t = judged_prefix(t, actual)
    if (
        "trace_sha256" in expected
        and digest(memoryview(t).cast("B")) != expected["trace_sha256"]
    ):
        raise RuntimeError("1 ms trace mismatch")
    end = len(t)
    reason = actual["reason"]
    cause = {
        "fall": "摔倒",
        "recovery": "双脚连续接踏不足 3 秒",
        "one_foot": "单脚动作未达标",
        "speed": "高速不足 5 秒",
        "collision": "侵入障碍物",
        "wrong_pad": "未压中指定感应垫",
    }.get(reason, reason)
    info = {
        "split": s.split,
        "index": index,
        "policy": expected["policy"],
        "reason": reason,
        "time": actual["seconds"],
        "survived": actual["distance"],
    }
    if reason == "recovery":
        start = max(0, first(t.mode == 3) - 500)
        good = (
            (t.station <= s.final + R.trick[1])
            & (t.mode >= 3)
            & (t.lp > 0)
            & (t.rp > 0)
            & (t.along >= R.trick_speed)
            & (abs(t.roll) <= R.trick_roll)
            & (t.frontwheel > 0)
            & (t.backwheel > 0)
            & (t.cadence >= R.cadence_min)
        )
        info["max_dual_after_single"] = longest(good)
        count = np.arange(end) + 1
        continuous = (count - np.maximum.accumulate(np.where(good, 0, count))) * R.dt
        assert longest(good) < R.recover
    elif reason == "one_foot":
        start = max(0, first(t.mode == 2) - 450)
        end = min(end, first(t.mode == 3) + 650)
        t = t[:end]
        free = (
            within(t.station, np.array(R.trick) + s.final)
            & (t.frontwheel > 0)
            & (t.backwheel > 0)
            & (t.along >= R.trick_speed)
            & (abs(t.roll) <= R.trick_roll)
            & (t.rp == 0)
            & (t.rc >= R.free_height)
            & (t.rg >= R.free_distance)
        )
        info["longest_free"] = longest(free)
        n = round(R.one_foot / R.dt)

        def sliding_sum(values):
            sums = np.r_[0, np.cumsum(values)]
            return sums[n:] - sums[:-n]

        eligible = (
            (sliding_sum(free) == n)
            & (sliding_sum(t.lp > 0) >= n * R.loaded_fraction)
            & (sliding_sum(t.cadence) * R.dt >= R.single_turns * 2 * np.pi)
        )
        work = sliding_sum(t.lw)
        info["max_eligible_work"] = (
            float(max(work[eligible])) if eligible.any() else None
        )
        count = np.arange(end) + 1
        continuous = (count - np.maximum.accumulate(np.where(free, 0, count))) * R.dt
    elif reason == "speed":
        start = max(0, first(t.station >= R.level[0]) - 200)
        speed = t.along
        slip = np.maximum(abs(t.rear * RADIUS - speed), abs(t.front * RADIUS - speed))
        flags = {
            "in_section": within(t.station, R.level),
            "enough_speed": speed >= R.speed,
            "no_slip": slip <= R.slip_limit * speed,
            "working": (t.lp + t.rp > 0) & (t.cadence >= R.cadence_min),
            "loaded": (t.frontwheel > 0) & (t.backwheel > 0),
        }
        good = np.logical_and.reduce(list(flags.values()))
        assert longest(good) == actual["fast"]
        count = np.arange(end) + 1
        continuous = (count - np.maximum.accumulate(np.where(good, 0, count))) * R.dt
        info["longest_fast"] = actual["fast"]
        info["interruptions"] = [
            {
                "time": float(t.time[j]),
                "violations": [k for k, v in flags.items() if not v[j]],
            }
            for j in np.flatnonzero(good[:-1] & ~good[1:]) + 1
        ]
    else:
        start = max(0, end - 5000)
    diagnostics = []
    fps = 24
    frames = [
        (min(end - 1, start + round(i / (R.dt * fps))), 1)
        for i in range(round((end - start) * R.dt * fps))
    ] + [(end - 1, 1)]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "tail.npz"
        np.savez(path, course=encode(record), trace=t, poses=q[:end])
        output.parent.mkdir(exist_ok=True, parents=True)
        pipe = imageio_ffmpeg.write_frames(
            str(output),
            (960, 540),
            fps=fps,
            codec="libx264",
            quality=None,
            macro_block_size=1,
            output_params=["-crf", "20", "-preset", "veryfast", "-threads", "1"],
        )
        pipe.send(None)
        try:
            for (i, _), frame in zip(
                frames, render_frames(path, 960, frames), strict=True
            ):
                a = t[i]
                show = f"侧倾 {np.degrees(a.roll):+.1f}°"
                if reason == "recovery":
                    show = f"连续接踏 {continuous[i]:.3f} s"
                elif reason == "speed":
                    show = f"连续高速 {continuous[i]:.3f} s"
                elif reason == "one_foot":
                    show = f"连续离踏 {continuous[i]:.3f} s"
                ui = ImageDraw.Draw(frame, "RGBA")
                ui.rounded_rectangle((20, 67, 495, 109), 10, fill=(57, 19, 10, 223))
                mixed_label(
                    ui, (34, 88), f"失败回放   {cause}    /    {show}", "#ffc185", 18
                )
                pipe.send(frame.tobytes())
                diagnostics.append(
                    {
                        k: round(float(t[k][i]), 5)
                        for k in (
                            "time",
                            "station",
                            "roll",
                            "rate",
                            "steer",
                            "rear",
                            "front",
                            "phase",
                            "cadence",
                            "lp",
                            "rp",
                            "lf",
                            "rf",
                            "saturation",
                        )
                    }
                )
            for _ in range(fps):
                pipe.send(frame.tobytes())
        finally:
            pipe.close()
    write_json(output.with_suffix(".json"), {**info, "frames": diagnostics})
    print(info)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("index", type=int)
    p.add_argument("output", type=Path)
    p.add_argument("--policy")
    args = p.parse_args()
    inspect(args.folder, args.index, args.output, args.policy)
