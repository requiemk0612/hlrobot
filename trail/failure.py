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
from hl.judge import first, longest
from hl.native import Params

from .course import Course
from .experiment import judged_prefix, read
from .judge import judge
from .native import Gains, simulate
from .render import font, render_frames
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
                ui = ImageDraw.Draw(frame, "RGBA")
                ui.rounded_rectangle((20, 67, 495, 109), 10, fill=(57, 19, 10, 223))
                ui.text(
                    (34, 88),
                    f"失败回放   {cause}    /    {show}",
                    fill="#ffc185",
                    font=font("zh", 18),
                    anchor="lm",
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
