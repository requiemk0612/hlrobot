"""Film a matched steering experiment on a development ride from rest.

Only the left/right bit of the first observation changes. The numeric
simulation, model, route, disturbances and starting velocities are identical.
"""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("LP_NUM_THREADS", "1")
import argparse
import math
from dataclasses import astuple
from pathlib import Path

import imageio_ffmpeg
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from hl.experiment import digest, write_json
from hl.judge import first
from hl.native import Session
from hl.scene import ROOT, SPEED

from .course import Course, point
from .display import place, scene_model
from .experiment import RIDERS, read
from .native import FIELDS, data, lib
from .render import mixed_label
from .rules import R
from .signals import LIGHT_RANGE, MIN_PAD_LOAD, PAD_HALF, lights
from .world import model

W, H, FPS = 608, 432, 24
COLORS = ("#52ebc5", "#ffcb68")


def observe(s, side, policy):
    assert s.split.startswith("train") and side in (-1, 1)
    g, params = RIDERS[policy]
    sim = Session(s, params, model(s))
    state = digest(np.r_[sim.d.qpos, sim.d.qvel].round(10).tobytes())
    road = data(s)
    assert road[-4] == lights(s)[0] and road[-1] == LIGHT_RANGE
    road[-4] = side * abs(road[-4])
    n = round(60 / R.dt)
    raw = np.zeros((n, len(FIELDS)))
    poses = np.empty((n, sim.m.nq))
    limit, grid, gains = SPEED.astype(float), s.grid(), np.array(astuple(g), float)
    count = lib.runtrail(
        sim.p,
        sim.m._address,
        sim.d._address,
        n,
        raw.ctypes.data,
        poses.ctypes.data,
        limit.ctypes.data,
        road.ctypes.data,
        grid.ctypes.data,
        gains.ctypes.data,
        s.x,
        1,
        None,
    )
    if count < 0:
        raise RuntimeError("diverged")
    t = raw[:count].view([(k, "f8") for k in FIELDS]).reshape(-1).view(np.recarray)
    door, base = s.obstacles[0][:2]
    measurement = {"state": state, "light": road[-4], "target": base + road[-4]}
    for wheel, load in (("front", t.frontwheel), ("rear", t.backwheel)):
        k = first(t[wheel + "Station"] >= door)
        assert k < len(t) and load[k] > MIN_PAD_LOAD
        y = float(t[wheel + "Cross"][k])
        assert abs(y - measurement["target"]) <= PAD_HALF
        measurement[wheel] = y
        measurement[wheel + "_step"] = k
    return t, poses[:count], road[-4:-1], measurement


def scenes(s, trace, steps, common):
    t, poses, lamps, _ = trace
    grid, m = s.grid(), scene_model(s, W, H)
    d = mj.MjData(m)
    door, base = s.obstacles[0][:2]
    c = mj.MjvCamera()
    c.type = mj.mjtCamera.mjCAMERA_FREE
    c.azimuth = math.degrees(s.angle)
    with mj.Renderer(m, H, W, max_geom=4000) as renderer:
        for i in steps:
            a = t[i]
            place(m, d, s, grid, poses[i], a, signal_offsets=lamps)
            # Use the same world-space lens on both sides. A camera that
            # followed each bicycle laterally would hide the steering change.
            at = common[i]
            near = np.clip((8 - (door - at)) / 5, 0, 1)
            near = near**2 * (3 - 2 * near)
            c.distance = 6.9 - 2.20 * near
            c.elevation = -27 - 28 * near
            x, y, _ = point(grid, at + 1.6 - 1.3 * near, base * (0.5 + 0.5 * near))
            c.lookat[:] = [x, y, 0.43]
            renderer.update_scene(d, camera=c)
            yield Image.fromarray(renderer.render())


def compare(output, policy):
    row = read(ROOT / "trail_evidence/transfer/scenarios.jsonl")[0]
    s = Course(**row["course"])
    pair = [observe(s, side, policy) for side in (1, -1)]
    a, b = [r[0] for r in pair]
    door = s.obstacles[0][0]
    onset = first(a.station >= door - LIGHT_RANGE)
    np.testing.assert_array_equal(a[:onset], b[:onset])
    np.testing.assert_array_equal(pair[0][1][: onset + 1], pair[1][1][: onset + 1])
    results = [x[3] for x in pair]
    assert results[0]["state"] == results[1]["state"] == row["state"]
    delta = results[0]["rear"] - results[1]["rear"]
    end = max(r["rear_step"] for r in results) + 500
    assert min(len(a), len(b)) >= end and delta > 0.40
    output.parent.mkdir(exist_ok=True, parents=True)
    stats = {
        "archive": "transfer",
        "index": 0,
        "policy": policy,
        "seed": s.seed,
        "identical_steps": onset,
        "first_difference": first(a.target != b.target),
        "rear_delta": delta,
        "observations": results,
    }
    write_json(output.with_suffix(".json"), stats)
    print(stats, flush=True)
    # Render each side separately to avoid switching GL contexts.
    steps = []
    k = onset - 900
    while k < end:
        i = round(k)
        rate = 2.0 if onset + 350 < i < end - 1400 else 0.7
        steps.append(i)
        k += rate / (FPS * R.dt)
    common = (a.station[:end] + b.station[:end]) / 2
    left = list(scenes(s, pair[0], steps, common))
    movie = imageio_ffmpeg.write_frames(
        str(output),
        (2 * W + 48, H + 212),
        fps=FPS,
        codec="libx264",
        quality=None,
        macro_block_size=1,
        output_params=["-crf", "18", "-threads", "1"],
    )
    movie.send(None)
    try:
        for i, l, r in zip(steps, left, scenes(s, pair[1], steps, common), strict=True):
            frame = Image.new("RGB", (2 * W + 48, H + 212), "#0b1c22")
            draw = ImageDraw.Draw(frame)

            def label(x, y, msg, color="#f7fcfb", size=21, anchor="lm", draw=draw):
                mixed_label(draw, (x, y), msg, color, size, anchor)

            label(20, 34, "同一初态，第一盏灯改变骑行路线", size=27)
            label(
                2 * W + 28,
                34,
                f"G1   /   训练对照    {a.time[i]:.2f} s",
                color="#a0bfbe",
                anchor="rm",
            )
            for j, (im, trace, caption, color, record) in enumerate(
                zip((l, r), (a, b), ("左灯", "右灯"), COLORS, results, strict=True)
            ):
                x = 16 + (W + 16) * j
                frame.paste(im, (x, 73))
                draw.rounded_rectangle((x + 14, 88, x + 123, 127), 8, fill="#0b1c22")
                label(
                    x + 26,
                    107,
                    caption + "亮起" if i >= onset else "等待亮灯",
                    color=color,
                )
                label(x + 6, H + 105, f"车架横向位置    {trace.cross[i]:+.2f} m", color)
                if i >= record["rear_step"]:
                    label(x + W - 8, H + 105, "前后轮命中", color, anchor="rm")
            label(
                20,
                H + 148,
                "同一路线、同一侧推、同一控制器。从车旁静止出发，亮灯前逐毫秒轨迹一致。",
                color="#bed1d1",
                size=20,
            )
            show = (
                f"两次的后轮过线位置相差 {delta * 100:.1f} cm"
                if i >= end - 500
                else f"距第一道开口 {max(door - common[i], 0):.1f} m"
            )
            label(20, H + 186, show, size=22)
            label(
                2 * W + 28,
                H + 186,
                "横向位置以中线为零，向左为正   ·   变速回放",
                color="#a0bfbe",
                size=18,
                anchor="rm",
            )
            movie.send(frame.tobytes())
        for _ in range(FPS * 2):
            movie.send(frame.tobytes())
    finally:
        movie.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--policy", default="transfer", choices=RIDERS)
    args = p.parse_args()
    compare(args.output, args.policy)
