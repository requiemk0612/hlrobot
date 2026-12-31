"""Chronological MuJoCo replay with actual fork, contact and force readouts."""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("LP_NUM_THREADS", "2")
import argparse
import json
import math
import multiprocessing as mp
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import groupby
from pathlib import Path

import imageio_ffmpeg
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .course import Course, gap
from .display import place, scene_model
from .rules import R
from .signals import LIGHT_RANGE, lights


def load(file):
    with np.load(file) as data:
        return (
            Course(**json.loads(str(data["course"]))),
            data["trace"].view(np.recarray),
            data["poses"],
        )


def context(s, a):
    start, middle, back, final = s.bends
    if a.station < start - 2:
        return "mount" if a.station < 1 else "launch" if a.station < 35 else "pace"
    if a.station < middle + 2:
        return "turn1"
    if a.station < middle + 13:
        return "push1"
    if a.station < middle + 137:
        return "barriers"
    if a.station < middle + 163:
        return "push2"
    if a.station < s.stone[0] - 2.7:
        return "downhill"
    if a.station < s.stone[1] + 2:
        return "stone"
    if a.station < back - 2:
        return "approach"
    if a.station < final + 2:
        return "turn2"
    if a.station < final + 22:
        return "narrow"
    return ("mount", "pedal", "solo", "recover", "brake", "stand")[int(a.mode)]


LABELS = {
    "mount": "静止上车",
    "launch": "蹬踏起步",
    "pace": "平路测速",
    "turn1": "第一道回头弯",
    "turn2": "反向回头弯",
    "push1": "平地侧推",
    "push2": "上坡侧推",
    "barriers": "连续避障",
    "downhill": "下坡",
    "stone": "直角台阶",
    "approach": "入弯减速",
    "narrow": "窄道",
    "pedal": "双脚驱动",
    "solo": "单脚驱动",
    "recover": "重新接踏",
    "brake": "反向制动",
    "stand": "下车站稳",
}


def camera(s, a, tag):
    c = mj.MjvCamera()
    c.type = mj.mjtCamera.mjCAMERA_FREE
    azimuth, elevation, distance, ahead, z = 64, -15, 3.35, 0.25, 0.64
    if tag in ("mount", "stand"):
        azimuth, elevation, distance, ahead = -65, -14, 3.25, 0.04
    if tag in ("turn1", "turn2"):
        # Fixed compass bearing. The camera never rotates with the bicycle here.
        azimuth = math.degrees(s.angle) / 2 + math.copysign(90, s.angle)
        if tag == "turn2":
            azimuth += 180
        elevation, distance, ahead, z = -51, 8.65, 0.58, 0.31
    elif tag == "barriers":
        azimuth = math.degrees(s.angle) + 6
        elevation, distance, ahead, z = -30, 6.9, 1.56, 0.37
    elif tag in ("push1", "push2"):
        azimuth = math.degrees(s.angle) + 27
        elevation, distance, ahead, z = -17, 4.55, 0.58, 0.63
    elif tag in ("downhill", "approach"):
        azimuth = math.degrees(s.angle) - 71
        elevation, distance, ahead, z = -11, 4.6, 0.52, 0.56
    elif tag == "stone":
        azimuth = math.degrees(s.angle) + 84
        elevation, distance, ahead, z = -6, 2.61, 0.37, 0.56
    elif tag in ("narrow", "brake"):
        azimuth, elevation, distance, ahead, z = 32, -24, 4.8, 0.78, 0.52
    elif tag in ("solo", "recover"):
        azimuth = 95
    c.azimuth, c.elevation, c.distance = azimuth, elevation, distance
    c.lookat[:] = [
        a.x + ahead * math.cos(a.heading),
        a.y + ahead * math.sin(a.heading),
        a.z + z,
    ]
    return c


@lru_cache
def font(kind, size):
    folder = Path("/usr/share/fonts/truetype")
    file = {
        "zh": "droid/DroidSansFallbackFull.ttf",
        "bold": "dejavu/DejaVuSans-Bold.ttf",
        "mono": "dejavu/DejaVuSansMono-Bold.ttf",
    }[kind]
    return (
        ImageFont.truetype(str(folder / file), size)
        if (folder / file).exists()
        else ImageFont.load_default(size)
    )


def mixed_label(draw, xy, message, color, size, anchor="lm"):
    """Droid Sans Fallback omits Latin letters, digits and most SI symbols."""
    runs = []
    for latin, group in groupby(message, lambda c: ord(c) < 256):
        face = font("bold" if latin else "zh", round(size * 0.92) if latin else size)
        chunk = "".join(group)
        runs.append((face, chunk, draw.textlength(chunk, font=face)))
    x, y = xy
    if anchor == "rm":
        x -= sum(run[2] for run in runs)
    for face, chunk, width in runs:
        draw.text((x, y), chunk, fill=color, font=face, anchor="lm")
        x += width


INK = (9, 26, 33, 222)
LIGHT = "#f7fbf7"
GREEN = "#64f2c9"
GOLD = "#ffce64"


def overlay(frame, s, a, tag, rate, t):
    ui = ImageDraw.Draw(frame, "RGBA")
    w, _h = frame.size
    unit = w / 960

    def box(x, y, r, b, color=INK, radius=9):
        ui.rounded_rectangle(
            tuple(i * unit for i in (x, y, r, b)), radius=radius * unit, fill=color
        )

    def label(x, y, txt, color=LIGHT, size=18, kind="zh", anchor="lm"):
        ui.text(
            (x * unit, y * unit),
            txt,
            fill=color,
            font=font(kind, round(unit * size)),
            anchor=anchor,
        )

    def metric(name, value, col=GREEN):
        chunks.extend([(name, LIGHT, "zh"), (value, col, "mono")])

    box(20, 18, 287, 60)
    label(35, 39, "G1", GREEN, 21, "bold")
    label(79, 39, "/  HL", LIGHT, 15, "bold")
    label(145, 38, LABELS[tag], LIGHT, 19)
    box(545, 18, 940, 60)
    label(
        563,
        39,
        f"{a.time:6.2f} s   {max(0.0, a.station):5.1f} m   {a.along:4.2f} m/s",
        LIGHT,
        17,
        "mono",
    )
    label(922, 39, f"{rate:g}x", GOLD, 17, "mono", "rm")
    chunks = []
    if tag.startswith("turn"):
        k = 0 if tag == "turn1" else 2
        lo = int(np.searchsorted(t.station, s.bends[k] - 2))
        delta = math.degrees(a.yaw - t.yaw[lo])
        metric(
            "左转" if s.angle * (-1 if k else 1) > 0 else "右转", f"{abs(delta):5.1f}°"
        )
        metric("前叉", f"{math.degrees(a.steer):+4.1f}°", GOLD)
        metric("侧倾", f"{math.degrees(a.roll):+.1f}°")
    elif tag == "barriers":
        j = next((i for i, b in enumerate(s.obstacles) if b[0] > a.station - 1.6), 4)
        b = s.obstacles[j]
        metric("横移开口" if b[2] else "固定开口", f"{j + 1} / 5", GOLD)
        metric("横向偏移", f"{a.cross:+.2f} m")
        if -1.6 < b[0] - a.station <= R.sight:
            metric("开口位置", f"{gap(b, a.time):+.2f} m")
        if not j % 2 and lights(s) and -1.6 < b[0] - a.station <= LIGHT_RANGE:
            offset = lights(s)[j // 2]
            box(20, 69, 250, 109)
            label(35, 89, ("左侧" if offset > 0 else "右侧") + "感应垫亮灯", GREEN, 18)
            label(234, 89, f"{b[1] + offset:+.2f} m", LIGHT, 15, "mono", "rm")
        if a.mu < 1:
            metric("湿滑段", f"μ {a.mu:.2f}", GOLD)
    elif tag.startswith("push"):
        i = 0 if tag == "push1" else 1
        pos, force, duration = s.pushes[i]
        if a.station > pos and not a.push:
            metric("冲量", f"{force * duration * 0.001:+.2f} N·s", GOLD)
        else:
            metric("侧向推力", f"{a.push:+.1f} N", GOLD)
        metric("侧倾", f"{math.degrees(a.roll):+.2f}°")
        metric(
            "坡度",
            f"{s.grade * 100 if i and a.station >= s.middle + 144 else 0.0:.1f}%",
        )
    elif tag == "stone":
        metric("台阶高度", f"{1000 * s.stone[2]:.1f} mm", GOLD)
        for name, f in [("前轮台面载荷", a.frontStone), ("后轮台面载荷", a.rearStone)]:
            metric(name, f"{f:.0f} N")
    elif tag in ("mount", "stand"):
        metric("左脚地面载荷", f"{a.lf:.0f} N")
        metric("右脚地面载荷", f"{a.rf:.0f} N")
    else:
        metric("左脚踏力", f"{a.lp:.0f} N")
        metric("右脚踏力", f"{a.rp:.0f} N")
        metric("踏频", f"{a.cadence * 30 / math.pi:.0f} rpm", GOLD)
    widths = [
        ui.textlength(v, font=font(k, round(unit * 17))) / unit for v, _, k in chunks
    ]
    x = 35
    box(20, 473, x + sum(widths) + len(chunks) * 14, 514)
    for (v, col, k), size in zip(chunks, widths):
        label(x, 493, v, col, 17, k)
        x += size + (9 if k == "zh" else 19)
    box(21, 524, 939, 528, (255, 255, 255, 130), 2)
    box(21, 524, 22 + 917 * min(1.0, max(0, a.station) / (s.final + 80)), 528, GREEN, 2)
    if tag.startswith("turn"):
        # Fixed north, independent of the tracking camera.
        start, end = s.bends[(0 if tag == "turn1" else 2) :][:2]
        path = t[(t.station > start - 2.4) & (t.station < end + 2.4)][::50]
        if len(path) > 1:
            box(783, 347, 940, 514)
            scale = 122 / max(np.ptp(path.x), np.ptp(path.y), 1)
            x0 = (path.x.min() + path.x.max()) / 2
            y0 = (path.y.min() + path.y.max()) / 2

            def xy(x, y):
                return (
                    unit * (861 + scale * (x - x0)),
                    unit * (432 - scale * (y - y0)),
                )

            pts = [xy(x, y) for x, y in zip(path.x, path.y)]
            ui.line(pts, fill=(149, 173, 177, 160), width=round(5 * unit))
            done = pts[: np.searchsorted(path.time, a.time)]
            if len(done) > 1:
                ui.line(done, fill=GREEN, width=round(5 * unit))
            x, y = xy(a.x, a.y)
            ui.ellipse(
                [x - 6 * unit, y - 6 * unit, x + 6 * unit, y + 6 * unit], fill=GOLD
            )
            label(794, 362, "N ↑", LIGHT, 12, "bold")
    return frame


def render_frames(file, width, frames):
    s, t, poses = load(file)
    grid = s.grid()
    height = width * 9 // 16
    m = scene_model(s, width, height)
    d = mj.MjData(m)
    with mj.Renderer(m, height, width, max_geom=4000) as renderer:
        for i, rate in frames:
            a = t[i]
            tag = context(s, a)
            place(m, d, s, grid, poses[i], a)
            renderer.update_scene(d, camera=camera(s, a, tag))
            if a.push:
                sc = renderer.scene
                arrow = sc.geoms[sc.ngeom]
                anchor = d.xpos[16].copy()
                normal = np.array(
                    [-math.sin(a.heading), math.cos(a.heading), 0]
                ) * np.sign(a.push)
                mj.mjv_initGeom(
                    arrow,
                    mj.mjtGeom.mjGEOM_ARROW,
                    np.zeros(3),
                    np.zeros(3),
                    np.eye(3).ravel(),
                    np.array([1.0, 0.3, 0.05, 1.0], np.float32),
                )
                mj.mjv_connector(
                    arrow,
                    mj.mjtGeom.mjGEOM_ARROW,
                    0.045,
                    anchor - normal * 0.94,
                    anchor - normal * 0.20,
                )
                sc.ngeom += 1
            frame = Image.fromarray(renderer.render())
            yield overlay(frame, s, a, tag, rate, t)


def schedule(s, t, fps, mode):
    frames = []
    time = 0.0
    while time < len(t) - 1:
        i = round(time)
        a = t[i]
        tag = context(s, a)
        rate = 1.0
        if mode == "tour":
            rate = {
                "mount": 2,
                "launch": 5,
                "pace": 6,
                "turn1": 1.5,
                "turn2": 1.5,
                "barriers": 2,
                "push1": 2,
                "push2": 3,
                "downhill": 4,
                "approach": 4,
                "stone": 0.5,
                "narrow": 2,
                "brake": 3,
                "stand": 2,
            }.get(tag, 1)
            if a.push:
                rate = 0.25
            if (
                tag == "barriers"
                and min(abs(o[0] - a.station) for o in s.obstacles) > 5
            ):
                rate = 4
            if (
                tag == "barriers"
                and lights(s)
                and min(abs(b[0] - a.station) for b in s.obstacles[::2]) < 2
            ):
                rate = 0.75
        frames.append((i, rate))
        time += rate * 1000 / fps
    return frames


def chunk(job):
    src, dst, width, fps, frames = job
    pipe = imageio_ffmpeg.write_frames(
        dst,
        (width, width * 9 // 16),
        fps=fps,
        codec="libx264",
        quality=None,
        macro_block_size=1,
        output_params=["-crf", "19", "-preset", "veryfast", "-threads", "1"],
    )
    pipe.send(None)
    try:
        for frame in render_frames(src, width, frames):
            pipe.send(frame.tobytes())
    finally:
        pipe.close()
    return dst


def main():
    p = argparse.ArgumentParser()
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--mode", choices=["tour", "realtime"], default="tour")
    p.add_argument("--width", type=int, default=960)
    p.add_argument("--fps", type=int, default=24)
    p.add_argument("--jobs", type=int, default=5)
    p.add_argument("--start", type=float, default=0)
    p.add_argument("--end", type=float, default=1e5)
    args = p.parse_args()
    s, t, _ = load(args.input)
    frames = [
        (i, r)
        for i, r in schedule(s, t, args.fps, args.mode)
        if args.start <= i * 0.001 < args.end
    ]
    assert frames and args.width % 32 == 0
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory() as tmp:
        n = math.ceil(len(frames) / args.jobs)
        jobs = [
            (
                args.input,
                str(Path(tmp) / f"{j}.mp4"),
                args.width,
                args.fps,
                frames[j : j + n],
            )
            for j in range(0, len(frames), n)
        ]
        with ProcessPoolExecutor(args.jobs, mp_context=mp.get_context("spawn")) as pool:
            clips = list(pool.map(chunk, jobs))
        listing = Path(tmp) / "clips.txt"
        listing.write_text("".join(f"file '{clip}'\n" for clip in clips))
        subprocess.run(
            [
                imageio_ffmpeg.get_ffmpeg_exe(),
                "-loglevel",
                "error",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(listing),
                "-c",
                "copy",
                "-movflags",
                "+faststart",
                str(args.output),
            ],
            check=True,
        )
    print(args.output, len(frames), len(frames) / args.fps)


if __name__ == "__main__":
    main()
