"""Render a verified NPZ. This separate display model never runs scored physics."""

import argparse
import json
import math
import os
import subprocess
import tempfile
from pathlib import Path
from xml.etree import ElementTree as ET

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("LP_NUM_THREADS", "5")
import mujoco as mj
import numpy as np

from hl.judge import progress
from hl.meshes import CACHE
from hl.rules import RULES as R
from hl.scenario import Scenario, center, obstacle
from hl.scene import ROOT, add, model

BLACK = ".055 .08 .105 1"
MINT = ".015 .66 .57 1"
GOLD = "1 .61 .09 1"
WHITE = ".95 .98 1 1"
RED = "1 .22 .07 1"


def item(node, kind, size, color, **kw):
    return add(
        node, "geom", type=kind, size=size, rgba=color, contype=0, conaffinity=0, **kw
    )


def display_model(s, width, height, simple):
    sim = model(s.grade, flat=bool(s.speed))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "scene.xml"
        mj.mj_saveLastXML(str(path), sim)
        root = ET.parse(path).getroot()
    style_rider(root, width, height, simple)
    world = root.find("worldbody")
    # Road paint and flags are purely visual. The scorer uses solid volumes.
    # A finite slab also covers the finish, beyond the rendered plane's extent.
    ground = world.find("geom[@name='ground']")
    ground.attrib.update(type="box", pos="120 0 -.05", size="155 38 .05")
    for name in ("ground", "slope0", "slope1"):
        world.find(f"geom[@name='{name}']").set("rgba", ".32 .395 .44 1")

    def z(x):
        return 0 if s.speed else s.grade * max(0, min(x - R.hill[0], R.hill[2] - x))

    def box(p, size, color, **kw):
        item(world, "box", size, color, pos=p, **kw)

    for side in (-1, 1):
        box([120, side * 22.2, 0], [158, 16, 0.015], ".31 .54 .40 1")

    for i in range(-5, 250):
        y = float(center(s, i + 0.5))
        dy = float(center(s, i + 1) - center(s, i))
        h = z(i + 0.5)
        rot = [0, -math.atan(z(i + 1) - z(i)), math.atan(dy)]
        for side in (-1, 1):
            narrow = R.narrow[0] <= i < R.narrow[1]
            w = R.narrow_half if narrow else R.half_width
            box(
                [i + 0.5, y + side * w, h + 0.005],
                [0.503 * math.hypot(1, dy), 0.033, 0.004],
                GOLD if narrow else WHITE,
                euler=rot,
            )
            if i % 5 == 0:
                box([i + 0.5, y + side * 2.7, h + 0.015], [0.035, 0.15, 0.008], WHITE)
        if i % 2 == 0 and not R.stop[0] <= i < R.stop[1]:
            box([i + 0.5, y, h + 0.003], [0.33, 0.016, 0.003], ".7 .77 .8 1", euler=rot)
        if i % 5 == 0:
            for side in [-1, 1]:
                box([i, y + side * 4.1, h + 0.16], [0.13, 0.13, 0.15], ".19 .27 .31 1")
                box([i, y + side * 4.1, h + 0.33], [0.13, 0.13, 0.03], MINT)
        if R.stop[0] <= i < R.stop[1]:
            box([i + 0.5, y, 0.003], [0.502, 2.34, 0.003], ".12 .50 .44 1")
        if R.level[0] <= i < R.level[1] or R.trick[0] <= i < R.trick[1]:
            for side in (-1, 1):
                box(
                    [i + 0.5, y + side * 2.29, 0.004],
                    [0.5, 0.045, 0.004],
                    MINT if i < 100 else GOLD,
                )
    for gx in s.gates:
        gy = float(center(s, gx))
        for side in (-1, 1):
            x, y, h = gx, gy + side * (R.gate_half + 0.044), z(gx)
            item(world, "cylinder", [0.043, 0.69], GOLD, pos=[x, y, h + 0.69])
            for r in (0.23, 1.17):
                item(world, "cylinder", [0.044, 0.065], BLACK, pos=[x, y, h + r])
            box([x, y + side * 0.14, h + 1.31], [0.025, 0.14, 0.085], GOLD)
    for j, (x, *_) in enumerate(s.obstacles):
        b = add(world, "body", name=f"object{j}", pos=[x, 0, z(x)], mocap="true")
        item(b, "cylinder", [R.obstacle_radius, 0.56], RED, pos=[0, 0, 0.56])
        for r in (0.2, 0.86):
            item(b, "cylinder", [R.obstacle_radius + 0.002, 0.06], WHITE, pos=[0, 0, r])
    m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    assert m.nq == sim.nq
    return m


def style_rider(root, width, height, simple):
    """Add visual meshes to a replay copy without touching simulation dynamics."""
    world = root.find("worldbody")

    def body(name):
        return world.find(f".//body[@name='{name}']")

    add(root, "statistic", extent=5, center=[0, 0, 0.6])
    visual = add(root, "visual")
    add(visual, "global", offwidth=width, offheight=height, fovy=38)
    add(visual, "quality", offsamples=2, shadowsize=2048, numslices=12, numstacks=6)
    add(visual, "map", shadowclip=2.3, znear=0.008, zfar=28, fogstart=3.0, fogend=7.5)
    add(visual, "rgba", fog=".79 .85 .88 1")
    add(
        visual,
        "headlight",
        ambient=[0.48, 0.48, 0.50],
        diffuse=[0.5, 0.51, 0.52],
        specular=[0.22, 0.22, 0.21],
    )
    asset = add(root, "asset")
    add(
        asset,
        "texture",
        type="skybox",
        builtin="gradient",
        rgb1=[0.43, 0.67, 0.82],
        rgb2=[0.88, 0.91, 0.92],
        width=256,
        height=256,
    )
    light = world.find("light")
    light.set("dir", ".33 -.23 -1")
    light.set("diffuse", ".56 .54 .50")
    light.set("castshadow", "true")
    if not simple:
        original = ET.parse(ROOT / "assets/g1/g1.xml")
        for node in original.findall("asset/mesh"):
            src = ROOT / "assets/g1/display" / node.get("file")
            if not src.exists():
                src = CACHE / node.get("file")
            if not src.exists():
                raise FileNotFoundError(
                    "Use python -m hl.meshes first, or choose --simple"
                )
            node.set("file", str(src))
            add(asset, "mesh", **node.attrib)
        for b in original.iter("body"):
            dst = body(b.get("name"))
            for g in list(dst.findall("geom")):
                dst.remove(g)
            for g in b.findall("geom[@class='visual']"):
                color = BLACK if g.get("material") == "black" else ".82 .86 .90 1"
                if "hand" in g.get("mesh"):
                    color = BLACK
                add(
                    dst,
                    "geom",
                    type="mesh",
                    rgba=color,
                    contype=0,
                    conaffinity=0,
                    **{
                        k: v
                        for k, v in g.attrib.items()
                        if k in ["mesh", "pos", "quat"]
                    },
                )
    for name in ("rear", "front"):
        wheel = body(name)
        for g in list(wheel.findall("geom")):
            wheel.remove(g)
        for i in range(48):
            a, b = 2 * np.pi * np.array([i, i + 1]) / 48

            def pt(r, angle):
                return [r * math.cos(angle), 0, r * math.sin(angle)]

            item(wheel, "capsule", 0.03, BLACK, fromto=pt(0.21, a) + pt(0.21, b))
            item(
                wheel,
                "capsule",
                0.009,
                ".69 .75 .77 1",
                fromto=pt(0.187, a) + pt(0.187, b),
            )
            if i % 3 == 0:
                item(
                    wheel,
                    "capsule",
                    0.0035,
                    ".26 .28 .33 1",
                    fromto=[0, 0, 0] + pt(0.19, a),
                )
        item(wheel, "cylinder", [0.033, 0.042], BLACK, quat=[1, 1, 0, 0])
        item(wheel, "sphere", 0.014, GOLD, pos=[0.174, 0, 0])
    for i in [-1, 1]:
        item(
            body("fork"),
            "capsule",
            0.014,
            MINT,
            fromto=[0, 0, 0.015, -0.025, i * 0.045, -0.21],
        )
        item(
            body("bike"),
            "capsule",
            0.013,
            MINT,
            fromto=[-0.32, i * 0.045, 0.24, -0.04, i * 0.021, 0.074],
        )
        item(
            body("bike"),
            "capsule",
            0.005,
            BLACK,
            fromto=[-0.32, 0.045, 0.24 + i * 0.03, 0.396, 0.045, 0.232 + i * 0.0705],
        )
    item(
        body("crank"),
        "cylinder",
        [0.071, 0.006],
        BLACK,
        pos=[0, 0.044, 0],
        quat=[1, 1, 0, 0],
    )
    item(body("bike"), "capsule", 0.018, MINT, fromto=[0.79, 0, 0.45, 0.845, 0, 0.45])
    item(body("bar"), "capsule", 0.012, MINT, fromto=[0, 0, -0.065, 0, 0, -0.038])


def camera(x, z, y, heading):
    c = mj.MjvCamera()
    c.type = mj.mjtCamera.mjCAMERA_FREE
    c.elevation = -16
    c.azimuth = 77
    c.distance = 3.25
    ahead = 0.24
    if 81 < x < 172:
        c.azimuth = 24 + math.degrees(heading)
        c.distance = 5.45
        c.elevation = -23
        ahead = 1.23
    elif 15 < x < 81:
        c.azimuth = 57
        c.elevation = -17
        c.distance = 4.0
        ahead = 0.44
    elif x > 224 or x < 2:
        c.azimuth = -64
        c.elevation = -17
        c.distance = 3.2
    c.lookat[:] = [x + ahead, y + 0.04, z + 0.63]
    return c


def frames(path, width, height, fps, simple, start, length):
    from PIL import Image, ImageDraw, ImageFont

    data = np.load(path)
    t = data["metrics"].view(np.recarray)
    s = Scenario(**json.loads(str(data["scenario"])))
    poses = data["poses"]
    distance, along, _ = progress(s, t)
    m = display_model(s, width, height, simple)
    d = mj.MjData(m)
    fontdir = Path("/usr/share/fonts/truetype")

    def font(file, size):
        p = fontdir / file
        return (
            ImageFont.truetype(str(p), size)
            if p.exists()
            else ImageFont.load_default(size)
        )

    bold = font("dejavu/DejaVuSans-Bold.ttf", 20)
    mono = font("dejavu/DejaVuSansMono.ttf", 17)
    sub = font("droid/DroidSansFallbackFull.ttf", 19)
    labels = ["左脚", "右脚"]
    if not (fontdir / "droid/DroidSansFallbackFull.ttf").exists():
        labels = ["L", "R"]
    stop = min(len(t) * R.dt, start + length)
    with mj.Renderer(m, height, width, max_geom=3000) as scene:
        for ts in np.arange(start, stop, 1 / fps):
            i = min(len(t) - 1, round(ts / R.dt))
            a = t[i]
            d.qpos[:] = poses[i]
            for j, o in enumerate(s.obstacles):
                d.mocap_pos[j, 1] = obstacle(s, o, a.time)
            m.light_pos[0] = [a.x, a.y, a.z + 5]
            m.stat.center[:] = [a.x, a.y, a.z + 0.55]
            mj.mj_forward(m, d)
            c = camera(a.x, a.z, a.y, a.yaw)
            scene.update_scene(d, camera=c)
            frame = Image.fromarray(scene.render())
            ui = ImageDraw.Draw(frame, "RGBA")
            ui.rectangle((0, 0, width, 46), fill=(8, 22, 31, 227))
            ui.text((17, 11), "HL   /   G1", font=bold, fill="#55e7c5")
            label = [
                "扶车上车",
                "蹬踏骑行",
                "单脚驱动",
                "双脚复位",
                "反向制动",
                "下车站立",
            ][int(a.mode)]
            if int(a.mode) == 1:
                if 35 <= a.x <= 87:
                    label = "平路测速"
                if 94 <= a.x < 130:
                    label = "坡道避障"
                if 130 <= a.x < 160:
                    label = "连续弯道"
                if 164 <= a.x <= 171:
                    label = "窄道通行"
                if s.grip[0] <= a.x <= s.grip[1]:
                    label = "低附着路面"
            if labels[0] == "L":
                label = ["Mount", "Ride", "One foot", "Recover", "Brake", "Stand"][
                    int(a.mode)
                ]
            ui.text((153, 11), label, font=sub, fill="white")
            ui.text(
                (width - 19, 23),
                f"{a.time:05.2f} s    {max(0, distance[i]):6.1f} m    {abs(along[i]):4.2f} m/s",
                anchor="rm",
                font=mono,
                fill="white",
            )
            if a.mode in (1, 2, 3, 4):
                ui.rounded_rectangle(
                    (14, height - 58, 289, height - 20), radius=8, fill=(8, 22, 31, 211)
                )
                for j, force in enumerate([a.lp, a.rp]):
                    x = 31 + 73 * j
                    ui.ellipse(
                        (x - 5, height - 44, x + 5, height - 34),
                        fill="#55e7c5" if force > 0 else "#677783",
                    )
                    ui.text((x + 12, height - 51), labels[j], font=sub, fill="white")
                ui.text(
                    (275, height - 39),
                    f"{a.cadence * 30 / np.pi:3.0f} rpm",
                    font=mono,
                    anchor="rm",
                    fill="white",
                )
            ui.rectangle((0, height - 6, width, height), fill=(8, 22, 31, 205))
            ui.rectangle(
                (0, height - 6, max(0, width * ts / (len(t) * R.dt)), height),
                fill="#55e7c5",
            )
            yield frame


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("path", type=Path)
    a.add_argument("output", type=Path)
    a.add_argument("--fps", type=int, default=24)
    a.add_argument("--simple", action="store_true")
    a.add_argument("--start", type=float, default=0.0)
    a.add_argument("--length", type=float, default=100.0)
    args = a.parse_args()
    width, height = 960, 540
    stream = frames(
        args.path, width, height, args.fps, args.simple, args.start, args.length
    )
    if args.output.suffix == ".png":
        next(stream).save(args.output)
        stream.close()
        return
    import imageio_ffmpeg

    cmd = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(args.fps),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-threads",
        "3",
        "-preset",
        "fast",
        "-crf",
        "19",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(args.output),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for idx, frame in enumerate(stream):
            proc.stdin.write(frame.tobytes())
            if idx % 240 == 0:
                print(idx, "frames", flush=True)
    if proc.returncode:
        raise RuntimeError("encoding failed")


if __name__ == "__main__":
    main()
