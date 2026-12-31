"""Title and encode the 36-second cut from the cinema frames and measured data."""

import argparse
import json
import math
import subprocess
from functools import lru_cache
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from hl.experiment import digest
from hl.scene import ROOT

from .cinema import CUTS, FPS, edit
from .experiment import read

LIME = "#d5ff39"
ORANGE = "#ffad52"
WHITE = "#f3f7f2"
INK = "#07151c"
W, H = 1920, 1080
SHOTS = edit()
RATES = {
    name: (hi - lo) / (end - start)
    for (name, end, lo, hi), start in zip(
        CUTS, [0] + [x[1] for x in CUTS[:-1]], strict=True
    )
}
FACES = {
    "cn": "truetype/droid/DroidSansFallbackFull.ttf",
    "big": "opentype/urw-base35/NimbusSansNarrow-BoldOblique.otf",
    "text": "truetype/dejavu/DejaVuSans-Bold.ttf",
    "mono": "truetype/dejavu/DejaVuSansMono-Bold.ttf",
}
# A slight lift in the highlights and cool shadows.
LUT = [
    int(np.interp(i, [0, 36, 100, 180, 255], points))
    for points in (
        [3, 26, 97, 192, 255],
        [10, 34, 104, 194, 255],
        [16, 41, 107, 192, 251],
    )
    for i in range(256)
]


@lru_cache(None)
def face(key, size):
    return ImageFont.truetype(str(Path("/usr/share/fonts") / FACES[key]), size)


@lru_cache(None)
def shade(left):
    x, y = np.meshgrid(np.linspace(0, 1, W), np.linspace(0, 1, H))
    dim = (
        0.64 * np.clip(1 - y * 4.6, 0, 1) ** 1.65
        + 0.73 * np.clip(1 - (1 - y) * 3.8, 0, 1) ** 1.6
    )
    if left:
        dim = np.maximum(dim, 0.86 * np.clip((0.61 - x) * 2.0, 0, 1))
    else:
        dim = np.maximum(
            dim, 0.24 * np.clip(1 - x * 2.2, 0, 1) * np.clip((y - 0.56) * 2.9, 0, 1)
        )
    return Image.fromarray(np.uint8(255 * dim))


def draw_frame(folder, k, t, result, score):
    name, u, i = SHOTS[k]
    a = t[i]
    photo = Image.open(folder / f"{k:04}-0.jpg")
    if name == "choice":
        pair = Image.new("RGB", (photo.width * 2, photo.height))
        pair.paste(photo)
        pair.paste(Image.open(folder / f"{k:04}-1.jpg"), (photo.width, 0))
        photo = pair
    if photo.size != (W, H):
        photo = photo.resize((W, H))
    im = photo.point(LUT)
    im.paste((4, 17, 24), (0, 0, W, H), shade(name in ("hero", "end")))
    ui = ImageDraw.Draw(im, "RGBA")

    def word(x, y, string, kind="text", size=34, color=WHITE, anchor="lm", stroke=0):
        f = face(kind, size)
        ui.text(
            (x, y),
            string,
            font=f,
            fill=color,
            anchor=anchor,
            stroke_width=stroke,
            stroke_fill=color,
        )
        return x + ui.textlength(string, font=f)

    def tag(x, y, w, h, fill, shear=14):
        ui.polygon(
            ((x + shear, y), (x + w + shear, y), (x + w, y + h), (x, y + h)), fill=fill
        )

    def title(x, y, string, size=66, color=WHITE):
        word(x, y, string, "cn", size, color, stroke=max(1, size // 35))

    def mark(x, y):
        for j in range(3):
            tag(x + 22 * j, y, 12, 30, LIME if j != 1 else WHITE, 10)

    def metric(text, units, caption, x=82):
        title(x, 841, caption, 48)
        right = word(x - 4, 955, text, "big", 148, LIME)
        if units:
            word(right + 24, 980, units, "text", 39)

    if name == "hero":
        x = 85 - int(55 * max(0, 1 - u * 6) ** 3)
        mark(x, 83)
        word(x + 98, 99, "HEURISTIC LEARNING", "text", 30)
        word(x - 19, 454, "G1", "big", 386, LIME)
        title(x, 662, "山 路 骑 行", 91)
        ui.rectangle((x, 758, x + 174, 766), LIME)
        word(x, 836, "UNITREE   /   MuJoCo", "text", 37)
        title(x, 910, "机器人骑行仿真", 34)
    elif name == "end":
        mark(88, 99)
        word(192, 114, "G1   /   MuJoCo", "text", 33)
        title(90, 282, "全程成绩", 73)
        for j, (key, label) in enumerate([("test3", "标准组"), ("stress3", "压力组")]):
            y = 478 + j * 186
            title(94, y, label, 53)
            x = word(355, y, str(score[key]), "big", 150, LIME)
            word(x + 28, y + 21, "/ 100", "mono", 49)
        title(92, 872, "同一个控制器，两组独立路线", 38)
        word(92, 958, "HEURISTIC LEARNING", "text", 29, LIME)
    elif name == "choice":
        ui.rectangle((W // 2 - 3, 0, W // 2 + 3, H), INK)
        for x, which in ((73, "左灯"), (1675, "右灯")):
            tag(x, 62, 156, 72, INK)
            title(x + 37, 98, which, 42, LIME)
        tag(799, 58, 305, 78, ORANGE)
        word(960, 96, "训练对照", "cn", 40, INK, "mm", 1)
        tag(524, 884, 871, 102, (4, 17, 24, 221), 24)
        if u < 0.63:
            word(960, 934, "同一起点，只换亮灯方向", "cn", 54, WHITE, "mm", 1)
        else:
            word(835, 934, "后轮过线位置相差", "cn", 49, WHITE, "mm", 1)
            word(1169, 934, score["delta"], "big", 73, LIME, "mm")
    else:
        mark(69, 66)
        word(161, 82, "G1   /   MuJoCo", "text", 33)
        rate = RATES[name]
        word(1843, 82, f"{rate:.2f}×".replace(".00", ""), "mono", 35, WHITE, "rm")
        if name == "start":
            title(80, 930, "静止上车")
        elif name == "crank":
            title(80, 931, "双脚驱动", 54)
        elif name == "speed":
            metric(f"{a.along * 3.6:04.1f}", "km/h", "平路加速")
        elif name in ("left", "right"):
            left = name == "left"
            target = result["bends"][0 if left else 1]["yaw"]
            start = next(lo for n, _, lo, _ in CUTS if n == name)
            angle = abs(math.degrees(a.yaw - t.yaw[round(1000 * start)]))
            title(80, 841, "左转" if left else "右转", 48)
            word(76, 955, f"{target:.1f}°", "big", 148, LIME)
            centre = (1694, 856)
            x, y = centre
            ui.ellipse((x - 121, y - 121, x + 121, y + 121), fill=(4, 17, 24, 205))
            sign = -1 if left else 1
            for j in range(0, 360, 15):
                dx, dy = math.sin(math.radians(j)), -math.cos(math.radians(j))
                ui.line(
                    (x + 89 * dx, y + 89 * dy, x + 99 * dx, y + 99 * dy),
                    WHITE if j % 90 == 0 else "#688685",
                    3,
                )
            arc = [
                (x + 76 * math.sin(sign * r), y - 76 * math.cos(r))
                for r in np.linspace(0, math.radians(angle), 64)
            ]
            ui.line(arc, LIME, 10)
            dx, dy = arc[-1]
            ui.ellipse((dx - 9, dy - 9, dx + 9, dy + 9), fill=WHITE)
            word(x, y + 5, f"{angle:.0f}°", "mono", 36, WHITE, "mm")
        elif name == "pad":
            title(80, 931, "双轮压中绿灯垫")
        elif name == "sweep":
            title(80, 931, "预判横移开口")
        elif name == "hill":
            metric(score["push"], "N", "上坡横推")
        elif name == "ledge":
            metric(score["step"], "mm", "直角台阶", 1498)
        elif name == "drop":
            title(80, 931, "双轮落稳")
        elif name == "single":
            title(80, 931, "单脚骑行")
        elif name == "stop":
            title(80, 931, "停车下车")
    if name not in ("hero", "end"):
        ui.rectangle((68, 1035, 1852, 1040), fill=(231, 249, 255, 64))
        ui.rectangle((68, 1035, 68 + 1784 * k / len(SHOTS), 1040), fill=LIME)
    return im


def main():
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("frames", type=Path)
    p.add_argument("music", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--proof", action="store_true")
    args = p.parse_args()
    with np.load(args.archive) as data:
        trace = data["trace"].view(np.recarray)
    sample = ROOT / "trail_evidence/test3"
    result = read(sample / "results.jsonl")[11]
    if digest(memoryview(trace).cast("B")) != result["trace_sha256"]:
        raise ValueError("Use the verified test3 #11 replay")
    course = read(sample / "scenarios.jsonl")[11]["course"]
    choice = json.loads((ROOT / "media/summit/choice.json").read_text())
    score = {
        k: json.loads((ROOT / "trail_evidence" / k / "summary.json").read_text())[
            "transfer"
        ]["wins"]
        for k in ("test3", "stress3")
    }
    score.update(
        delta=f"{100 * choice['rear_delta']:.0f} cm",
        push=f"{abs(course['pushes'][1][1]):.1f}",
        step=f"{1000 * course['stone'][2]:.0f}",
    )
    if args.proof:
        args.out.mkdir(parents=True, exist_ok=True)
        for k in range(7, len(SHOTS), 15):
            image = draw_frame(args.frames, k, trace, result, score)
            image.resize((960, 540)).save(args.out / f"{k:04d}-0.jpg", quality=93)
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{W}x{H}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-i",
        str(args.music),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-pix_fmt",
        "yuv420p",
        "-c:v",
        "libx264",
        "-threads",
        "10",
        "-preset",
        "medium",
        "-crf",
        "20",
        "-movflags",
        "+faststart",
        "-metadata",
        "title=G1 山路骑行 | Heuristic Learning in MuJoCo",
    ]
    if args.music.suffix == ".mp4":
        command += ["-c:a", "copy"]
    else:
        command += [
            "-af",
            "volume=2.1dB,afade=t=out:st=35.08:d=0.90",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            "48000",
        ]
    with subprocess.Popen(command + [str(args.out)], stdin=subprocess.PIPE) as pipe:
        for k in range(len(SHOTS)):
            image = draw_frame(args.frames, k, trace, result, score)
            if k == 40:
                image.save(args.out.with_suffix(".jpg"), quality=95)
            pipe.stdin.write(image.tobytes())
    if pipe.returncode:
        raise RuntimeError("Video encoding failed")


if __name__ == "__main__":
    main()
