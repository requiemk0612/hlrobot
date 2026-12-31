"""Make an offline, synchronized player from an exact replay (no network requests)."""

import argparse
import html
import json
import subprocess
from pathlib import Path

import imageio_ffmpeg
import numpy as np

from .course import gap
from .render import load, schedule
from .signals import lights


def extras(folder):
    cards = []
    for stem, moment, title, caption in (
        (
            "choice",
            "5.50",
            "换一盏灯，后轮偏了多少？",
            "同一训练初态从车旁起步。只切换第一组亮灯的方向。",
        ),
        (
            "wind",
            "1.375",
            "同一段上坡，横推 32 N 和 45 N",
            "从 2.85 m/s 滚动起步。两次推力都持续 180 毫秒。",
        ),
    ):
        if (folder / f"{stem}.mp4").is_file():
            subprocess.run(
                [
                    imageio_ffmpeg.get_ffmpeg_exe(),
                    "-loglevel",
                    "error",
                    "-y",
                    "-ss",
                    moment,
                    "-i",
                    str(folder / f"{stem}.mp4"),
                    "-frames:v",
                    "1",
                    "-q:v",
                    "3",
                    str(folder / f"{stem}.jpg"),
                ],
                check=True,
            )
            cards.append(
                f'<article class="panel"><div class="pad"><h2>{title}</h2><p class="note">{caption}</p></div>'
                f'<video controls playsinline preload="metadata" poster="{stem}.jpg" src="{stem}.mp4"></video></article>'
            )
    clips = []
    for path in sorted(folder.glob("*.json")):
        info = json.loads(path.read_text())
        if "reason" not in info or not path.with_suffix(".mp4").is_file():
            continue
        reason = {
            "speed": "高速时间不足",
            "one_foot": "单脚驱动",
            "recovery": "接踏中断",
            "fall": "摔倒",
        }.get(info["reason"], info["reason"])
        label = f"{info['split']} #{info['index']} · {reason}"
        clips.append(f'<a href="{html.escape(path.stem)}.mp4">{html.escape(label)}</a>')
    return (
        '<section class="reels">' + "".join(cards) + "</section>" if cards else ""
    ) + (
        '<section class="panel pad row failures"><h2>失败回放</h2>'
        + "".join(clips)
        + "</section>"
        if clips
        else ""
    )


def export(source, split, index, output, fps=24):
    s, t, _ = load(source)
    if s.split != split:
        raise ValueError("the label must agree with the recorded split")
    with np.load(source) as archive:
        result = json.loads(str(archive["result"]))
    frames = schedule(s, t, fps, "tour")
    idx = np.array([i for i, _ in frames])
    a = t[idx]

    def at(station):
        return int(np.argmax(a.station >= station))

    def timed(tag, station):
        return [tag, at(station)]

    start, mid, back, end = s.bends
    chapters = [
        ["上车", 0],
        timed("高速", 35),
        timed("第一弯", start - 2),
        timed("平地侧推", s.pushes[0][0] - 1.5),
        timed("换侧避障", s.obstacles[0][0] - 12),
        timed("横移开口", s.obstacles[1][0] - 8),
        timed("上坡侧推", s.pushes[1][0] - 3),
        timed("越台阶", s.stone[0] - 2.6),
        timed("反向弯", back - 2),
        timed("窄道", end + 6),
        timed("单脚", end + 22),
        ["制动", int(np.argmax(a.mode == 4))],
        ["下车", int(np.argmax(a.mode == 5))],
    ]
    windows = []
    for block in s.obstacles:
        k = int(np.argmax(t.station >= block[0]))
        near = abs(t.station - block[0]) < 1.75
        windows.append(
            [
                at(block[0]),
                bool(block[2]),
                round(float(gap(block, t.time[k])), 3),
                round(t.cross[k], 3),
                round(t.space[near].min(), 3),
                list(block),
            ]
        )
    sections = [
        [
            "大弯 1",
            start - 2,
            mid + 2,
            "yaw",
            "steer",
            "车头航向",
            "前叉偏角",
            "°",
            "°",
        ],
        [
            "侧推 1",
            s.pushes[0][0] - 2,
            s.pushes[0][0] + 7,
            "push",
            "roll",
            "侧向推力",
            "车身侧倾",
            "N",
            "°",
        ],
        [
            "避障",
            mid + 12,
            mid + 141,
            "cross",
            "target",
            "实际偏移",
            "目标偏移",
            "m",
            "m",
        ],
        [
            "侧推 2",
            s.pushes[1][0] - 2,
            s.pushes[1][0] + 7,
            "push",
            "roll",
            "侧向推力",
            "车身侧倾",
            "N",
            "°",
        ],
        [
            "台阶",
            s.stone[0] - 2.6,
            s.stone[1] + 2,
            "frontZ",
            "rearZ",
            "前轮抬升",
            "后轮抬升",
            "mm",
            "mm",
        ],
        ["大弯 2", back - 2, end + 2, "yaw", "steer", "车头航向", "前叉偏角", "°", "°"],
        ["脚踏", end + 21, end + 61, "lp", "rp", "左脚踏力", "右脚踏力", "N", "N"],
    ]
    traces = []
    for tag, start, end, k, l, name1, name2, u1, u2 in sections:
        lo = at(start)
        hi = at(end)

        def values(key, lo=lo, hi=hi):
            y = a[key][lo : hi + 1]
            if key in ("yaw", "steer", "roll"):
                y = np.degrees(y)
            if key in ("frontZ", "rearZ"):
                y = (y - 0.24) * 1000
            return np.round(y, 3).tolist()

        traces.append([tag, lo, hi, name1, name2, u1, u2, values(k), values(l)])
    data = {
        "split": split,
        "index": index,
        "fps": fps,
        "chapters": chapters,
        "traces": traces,
        "windows": windows,
        "signals": list(lights(s)),
        "pads": result.get("pads", []),
        "height": round(s.stone[2] * 1000, 1),
        "turns": [round(b["yaw"], 1) for b in result["bends"]],
        "clearance": round(result["clearance"] * 100, 1),
        "duration": result["seconds"],
        "seed": str(s.seed),
        "angle": round(np.degrees(s.angle), 2),
        "samples": np.round(
            np.column_stack(
                [
                    a.time,
                    a.station,
                    a.x,
                    a.y,
                    a.along,
                    np.degrees(a.yaw),
                    a.cross,
                    a.push,
                    a.frontStone,
                    a.rearStone,
                    a.mu,
                    np.degrees(a.roll),
                ]
            ),
            3,
        ).tolist(),
    }
    template = Path(__file__).with_name("player.html.in").read_text()
    output.write_text(
        template.replace("__EXTRAS__", extras(output.parent)).replace(
            "__RIDE__", json.dumps(data, ensure_ascii=False, separators=(",", ":"))
        )
    )
    print(f"{len(frames)} frames, {len(frames) / fps:.2f} seconds")
    print(" ".join(f"{k} {v / fps:.2f}" for k, v in chapters))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("split")
    p.add_argument("index", type=int)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    export(args.source, args.split, args.index, args.output)
