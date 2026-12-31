"""Make an offline, synchronized player from an exact replay (no network requests)."""

import argparse
import json
from pathlib import Path

import numpy as np

from .course import gap
from .render import load, schedule
from .signals import lights


def export(source, split, index, output, fps=24):
    s, t, _ = load(source)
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
        template.replace(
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
