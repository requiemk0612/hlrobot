"""Show two matched hillside impulses using the recorded, unscored drill."""

import argparse
import json
import os
import tempfile
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("LP_NUM_THREADS", "1")
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw

from hl.experiment import encode
from hl.judge import first

from .course import Course
from .experiment import read
from .render import mixed_label, render_frames
from .rules import R
from .shock import STEPS, trial


def export(folder, output):
    meta = json.loads((folder / "sweep.json").read_text())
    rows = read(folder / "rows.jsonl")
    s = Course(**meta["samples"][0])
    policy = meta["policy"]
    loads = (32, 45)
    pair = [trial((s, 1, force, policy), replay=True) for force in loads]
    for record, _, _, _ in pair:
        assert record in rows
    a, b = [r[2] for r in pair]
    start = first(a.push != 0)
    np.testing.assert_array_equal(a[:start], b[:start])
    assert pair[0][0]["success"] and pair[1][0]["fell"]
    stop = max(len(b), start + 1700)
    fps = 24
    frames = [(round(i), 0.5) for i in np.arange(start - 600, stop, 500 / fps)]
    w, h = 640, 360
    size = (w * 2 + 48, h + 212)
    output.parent.mkdir(exist_ok=True, parents=True)
    colors = ("#59e9be", "#ffb371")
    with tempfile.TemporaryDirectory() as tmp:

        def render(k):
            _, case, t, q = pair[k]
            src = Path(tmp) / f"{k}.npz"
            np.savez(src, course=encode(asdict(case)), poses=q, trace=t)
            return render_frames(
                src, w, [(min(j, len(t) - 1), rate) for j, rate in frames]
            )

        left = list(render(0))
        movie = imageio_ffmpeg.write_frames(
            str(output),
            size,
            fps=fps,
            codec="libx264",
            quality=None,
            macro_block_size=1,
            output_params=["-crf", "18", "-threads", "1"],
        )
        movie.send(None)
        try:
            for (i, _), one, two in zip(frames, left, render(1), strict=True):
                board = Image.new("RGB", size, "#0b1c22")
                draw = ImageDraw.Draw(board)

                def label(x, y, msg, color="#f7fcfb", size=21, anchor="lm", draw=draw):
                    mixed_label(draw, (x, y), msg, color, size, anchor)

                label(20, 34, "上坡横推    /    同一初态，不同力度", size=27)
                label(
                    size[0] - 20,
                    34,
                    f"起推时刻为零     {(i - start) * R.dt:+.2f} s",
                    color="#a0bfbe",
                    anchor="rm",
                )
                for k, im in enumerate((one, two)):
                    record, _, t, _ = pair[k]
                    x = 16 + (w + 16) * k
                    board.paste(im, (x, 73))
                    label(
                        x + 6, h + 104, f"{loads[k]} N   ×   180 ms", colors[k], size=23
                    )
                    if i < start:
                        msg = "横推前"
                    elif i < start + STEPS:
                        msg = "横推中"
                    elif i >= len(t) - 1 and record["fell"]:
                        msg = "摔倒，画面停在判负时刻"
                    elif (
                        record["success"]
                        and (i - start - STEPS) * R.dt >= record["restored_in"]
                    ):
                        msg = "已恢复"
                    else:
                        msg = "横推结束"
                    label(x + w - 6, h + 104, msg, colors[k], anchor="rm")
                label(
                    20,
                    h + 149,
                    "滚动起步练习，初速 2.85 m/s。两次都在同一位置向同一侧推躯干，推力前逐毫秒轨迹一致。",
                    color="#bfd2d2",
                    size=20,
                )
                label(
                    20,
                    h + 184,
                    "恢复要求双轮着地、速度与姿态达标，连续保持 0.5 秒。车身侧倾超过 29.8° 即判摔倒。",
                    color="#bfd2d2",
                    size=19,
                )
                movie.send(board.tobytes())
            for _ in range(2 * fps):
                movie.send(board.tobytes())
        finally:
            movie.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    export(args.folder, args.output)
