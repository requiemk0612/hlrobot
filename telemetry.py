"""Build a portable playback page from two verified exports and their MP4s."""

import argparse
import json
from pathlib import Path

import numpy as np

from hl.judge import progress, spans
from hl.scenario import Scenario


def sample(path, start, video):
    with np.load(path) as data:
        t = data["metrics"].view(np.recarray)
        s = Scenario(**json.loads(str(data["scenario"])))
    meters, v, _ = progress(s, t)
    # Keep every transition even if no video frame captured that millisecond.
    i0 = round(start * 1000)

    def gaps(force):
        a, b = spans(force[i0:] == 0)
        return np.column_stack([a, b]).tolist()

    short = np.column_stack([meters, v, np.degrees(t.roll), t.cadence * 30 / np.pi])[
        i0::20
    ]
    return {
        "seed": str(s.seed),
        "offset": start,
        "ms": len(t) - i0,
        "src": video,
        "rows": short.round(3).tolist(),
        "gaps": [gaps(t.lp), gaps(t.rp)],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("complete", type=Path)
    p.add_argument("failure", type=Path)
    p.add_argument("--out", type=Path, default=Path("media/index.html"))
    args = p.parse_args()
    examples = [
        sample(args.complete, 0, "ride.mp4"),
        sample(args.failure, 56, "recovery.mp4"),
    ]
    # The timing annotations in the player refer to these two archived rides.
    if [v["seed"] for v in examples] != ["18205624988613764416", "7557197749057811362"]:
        raise ValueError(
            "Use the two test3 exports at indexes 0 and 2 shown in README.md"
        )
    template = Path(__file__).with_name("player.html.in").read_text()
    args.out.write_text(
        template.replace("/*TRACES*/[]", json.dumps(examples, separators=(",", ":")))
    )


if __name__ == "__main__":
    main()
