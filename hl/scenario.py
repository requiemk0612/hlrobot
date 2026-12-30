"""One seed tree per experiment. Visible map is independent of policy feedback."""

import secrets
from dataclasses import dataclass

import numpy as np

from .rules import RULES as R

SPLITS = (
    "train",
    "validation",
    "test",
    "stress",
    "train2",
    "validation2",
    "test2",
    "stress2",
    "train3",
    "validation3",
    "test3",
    "stress3",
)


@dataclass(frozen=True)
class Scenario:
    seed: int
    split: str
    family: int
    pattern: int
    grade: float
    bend: float
    gates: tuple
    obstacles: tuple
    grip: tuple
    x: float
    y: float
    heading: float
    phase: float
    tilt: float
    speed: float

    @property
    def difficulty(self):
        return "hard" if self.grade > 0.0345 or self.bend > 2.38 else "moderate"


def generate(master, split, count, rolling=False):
    part = SPLITS.index(split)
    for stream in np.random.SeedSequence([master, part, 0]).spawn(count):
        seed = int(stream.generate_state(1, np.uint64)[0])
        a, b = np.random.SeedSequence(seed).spawn(2)
        u, v = np.random.default_rng(a), np.random.default_rng(b)
        scale = (
            1.6
            if split.startswith("stress")
            or split in ("train2", "validation2", "train3", "validation3")
            else 1.0
        )
        # Each round uses new apex positions and obstacle waveforms.
        group = 128 * (part // 4)
        family = group + 4 * int(u.integers(0, 32)) + part % 4
        pattern = group + 4 * int(u.integers(0, 32)) + part % 4
        motion = (
            u.uniform(*R.moving_amplitude),
            u.uniform(*R.moving_hz),
            u.uniform(-np.pi, np.pi),
        )
        obstacles = []
        for j, x in enumerate(R.obstacle_x):
            side = (1 if (pattern // 4) % 2 else -1) * (-1) ** j
            moving = j == (pattern // 8) % 2
            obstacles.append(
                (
                    x + u.uniform(-R.obstacle_jitter, R.obstacle_jitter),
                    side,
                    *(motion if moving else (0.0, 0.0, 0.0)),
                )
            )
        # Interleaved disjoint bands reserve whole families of approach and sweep.
        bend = R.bend_range[0] + (family % 128 + u.random()) / 128 * np.ptp(
            R.bend_range
        )
        pos = v.uniform(*R.grip_x)
        yield Scenario(
            seed,
            split,
            family,
            pattern,
            u.uniform(*R.grade_range),
            float(bend),
            tuple(x + u.uniform(-R.gate_jitter, R.gate_jitter) for x in R.gate_x),
            tuple(obstacles),
            (pos, pos + v.uniform(*R.grip_length), v.uniform(*R.grip) / scale),
            u.uniform(-0.25, 0.25),
            u.uniform(-R.offset, R.offset) * scale,
            u.uniform(-R.heading, R.heading) * scale,
            u.uniform(-R.initial_phase, R.initial_phase) * scale,
            u.uniform(-R.initial_tilt, R.initial_tilt) * scale,
            u.uniform(*R.drill_rolling) if rolling else 0.0,
        )


def master_seed():
    return secrets.randbits(128)


def center(s, x):
    """Smooth linked turns. The asymmetry of the two bends varies by family."""
    if s.speed:
        return np.zeros_like(x, dtype=float)
    u = (s.family // 4) % 2
    sign = 1 - 2 * u
    k = 1.0 + 0.04 * ((s.family % 4) - 1.5)
    mid = 111.0 + (s.family // 8 % 4 - 1.5)
    end = 143.0 + (s.family % 128 // 32 - 1.5)
    shift = (0, 0.5, 0.25)[s.family // 128]
    mid += shift
    end -= shift

    def bend(a, b):
        return 0.5 - 0.5 * np.cos(np.pi * np.clip((x - a) / (b - a), 0.0, 1.0))

    return (
        sign
        * s.bend
        * (bend(87.0, mid) - (1 + k) * bend(mid, end) + k * bend(end, 172.0))
    )


def waveform(s):
    return s.pattern % 4 + (0, 0.5, 0.25)[s.pattern // 128]


def obstacle(s, o, t):
    x, side, a, f, phase = o
    phi = 2 * np.pi * f * t + phase
    warp = (waveform(s) - 1.5) * 0.13
    return (
        center(s, x)
        + side * (0.8 if a else 0.49)
        + a * np.sin(phi + warp * np.sin(2 * phi))
    )


def sightline(s):
    # Empty road outside the two object volumes. Rider eye at 0.95 m or higher.
    # Check horizontal clearance across the full swept interval and visibility
    # over the hill crest from both extremes of the approach.
    checks = []
    for x, side, amp, f, phase in s.obstacles:
        available = R.half_width + (0.8 - amp if amp else 0.49) - R.obstacle_radius
        # The only occluder is the ridge, lateral boundaries are painted.
        xx = np.linspace(x - R.sight, x, 201)
        a, _b, c = R.hill
        ground = np.maximum(0, np.minimum(xx - a, c - xx)) * s.grade
        line = np.linspace(ground[0] + 0.95, ground[-1] + 0.9, len(xx))
        checks.append(
            (
                float(available - 2 * R.safety_radius),
                float((line - ground).min()),
                (R.sight - 1.1 - R.obstacle_radius) / R.max_speed,
            )
        )
    return checks


def road_data(s):
    # Simulator-side public geometry. Sensors only disclose obstacles in range.
    points = np.arange(2601) / 10
    route = center(s, points)
    data = np.array([x for o in s.obstacles for x in o] + [waveform(s), R.sight], float)
    return np.r_[
        data,
        route,
        list(s.gates),
        list(R.narrow),
        R.narrow_half,
        R.gate_half,
        R.obstacle_radius,
    ]
