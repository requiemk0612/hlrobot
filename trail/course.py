"""Generate disjoint courses. The controller never receives this object."""

import math
from dataclasses import dataclass

import numpy as np

from .rules import R

SPLITS = tuple(
    name + str(i) for i in range(1, 5) for name in ("train", "val", "test", "stress")
)


@dataclass(frozen=True)
class Course:
    seed: int
    split: str
    family: int
    pattern: int
    x: float
    y: float
    heading: float
    phase: float
    tilt: float
    grade: float
    angle: float
    radius: tuple
    ramp: tuple
    bends: tuple
    gates: tuple
    obstacles: tuple
    stone: tuple
    pushes: tuple
    grip: tuple
    speed: float = 0.0

    @property
    def middle(self):
        return self.bends[1]

    @property
    def final(self):
        return self.bends[3]

    @property
    def difficulty(self):
        return (
            "hard"
            if abs(math.degrees(self.angle)) >= 122 or self.stone[2] >= 0.045
            else "moderate"
        )

    def profile(self, s):
        """Analytic tangent angle and curvature, including both easing segments."""
        s = np.asarray(s, dtype=float)
        yaw = np.zeros_like(s)
        curvature = np.zeros_like(s)
        for j in (0, 1):
            start, end = self.bends[2 * j : 2 * j + 2]
            k = math.copysign(1 / self.radius[j], self.angle) * (-1) ** j
            w = self.ramp[j]
            x = np.clip(s - start, 0, end - start)
            u = np.minimum(x, end - start - x)
            theta = np.minimum(u / w, 1.0) * np.pi
            inc = 0.5 * (np.minimum(w, u) - w * np.sin(theta) / np.pi) + np.maximum(
                0.0, u - w
            )
            yaw += k * np.where(2 * x <= end - start, inc, end - start - w - inc)
            curvature += k * 0.5 * (1 - np.cos(theta))
        return yaw, curvature

    def grid(self):
        s = np.arange(round(R.max_station / R.grid_step) + 1) * R.grid_step
        yaw, k = self.profile(s)
        tx, ty = np.cos(yaw), np.sin(yaw)

        def integral(v):
            return np.r_[0.0, np.cumsum((v[1:] + v[:-1]) * (R.grid_step / 2))]

        return np.column_stack((integral(tx), integral(ty), tx, ty, k))

    def height(self, s):
        a, b, _c = np.array(R.hill) + self.middle
        x, y, h = self.stone
        return self.grade * np.maximum(0, b - a - np.abs(np.asarray(s) - b)) + h * (
            (np.asarray(s) >= x) & (np.asarray(s) <= y)
        )


def point(grid, s, offset=0.0):
    q = s / R.grid_step
    i = int(np.clip(q, 0, len(grid) - 2))
    x, y, c, t, _k = grid[i] + (q - i) * (grid[i + 1] - grid[i])
    return (float(x - t * offset), float(y + c * offset), float(math.atan2(t, c)))


def gap(barrier, t):
    _, base, amp, hz, phase = barrier
    return base + amp * np.sin(phase + t * 2 * np.pi * hz)


def check(s):
    assert s.final + R.stop[1] < R.max_station and min(np.diff(s.gates)) > 4
    assert R.window > R.safety_radius + R.spare + R.guard
    assert R.sight - R.barrier_half - 1.1 >= R.max_speed * R.reaction
    assert min(np.diff([b[0] for b in s.obstacles])) > R.sight + 2 * R.barrier_half
    assert s.obstacles[0][0] - s.middle > R.sight
    for x, base, a, hz, _ in s.obstacles:
        assert abs(base) + a + R.window < R.half_width
        assert x + R.barrier_half < s.middle + R.hill[0]
        assert (R.max_speed + 2 * np.pi * hz * a) * R.dt < R.guard
    assert s.stone[0] > s.middle + R.hill[2] and s.stone[1] + R.land_by < s.bends[2]
    assert s.stone[2] < 0.24 and min(s.radius) > R.half_width


def search_rng(master, split):
    return np.random.default_rng(
        np.random.SeedSequence([master, SPLITS.index(split), 1])
    )


def generate(master, split, count):
    part = SPLITS.index(split)
    for stream in np.random.SeedSequence([master, part, 0]).spawn(count):
        seed = int(stream.generate_state(1, np.uint64)[0])
        a, b, c, d = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(4))
        stress = split.startswith("stress")
        scale = R.stress if stress else 1.0

        def reserve(rng, interval):
            index = int(rng.integers(R.bins)) * R.parts + part
            value = interval[0] + np.ptp(interval) * (index + rng.random()) / (
                R.bins * R.parts
            )
            return index, float(value)

        family, deg = reserve(a, R.angle_deg)
        pattern, hz = reserve(b, R.moving_hz)
        angle = math.radians(deg) * int(a.choice([-1, 1]))
        radii = tuple(a.uniform(*R.radius, 2))
        ramps = tuple(a.uniform(*R.ramp, 2))
        start = a.uniform(*R.start_turn)
        middle = start + ramps[0] + radii[0] * abs(angle)
        back = middle + R.middle
        final = back + ramps[1] + radii[1] * abs(angle)
        gates = np.array(R.gate_x) + [
            0,
            0,
            0,
            0,
            middle,
            middle,
            middle,
            middle,
            0,
            final,
            final,
            final,
        ]
        gates[[3, 8]] = ((start + middle) / 2, (back + final) / 2)
        gates += a.uniform(-R.gate_jitter, R.gate_jitter, len(gates))
        side = int(b.choice([-1, 1]))
        barriers = []
        for i, x in enumerate(R.obstacle_x):
            bx = middle + x + b.uniform(-R.obstacle_jitter, R.obstacle_jitter)
            if i % 2:
                barriers.append(
                    (
                        bx,
                        0.0,
                        b.uniform(*R.moving_amplitude),
                        hz if i == 1 else reserve(b, R.moving_hz)[1],
                        b.uniform(-np.pi, np.pi),
                    )
                )
            else:
                barriers.append((bx, side * b.uniform(*R.static_center), 0.0, 0.0, 0.0))
                side = -side
        stone = middle + a.uniform(*R.riser)
        pushes = tuple(
            (
                middle + c.uniform(*site),
                c.uniform(*(R.stress_force if stress else R.force))
                * int(c.choice([-1, 1])),
                round(c.uniform(*R.impulse_time) / R.dt),
            )
            for site in R.push_sites
        )
        patch = middle + c.uniform(*R.grip_x)

        def offset(limit, d=d, scale=scale):
            return d.uniform(-limit * scale, limit * scale)

        s = Course(
            seed,
            split,
            family,
            pattern,
            d.uniform(*R.start_x),
            offset(R.offset),
            offset(R.heading),
            offset(R.initial_phase),
            offset(R.initial_tilt),
            a.uniform(*R.grade_range),
            angle,
            radii,
            ramps,
            (start, middle, back, final),
            tuple(gates),
            tuple(barriers),
            (stone, stone + a.uniform(*R.stone_length), a.uniform(*R.stone_height)),
            pushes,
            (patch, patch + c.uniform(*R.grip_length), c.uniform(*R.grip) / scale),
        )
        check(s)
        yield s
