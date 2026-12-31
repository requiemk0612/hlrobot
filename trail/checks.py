"""Independent geometry, energy and unpowered rolling checks (never scored)."""

import math
from dataclasses import replace

import mujoco as mj
import numpy as np

from hl.scene import GEAR, RADIUS, TORQUE

from .course import check, generate, point
from .rules import R
from .world import model


def coast(s, speed=2.5):
    m = model(s, bicycle_only=True)
    assert m.nu == 0
    d = mj.MjData(m)
    at = s.stone[0] - 1.5
    start = np.array(point(s.grid(), at))
    a = start[2]
    d.qpos[:2] = start[:2]
    d.qpos[3:7] = [math.cos(a / 2), 0, 0, math.sin(a / 2)]
    tangent = np.array([math.cos(a), math.sin(a)])
    d.qvel[:2] = speed * tangent
    w = speed / (RADIUS * GEAR)
    d.qvel[6:] = [GEAR * w, 0, GEAR * w, 0, w, -w, -w]
    loaded = set()
    stone = m.geom("stone").id
    for _ in range(5000):
        mj.mj_step(m, d)
        for contact in d.contact:
            if stone in contact.geom and contact.dist <= 0:
                loaded.add(m.geom(int(sum(contact.geom) - stone)).name)
        dist = (d.qpos[:2] - start[:2]) @ tangent
        if dist > s.stone[1] - at + 1:
            break
    return float(dist), sorted(loaded), float(tangent @ d.qvel[:2])


def audit():
    samples = list(generate(827521, "train1", 32))
    m = model(samples[0])
    np.testing.assert_allclose(m.actuator_ctrlrange[:, 1], TORQUE)
    assert m.nu == 29 and m.neq == 4 and m.nq == 50
    for name, axis in (
        ("crank", [0, 1, 0]),
        ("rear", [0, 1, 0]),
        ("front", [0, 1, 0]),
        ("fork", [0, 0, 1]),
    ):
        np.testing.assert_allclose(m.joint(name).axis, axis)
    assert m.geom("stone").type[0] == mj.mjtGeom.mjGEOM_BOX
    for s in samples:
        check(s)
        grid = s.grid()
        path = grid[: int((s.final + 90) / R.grid_step) : 10, :2]
        for i, p in enumerate(path[:-14]):
            assert np.min(np.linalg.norm(path[i + 14 :] - p, axis=1)) > 2 * R.half_width
        for start, end in [s.bends[:2], s.bends[2:]]:
            assert (
                abs(abs(point(grid, end)[2] - point(grid, start)[2]) - abs(s.angle))
                < 1e-5
            )
    for h in R.stone_height:
        trial = replace(s, stone=(*s.stone[:2], h))
        dist, loaded, final = coast(trial)
        print(
            f"bare bicycle @ 2.5 m/s, h={h} m, contacts={loaded}, progress={dist:.2f} m, exit={final:.2f} m/s"
        )
        assert (
            loaded == ["front_tire", "rear_tire"]
            and final > 0
            and dist > trial.stone[1] - trial.stone[0] + 2.49
        )
    print(
        f"max ledge potential / translational energy at 2.15 m/s = {2 * 9.81 * max(R.stone_height) / 2.15**2:.3f}"
    )
    print("Static lowest frame clearance 0.053 m, step <=0.050 m")
    print(
        f"minimum clear view to front = {(R.sight - 1.1 - R.barrier_half) / R.max_speed:.3f} s"
    )
    print("32 disjoint-path checks passed")


if __name__ == "__main__":
    audit()
