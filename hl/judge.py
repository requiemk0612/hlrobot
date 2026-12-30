"""Independent post-hoc judge. Never consults controller mode or commands."""

import numpy as np

from .rules import RULES as R
from .scenario import center
from .scene import RADIUS

PHASES = ("mount", "speed", "course", "avoid", "trick", "stop")


def first(mask):
    return int(np.argmax(mask)) if mask.any() else len(mask)


def spans(mask):
    edge = np.diff(np.r_[False, mask, False].astype("i1"))
    return np.flatnonzero(edge == 1), np.flatnonzero(edge == -1)


def longest(mask):
    a, b = spans(mask)
    return float(np.max(b - a, initial=0) * R.dt)


def achieved(mask, seconds):
    a, b = spans(mask)
    n = round(seconds / R.dt)
    return int(np.min(a[b - a >= n] + n - 1, initial=len(mask)))


def within(x, interval):
    return (x >= interval[0]) & (x <= interval[1])


def progress(s, t):
    # Orthogonal projection onto y=f(x), then integrate horizontal arc length.
    grid = np.arange(-10.0, 280.0, 0.025)
    y = center(s, grid)
    grad = np.gradient(y, grid)
    arc = np.r_[0.0, np.cumsum(np.hypot(np.diff(grid), np.diff(y)))]
    x = t.x.copy()
    for _ in range(3):
        h = np.interp(x, grid, grad)
        x += (t.x - x + (t.y - np.interp(x, grid, y)) * h) / (1 + h * h)
    h = np.interp(x, grid, grad)
    l = np.interp(x, grid, arc)
    return l - l[0], (t.vx + h * t.vy) / np.hypot(1, h), np.arctan(h)


def judge(s, t, warning=False):
    n = len(t)
    idx = np.arange(n)
    phases = {k: n for k in PHASES}
    finish = n
    reason = "timeout"

    def fail(at, cause):
        nonlocal finish, reason
        if at < finish:
            finish = int(at)
            reason = cause

    if warning:
        fail(n - 1, "divergence")
    fail(first(~np.isfinite(t.view("f8").reshape(n, -1)).all(axis=1)), "nonfinite")
    fail(
        first(
            (t.illegal > 0)
            | (t.hipz < R.min_height)
            | (t.torso > R.torso_limit)
            | (abs(t.roll) > R.roll_limit)
        ),
        "fall",
    )
    fail(first(t.limit < -R.limit_tol), "joint_angle")
    fail(first(t.speed > 1 + R.limit_tol), "joint_speed")
    fail(first(t.saturation > 1 + R.limit_tol), "torque")
    distance, v, heading = progress(s, t)
    fail(first(np.hypot(t.vx, t.vy) > R.max_speed), "overspeed")
    fail(first(abs(t.yaw - heading) > R.heading_limit), "heading")
    fail(
        first(np.maximum.accumulate(distance) - distance > R.max_backtrack), "backtrack"
    )
    fail(first(t.edge > R.half_width), "boundary")
    fail(first(t.narrow < 0), "narrow")
    fail(first(t.gate < 0), "gate")
    fail(first(t.space <= 0), "collision")
    ground = (t.lf + t.rf) > 0
    wheels = (t.backwheel > 0) & (t.frontwheel > 0)
    contact = (t.lp > 0) & (t.rp > 0)
    working = (t.lp + t.rp > 0) & (t.cadence >= R.cadence_min)
    work = np.cumsum(t.lw + t.rw)
    rolling = s.speed > 0
    if not rolling:
        beside = (
            (t.ly >= R.foot_side)
            & (t.ry >= R.foot_side)
            & (t.lf > 0)
            & (t.rf > 0)
            & (t.lh + t.rh > 0)
        )
        # Lateral distance in the horizontal frame of the wheels (undo bike lean).
        hip = (t.hipy - t.hipz * np.sin(t.roll)) / np.cos(t.roll)
        beside &= (
            (hip >= R.start_side) & (t.hipz >= R.stand_height) & (t.seat == 0) & wheels
        )
        if not beside[0] or np.hypot(t.vx[0], t.vy[0]) > 1e-9:
            fail(0, "start")
        engaged = first(contact & ~ground & (t.ly > 0) & (t.ry < 0) & (t.seat > 0))
        fail(first((idx < engaged) & (abs(distance) > R.max_premount)), "push_off")
        b = min(n - 1, engaged)
        phases["mount"] = first(
            (idx >= engaged)
            & (distance - distance[b] >= R.launch_travel)
            & (t.phase - t.phase[b] >= R.launch_turn)
            & (v >= R.launch_speed)
            & (work - work[b] >= R.launch_work)
            & working
        )
        if phases["mount"] * R.dt > R.mount_by or phases["mount"] == n:
            fail(first(t.time >= R.mount_by), "launch")
    else:
        engaged = 0
        fail(first(abs(t.y) > R.drill_max_offset), "drill_boundary")
    slip = np.maximum(abs(t.rear * RADIUS - v), abs(t.front * RADIUS - v))
    fast = (v >= R.speed) & wheels & working & (slip <= R.slip_limit * v)
    if not rolling:
        fast &= idx >= phases["mount"]
        fast &= within(t.x, R.level)
    phases["speed"] = achieved(fast, R.sustain)
    if not rolling and (phases["speed"] == n or phases["speed"] * R.dt > R.speed_by):
        fail(first((t.time >= R.speed_by) | (t.x > R.level[1])), "speed")
    # Every gate plane must be crossed, including the last wheel.
    passes = [first(t.x >= gx + 0.59) for gx in s.gates]
    if passes[-1] < n and min(np.diff(passes)) > 0 and distance[passes[-1]] >= 100:
        phases["course"] = passes[-1]
    phases["avoid"] = first(t.x >= max(s.grip[1], max(o[0] for o in s.obstacles) + 1.5))
    if phases["course"] * R.dt > R.course_by or phases["course"] == n:
        fail(first(t.time >= R.course_by), "course")
    single_j = single_secs = brake_j = stood = 0.0
    solo = n
    if not rolling:
        base = (
            within(t.x, R.trick)
            & wheels
            & (v >= R.trick_speed)
            & (abs(t.roll) <= R.trick_roll)
        )
        # A sliding window must qualify for one and the same foot throughout.
        solo = n
        for height, gap, air, load, joules in (
            (t.rc, t.rg, t.rp, t.lp, t.lw),
            (t.lc, t.lg, t.lp, t.rp, t.rw),
        ):
            free = (
                base & (air == 0) & (height >= R.free_height) & (gap >= R.free_distance)
            )
            length = round(R.one_foot / R.dt)
            a, b = spans(free)
            for lo, hi in zip(a, b):
                if hi - lo < length:
                    continue

                def windows(values, lo=lo, hi=hi, length=length):
                    cum = np.r_[0.0, np.cumsum(values[lo:hi])]
                    return cum[length:] - cum[:-length]

                valid = (windows(load > 0) >= length * R.loaded_fraction) & (
                    windows(joules) >= R.single_work
                )
                valid &= windows(t.cadence) * R.dt >= R.single_turns * 2 * np.pi
                if valid.any():
                    end = lo + first(valid) + length - 1
                    if end < solo:
                        solo = end
                        single_j = float(windows(joules)[first(valid)])
                        single_secs = float((hi - lo) * R.dt)
        phases["trick"] = achieved(base & (idx > solo) & contact & working, R.recover)
        if phases["trick"] == n or phases["trick"] * R.dt > R.trick_by:
            fail(
                first((t.time >= R.trick_by) | (t.x > R.trick[1])),
                "one_foot" if solo == n else "recovery",
            )

        speed = np.hypot(t.vx, t.vy)
        zone = within(t.x, R.stop)
        brake = first(t.x >= R.trick[1])
        b = min(n - 1, brake)
        stopped = achieved(
            zone
            & (speed <= R.stop_speed)
            & (work[b] - work >= R.brake_work)
            & (distance - distance[b] >= R.brake_travel)
            & (idx >= brake),
            R.stopped,
        )
        stable = (
            beside
            & zone
            & (idx > stopped)
            & (speed <= R.stand_speed)
            & (t.torso <= R.stand_torso)
            & (abs(t.roll) <= R.stand_roll)
        )
        phases["stop"] = achieved(stable, R.stand)
        if stopped < n:
            brake_j = float(work[b] - work[stopped])
            fail(first((idx >= stopped) & ~zone), "left_stop_zone")
        stood = longest(stable[:finish])
        fail(first(t.x > R.stop[1]), "overshoot")
        if phases["stop"] == n:
            fail(n - 1, "braking" if stopped == n else "dismount")
        else:
            fail(phases["stop"] + 1, "success")
    else:
        stopped = n
    fail(first(ground & (idx >= engaged) & (idx <= stopped)), "support")
    ride = (idx >= engaged) & (idx < finish) & (idx < stopped)
    steady = ride & (idx >= (0 if rolling else phases["mount"])) & (t.x < R.trick[1])
    active = float(working[steady].mean()) if steady.any() else 0.0
    turns = float(np.sum(t.cadence[ride]) * R.dt / (2 * np.pi))
    if rolling and finish == n:
        if n * R.dt < R.drill_seconds or distance[-1] < R.drill_min:
            reason = "short"
        elif phases["speed"] == n:
            reason = "speed"
        elif work[-1] < R.drill_work:
            reason = "work"
        else:
            reason = "success"
    if not rolling and phases["stop"] == n - 1 and finish == n:
        reason = "success"
    if reason == "success" and (
        active < R.pedal_fraction
        or longest(steady & ~working) > R.max_coast
        or turns < (R.drill_turns if rolling else R.min_turns)
    ):
        reason = "pedaling"
    if solo >= finish:
        single_j = single_secs = 0.0
    if stopped >= finish:
        brake_j = 0.0
    last = max(0, finish - 1)
    return {
        "success": reason == "success",
        "reason": reason,
        "seconds": round(finish * R.dt, 4),
        "distance": float(distance[last]),
        "riding": longest(ride & ~ground),
        "fast": longest(fast[:finish]),
        "work": float(work[last]),
        "turns": turns,
        "active": active,
        "gates": sum(int(a < finish) for a in passes),
        "clearance": float(np.min(t.space[: finish + 1])),
        "gate_clearance": float(np.min(t.gate[: finish + 1])),
        "narrow_clearance": float(np.min(t.narrow[: finish + 1])),
        "max_joint_fraction": float(np.max(t.speed[: finish + 1])),
        "min_joint_margin": float(np.min(t.limit[: finish + 1])),
        "max_actuator_fraction": float(np.max(t.saturation[: finish + 1])),
        "single_work": single_j,
        "single_duration": single_secs,
        "brake_work": brake_j,
        "stand": stood,
        "final_speed": float(v[last]),
        "peak_roll": float(np.max(abs(t.roll[: finish + 1]))),
        "peak_speed": float(np.max(v[: finish + 1])),
        "phases": {k: bool(i < finish) for k, i in phases.items()}
        if not rolling
        else {},
        "phase_times": {
            k: round(float(i * R.dt), 4)
            for k, i in phases.items()
            if i < finish and not rolling
        },
    }
