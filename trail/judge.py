"""Independent post-hoc judge. Never consults controller mode or commands."""

import numpy as np

from hl.judge import achieved, first, longest, spans, within
from hl.scene import RADIUS

from .rules import R
from .signals import MIN_PAD_LOAD, PAD_HALF, lights

PHASES = (
    "mount",
    "speed",
    "turn1",
    "avoid",
    "disturbance",
    "hill",
    "step",
    "turn2",
    "course",
    "trick",
    "stop",
)


def judge(s, t, warning=False):
    n = len(t)
    trick = np.array(R.trick) + s.final
    stop = np.array(R.stop) + s.final
    station = t.station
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
    distance, v, heading = (station - station[0], t.along, t.heading)
    fail(first(np.hypot(t.vx, t.vy) > R.max_speed), "overspeed")
    fail(first(abs(t.yaw - heading) > R.heading_limit), "heading")
    fail(
        first(np.maximum.accumulate(distance) - distance > R.max_backtrack), "backtrack"
    )
    fail(first(t.edge > R.half_width), "boundary")
    fail(first(t.narrow < 0), "narrow")
    fail(first(t.gate < 0), "gate")
    fail(first(t.space <= 0), "collision")
    ground = t.lf + t.rf > 0
    wheels = (t.backwheel > 0) & (t.frontwheel > 0)
    contact = (t.lp > 0) & (t.rp > 0)
    working = (t.lp + t.rp > 0) & (t.cadence >= R.cadence_min)
    work = np.cumsum(t.lw + t.rw)
    if s.speed:
        raise ValueError("Rolling drills are not scored")
    beside = (
        (t.ly >= R.foot_side)
        & (t.ry >= R.foot_side)
        & (t.lf > 0)
        & (t.rf > 0)
        & (t.lh + t.rh > 0)
    )
    hip = (t.hipy - t.hipz * np.sin(t.roll)) / np.cos(t.roll)
    beside &= (
        (hip >= R.start_side) & (t.hipz >= R.stand_height) & (t.seat == 0) & wheels
    )
    if (
        not (beside[0] and t.lh[0] > 0 and (t.rh[0] > 0))
        or np.hypot(t.vx[0], t.vy[0]) > 1e-09
    ):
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
    slip = np.maximum(abs(t.rear * RADIUS - v), abs(t.front * RADIUS - v))
    fast = (v >= R.speed) & wheels & working & (slip <= R.slip_limit * v)
    fast &= idx >= phases["mount"]
    fast &= within(station, R.level)
    phases["speed"] = achieved(fast, R.sustain)
    if phases["speed"] == n or phases["speed"] * R.dt > R.speed_by:
        fail(first((t.time >= R.speed_by) | (station > R.level[1])), "speed")
    bends = []
    for j in (0, 1):
        begin, end = s.bends[2 * j : 2 * j + 2]
        lo, hi = (first(station >= begin - 2), first(station >= end + 2))
        sign = np.sign(s.angle) * (-1) ** j
        if hi < n and hi > lo:
            delta = np.degrees(sign * (t.yaw[hi] - t.yaw[lo]))
            steering = longest(
                ((sign * t.steer >= R.fork_angle) & (t.lh + t.rh > 0))[lo:hi]
            )
            mean_v = float(v[lo:hi].mean())
            if (
                delta >= R.yaw_change
                and steering >= R.fork_duration
                and (mean_v >= R.bend_speed)
            ):
                phases["turn" + str(j + 1)] = hi
            else:
                fail(hi, "turn")
            bends.append(
                (
                    hi,
                    {
                        "yaw": delta,
                        "fork_seconds": steering,
                        "speed": mean_v,
                        "peak_fork": np.degrees(np.max(sign * t.steer[lo:hi])),
                    },
                )
            )
    pad_log = []
    signals = lights(s)
    if signals:
        phases["signals"] = n
        for offset, block in zip(signals, s.obstacles[::2], strict=True):
            at, base = block[:2]
            samples = []
            for pos, cross, load in [
                (t.frontStation, t.frontCross, t.frontwheel),
                (t.rearStation, t.rearCross, t.backwheel),
            ]:
                k = first(pos >= at)
                if k >= n:
                    break
                err = cross[k] - base - offset
                if abs(err) > PAD_HALF or load[k] <= MIN_PAD_LOAD:
                    fail(k, "wrong_pad")
                samples.append((k, err, float(load[k])))
            if len(samples) == 2:
                if samples[0][0] >= samples[1][0]:
                    fail(samples[0][0], "pad_order")
                pad_log.append(samples)
        if len(pad_log) == len(signals):
            phases["signals"] = pad_log[-1][-1][0]
    avoidance = []
    for x, base, *_ in s.obstacles:
        at = first(station >= x)
        if at < n:
            if base and t.cross[at] * np.sign(base) < R.change_side:
                fail(at, "side")
            avoidance.append((at, float(t.cross[at])))
    phases["avoid"] = first(station >= max(s.grip[1], s.obstacles[-1][0] + 1.5))
    hill = np.array(R.hill) + s.middle
    apex = first(station >= hill[1])
    if apex < n and t.z[apex] < (hill[1] - hill[0]) * s.grade - 0.1:
        fail(apex, "grade")
    phases["hill"] = first(station > hill[-1] + 1)
    pushes = []
    settled = (
        wheels
        & (abs(t.roll) < R.settled_roll)
        & (abs(t.yaw - heading) < R.settled_heading)
        & (abs(t.cross) < R.settled_error)
        & (v >= R.launch_speed)
    )
    for site, force, length in s.pushes:
        lo = first(station >= site)
        hi = lo + length
        if hi >= n:
            break
        if not np.all(t.push[lo:hi] == force):
            fail(lo, "missing_push")
        restored = achieved(settled[hi:], R.settled) + hi
        deadline = hi + round(R.recovery_by / R.dt)
        if restored >= n or restored > deadline:
            fail(deadline, "disturbance")
            break
        pushes.append(
            (
                restored,
                {
                    "impulse": force * length * R.dt,
                    "seconds": (restored - hi + 1) * R.dt,
                    "peak_roll": np.max(abs(t.roll[lo : restored + 1])),
                    "peak_offset": np.max(abs(t.cross[lo : restored + 1])),
                },
            )
        )
    if len(pushes) == 2:
        phases["disturbance"] = max(pushes[-1][0], first(station >= s.grip[1]))
        if not np.any(t.mu == s.grip[2]):
            fail(phases["disturbance"], "missing_grip")
    _u, w, height = s.stone
    top = []
    for z, load in ((t.frontZ, t.frontStone), (t.rearZ, t.rearStone)):
        top.append(
            achieved(
                (z >= height + RADIUS - R.wheel_tolerance) & (load > 0), R.top_time
            )
        )
    landing = achieved(
        (station > w + 1)
        & (v >= R.launch_speed)
        & wheels
        & (abs(t.roll) < R.settled_roll),
        R.land_time,
    )
    deadline = first(station >= w + R.land_by)
    if top[0] < top[1] < landing < deadline:
        phases["step"] = landing
    else:
        fail(deadline, "step")
    passes = [first(station >= gx + 1.5) for gx in s.gates]
    if passes[-1] < n and min(np.diff(passes)) > 0 and (distance[passes[-1]] >= 100):
        phases["course"] = passes[-1]
    if phases["course"] * R.dt > R.course_by or phases["course"] == n:
        fail(first(t.time >= R.course_by), "course")
    single_j = single_secs = brake_j = stood = 0.0
    solo = n
    base = (
        within(station, trick)
        & wheels
        & (v >= R.trick_speed)
        & (abs(t.roll) <= R.trick_roll)
    )
    solo = n
    for height, gap, air, load, joules in (
        (t.rc, t.rg, t.rp, t.lp, t.lw),
        (t.lc, t.lg, t.lp, t.rp, t.rw),
    ):
        free = base & (air == 0) & (height >= R.free_height) & (gap >= R.free_distance)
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
            first((t.time >= R.trick_by) | (station > trick[1])),
            "one_foot" if solo == n else "recovery",
        )
    speed = np.hypot(t.vx, t.vy)
    zone = within(station, stop)
    brake = first(station >= trick[1])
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
    fail(first(station > stop[1]), "overshoot")
    if phases["stop"] == n:
        fail(n - 1, "braking" if stopped == n else "dismount")
    else:
        fail(phases["stop"] + 1, "success")
    fail(first(ground & (idx >= engaged) & (idx <= stopped)), "support")
    ride = (idx >= engaged) & (idx < finish) & (idx < stopped)
    steady = ride & (idx >= phases["mount"]) & (station < trick[1])
    active = float(working[steady].mean()) if steady.any() else 0.0
    turns = float(np.sum(t.cadence[ride]) * R.dt / (2 * np.pi))
    if phases["stop"] == n - 1 and finish == n:
        reason = "success"
    if reason == "success" and (
        active < R.pedal_fraction
        or longest(steady & ~working) > R.max_coast
        or turns < R.min_turns
    ):
        reason = "pedaling"
    if solo >= finish:
        single_j = single_secs = 0.0
    if stopped >= finish:
        brake_j = 0.0
    if reason == "success" and any(i >= finish for i in phases.values()):
        reason = "incomplete"
    if s.split.endswith(("3", "4")):
        stood = longest(stable[:finish])
    last = max(0, finish - 1)
    return {
        **(
            {
                "pads": [
                    {
                        "errors": [z[1] for z in samples],
                        "loads": [z[2] for z in samples],
                    }
                    for samples in pad_log
                    if samples[1][0] < finish
                ]
            }
            if signals
            else {}
        ),
        "bends": [row for i, row in bends if i < finish],
        "barrier_positions": [x for i, x in avoidance if i < finish],
        "pushes": [row for i, row in pushes if i < finish],
        "step_load_seconds": [
            longest(load[:finish] > 0) for load in (t.frontStone, t.rearStone)
        ],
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
        "phases": {k: bool(i < finish) for k, i in phases.items()},
        "phase_times": {
            k: round(float(i * R.dt), 4) for k, i in phases.items() if i < finish
        },
    }
