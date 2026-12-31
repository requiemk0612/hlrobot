"""Mountain course. Distances are horizontal arc lengths in metres."""

from dataclasses import dataclass

from hl.rules import Rules


@dataclass(frozen=True)
class TrailRules(Rules):
    finish_by: float = 225.0
    course_by: float = 198.0
    trick_by: float = 202.0
    start_x: tuple = (-0.25, 0.25)
    start_turn: tuple = (101.0, 105.0)
    angle_deg: tuple = (110.0, 134.0)
    radius: tuple = (7.6, 9.4)
    ramp: tuple = (4.6, 6.2)
    middle: float = 214.0
    yaw_change: float = 90.0
    fork_angle: float = 0.08
    fork_duration: float = 0.6
    bend_speed: float = 1.5
    # Positions relative to the beginning of the middle straight.
    obstacle_x: tuple = (29.0, 54.0, 79.0, 104.0, 129.0)
    obstacle_jitter: float = 0.7
    barrier_half: float = 0.14
    window: float = 1.02
    static_center: tuple = (1.12, 1.27)
    moving_amplitude: tuple = (0.98, 1.22)
    moving_hz: tuple = (0.125, 0.205)
    change_side: float = 0.55
    grip_x: tuple = (31.0, 119.0)
    push_sites: tuple = ((6.0, 9.0), (151.0, 157.0))
    force: tuple = (12.0, 22.0)
    stress_force: tuple = (23.0, 32.0)
    impulse_time: tuple = (0.14, 0.19)
    recovery_by: float = 4.0
    settled: float = 0.5
    settled_roll: float = 0.10
    settled_heading: float = 0.14
    settled_error: float = 0.55
    hill: tuple = (144.0, 162.0, 180.0)
    grade_range: tuple = (0.042, 0.065)
    riser: tuple = (191.0, 194.0)
    stone_length: tuple = (4.0, 5.5)
    stone_height: tuple = (0.035, 0.050)
    wheel_tolerance: float = 0.012
    top_time: float = 0.15
    land_time: float = 0.5
    land_by: float = 10.0
    # Relative to the end of the second turn.
    narrow: tuple = (11.0, 18.0)
    trick: tuple = (22.0, 62.0)
    stop: tuple = (74.0, 86.0)
    gate_x: tuple = (
        18.0,
        55.0,
        92.0,
        0.50,
        11.0,
        141.0,
        184.0,
        207.0,
        0.50,
        5.0,
        27.0,
        56.0,
    )
    gate_jitter: float = 1.5
    min_turns: float = 70.0
    stress: float = 1.6
    parts: int = 16
    bins: int = 16
    grid_step: float = 0.05
    max_station: float = 520.0
    guard: float = 0.012
    test_count: int = 100


R = TrailRules()
