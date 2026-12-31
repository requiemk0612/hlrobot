"""Mountain course. Distances are horizontal arc lengths in metres."""
from dataclasses import dataclass
from hl.rules import Rules

@dataclass(frozen=True)
class TrailRules(Rules):
    finish_by: float = 225.
    course_by: float = 198.
    trick_by: float = 202.
    start_x: tuple = (-.25,.25)
    start_turn: tuple = (101.,105.)
    angle_deg: tuple = (110.,134.)
    radius: tuple = (7.6,9.4)
    ramp: tuple = (4.6,6.2)
    middle: float = 214.
    yaw_change: float = 90.
    fork_angle: float = .08
    fork_duration: float = .6
    bend_speed: float = 1.5
    # Positions relative to the beginning of the middle straight.
    obstacle_x: tuple = (29.,54.,79.,104.,129.)
    obstacle_jitter: float = .7
    barrier_half: float = .14
    window: float = 1.02
    static_center: tuple = (1.12,1.27)
    moving_amplitude: tuple = (.98,1.22)
    moving_hz: tuple = (.125,.205)
    change_side: float = .55
    grip_x: tuple = (31.,119.)
    push_sites: tuple = ((6.,9.),(151.,157.))
    force: tuple = (12.,22.)
    stress_force: tuple = (23.,32.)
    impulse_time: tuple = (.14,.19)
    recovery_by: float = 4.
    settled: float = .5
    settled_roll: float = .10
    settled_heading: float = .14
    settled_error: float = .55
    hill: tuple = (144.,162.,180.)
    grade_range: tuple = (.042,.065)
    riser: tuple = (191.,194.)
    stone_length: tuple = (4.,5.5)
    stone_height: tuple = (.035,.050)
    wheel_tolerance: float = .012
    top_time: float = .15
    land_time: float = .5
    land_by: float = 10.
    # Relative to the end of the second turn.
    narrow: tuple = (11.,18.)
    trick: tuple = (22.,62.)
    stop: tuple = (74.,86.)
    gate_x: tuple = (18.,55.,92.,.50,11.,141.,184.,207.,.50,5.,27.,56.)
    gate_jitter: float = 1.5
    min_turns: float = 70.
    stress: float = 1.6
    parts: int = 16
    bins: int = 16
    grid_step: float = .05
    max_station: float = 520.
    guard: float = .012
    test_count: int = 100

R = TrailRules()
