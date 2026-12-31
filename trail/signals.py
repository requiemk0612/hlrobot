"""Round 2 adds three independent route decisions. Lights are event observations."""

import numpy as np

from .rules import R

PAD_SPACING = (0.31, 0.35)  # from centre of opening to either pad
PAD_HALF = 0.235
PAD_LENGTH = 0.80
LIGHT_RANGE = 21.0
MIN_PAD_LOAD = 1.0
# Hold out entire sequences (opposite pairs), as well as the frequency and
# turn families. Practice both sides at every location in every split.
PATTERNS = ((0, 7), (1, 6), (2, 5), (3, 4))


def lights(course):
    if course.split.endswith("1"):
        return ()
    part = ("train", "val", "test", "stress").index(course.split.rstrip("1234"))
    rng = np.random.default_rng(np.random.SeedSequence([course.seed, 712]))
    sequence = int(rng.choice(PATTERNS[part]))
    offsets = tuple(
        (1 if sequence & (1 << j) else -1) * rng.uniform(*PAD_SPACING) for j in range(3)
    )
    assert 2 * PAD_HALF < 2 * min(PAD_SPACING)
    assert max(PAD_SPACING) + R.safety_radius + R.spare < R.window
    assert (LIGHT_RANGE - 1.10 - R.barrier_half) / R.max_speed >= R.reaction
    return offsets
