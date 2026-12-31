"""Development routes only. No acceptance rides are sampled here."""

import unittest
from dataclasses import replace

import numpy as np

from hl.experiment import encode
from hl.scene import TORQUE
from trail.checks import coast
from trail.course import SPLITS, gap, generate, point
from trail.decision import pair
from trail.experiment import BASE, RIDERS, SLOW, initial
from trail.judge import PHASES, judge
from trail.native import simulate
from trail.rules import R
from trail.signals import PAD_HALF, lights
from trail.world import model


class Trail(unittest.TestCase):
    def setUp(self):
        self.s = next(generate(100, "train1", 1))

    def test_splits_and_actual_poses(self):
        self.assertEqual(
            encode(initial(self.s)), encode(initial(next(generate(100, "train1", 1))))
        )
        states = set()
        families = set()
        patterns = set()
        seeds = set()
        for name in SPLITS[:2]:
            f, p = set(), set()
            for s in generate(100, name, 12):
                q = initial(s)
                self.assertNotIn(s.seed, seeds)
                self.assertNotIn(q["state"], states)
                self.assertEqual(max(map(abs, q["qvel"])), 0.0)
                states.add(q["state"])
                seeds.add(s.seed)
                f.add(s.family)
                p.add(s.pattern)
                self.assertEqual(s.family % R.parts, SPLITS.index(name))
                self.assertEqual(s.pattern % R.parts, SPLITS.index(name))
            self.assertTrue(f.isdisjoint(families))
            self.assertTrue(p.isdisjoint(patterns))
            families.update(f)
            patterns.update(p)

    def test_limits_floor_and_rolling(self):
        m = model(self.s)
        np.testing.assert_array_equal(m.actuator_ctrlrange[:, 1], TORQUE)
        np.testing.assert_array_equal(m.actuator_trnid[:, 0], np.arange(1, 30))
        self.assertEqual(m.neq, 4)
        self.assertTrue(all(i >= 31 for i in m.eq_obj1id))
        self.assertTrue(all(i >= 31 for i in m.eq_obj2id))
        for h in R.stone_height:
            s = replace(self.s, stone=(*self.s.stone[:2], h))
            d, loaded, v = coast(s)
            self.assertEqual(loaded, ["front_tire", "rear_tire"])
            self.assertGreater(v, 0)
            self.assertGreater(d, 6)

    def test_no_propulsion(self):
        for name in ("no_pedals", "off"):
            t, w, *_ = simulate(self.s, *RIDERS[name], seconds=18)
            result = judge(self.s, t, w)
            self.assertFalse(result["success"])
            self.assertFalse(result["phases"]["mount"])
            self.assertLess(result["distance"], 1)
            self.assertLessEqual(np.max(t.saturation), 1)
            self.assertTrue(np.all(t.push == 0))

    def test_reproducible_reset_and_no_lookahead(self):
        t, w, init, _ = simulate(self.s, SLOW, BASE, seconds=10)
        obs = tuple(
            (x, -y, amp, hz, phase + 1) for x, y, amp, hz, phase in self.s.obstacles
        )
        other = replace(
            self.s,
            obstacles=obs,
            seed=0,
            pushes=((180.0, -33.0, 120), (245.0, 33.0, 120)),
        )
        t1, _, _, _ = simulate(other, SLOW, BASE, seconds=10)
        t2, _, init2, _ = simulate(self.s, SLOW, BASE, seconds=10)
        self.assertFalse(w)
        np.testing.assert_array_equal(init, init2)
        np.testing.assert_array_equal(t, t2)
        np.testing.assert_array_equal(t, t1)
        self.assertLessEqual(np.max(t.saturation), 1.0)
        self.assertGreater(t.along[-1], 1)

    def test_sweep_and_arclength(self):
        s = self.s
        grid = s.grid()
        self.assertLess(point(grid, s.middle + 20)[0], point(grid, s.middle)[0])
        for k in range(2):
            start, end = s.bends[k * 2 : k * 2 + 2]
            self.assertAlmostEqual(
                point(grid, end)[2] - point(grid, start)[2],
                s.angle * (-1) ** k,
                places=5,
            )
        for block in s.obstacles[1::2]:
            times = np.linspace(0, 10, 101)
            y = gap(block, times)
            self.assertGreater(np.ptp(y), 1.9)
            self.assertLess(max(abs(y)) + R.window, R.half_width)

    def test_lamp_response_and_hidden_signal(self):
        s = next(generate(35483464923598105939952123214435371422, "train2", 1))
        result = pair(s)
        a, b, blind = result["outcomes"]
        self.assertTrue(a["hit"] and b["hit"])
        self.assertFalse(blind["hit"])
        self.assertGreater(result["rear_difference"], 0.4)
        self.assertGreater(result["identical_steps"], 1200)

    def test_terminal_requires_full_stand_and_matches_extended_simulation(self):
        s = next(generate(297953604499147911871551204593776261631, "train3", 1))
        params = RIDERS["damped"]
        t, w, *_ = simulate(s, *params)
        full, warning, *_ = simulate(s, *params, stop_early=False)
        self.assertFalse(w or warning)
        self.assertLess(len(t), len(full))
        np.testing.assert_array_equal(t, full[: len(t)])
        result = judge(s, t)
        self.assertTrue(result["success"])
        self.assertEqual(result["stand"], R.stand)
        self.assertEqual(encode(result), encode(judge(s, full)))
        self.assertFalse(judge(s, t[:-1])["success"])
        t.rf[-1] = 0
        self.assertFalse(judge(s, t)["success"])

    def test_lights_and_actual_tire_crossing(self):
        s = next(generate(35483464923598105939952123214435371422, "train2", 1))
        self.assertEqual(len(lights(s)), 3)
        t, w, _, _ = simulate(s, *RIDERS["phased"])
        result = judge(s, t, w)
        self.assertTrue(result["success"], result)
        self.assertEqual(len(result["pads"]), 3)
        self.assertLess(
            max(abs(v) for row in result["pads"] for v in row["errors"]), PAD_HALF
        )
        for axle, force in (("front", "frontwheel"), ("rear", "backwheel")):
            i = int(np.argmax(t[axle + "Station"] >= s.obstacles[0][0]))
            for name in (axle + "Cross", force):
                before = t[name][i]
                t[name][i] = 0.0
                self.assertEqual(judge(s, t)["reason"], "wrong_pad")
                t[name][i] = before

    def test_continuous_ride_and_counterexamples(self):
        s = self.s
        t, w, _, _ = simulate(s, SLOW, BASE)
        r = judge(s, t, w)
        self.assertTrue(r["success"], r)
        self.assertEqual(sum(r["phases"].values()), len(PHASES))
        self.assertEqual(r["gates"], 12)
        self.assertGreater(r["distance"], 430.0)
        self.assertGreater(min(b["yaw"] for b in r["bends"]), 90.0)
        self.assertGreater(min(r["step_load_seconds"]), R.top_time)
        self.assertEqual(np.count_nonzero(t.push), sum(p[2] for p in s.pushes))
        for key, x, reason in [
            ("frontStone", 0.0, "step"),
            ("push", 0.0, "missing_push"),
            ("steer", 0.0, "turn"),
        ]:
            y = t[key].copy()
            t[key][:] = x
            self.assertEqual(judge(s, t)["reason"], reason)
            t[key][:] = y
        for key, x, reason in [
            ("space", -0.01, "collision"),
            ("roll", 0.60, "fall"),
            ("saturation", 1.2, "torque"),
            ("lf", 2.0, "support"),
        ]:
            old = t[key][30000]
            t[key][30000] = x
            result = judge(s, t)
            self.assertEqual(result["reason"], reason)
            self.assertLess(result["distance"], 100.0)
            t[key][30000] = old


if __name__ == "__main__":
    unittest.main()
