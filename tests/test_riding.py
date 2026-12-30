"""Run with python -m unittest discover -s tests. All live scenarios are development data."""

import unittest
from dataclasses import replace

import mujoco as mj
import numpy as np

from hl.experiment import CANDIDATES, SELECTED, initial, isolate, plan, summary
from hl.judge import achieved, judge, longest
from hl.native import Params, Session, simulate
from hl.rules import RULES as R
from hl.scenario import generate, sightline
from hl.scene import GEAR, RADIUS, TORQUE, model


class Bench(unittest.TestCase):
    def test_axes_motors_and_connections(self):
        m = model()
        self.assertEqual((m.nq, m.nv, m.nu, m.neq), (50, 48, 29, 4))
        np.testing.assert_array_equal(m.actuator_trnid[:, 0], np.arange(1, 30))
        np.testing.assert_array_equal(m.actuator_ctrlrange[:, 1], TORQUE)
        np.testing.assert_array_equal(m.jnt_actfrcrange[1:30, 1], TORQUE)
        self.assertTrue(all(i >= 31 for i in m.eq_obj1id))
        self.assertTrue(all(i >= 31 for i in m.eq_obj2id))
        for j in (
            "rear",
            "front",
            "crank",
            "left_pedal",
            "right_pedal",
            "left_knee_joint",
        ):
            np.testing.assert_array_equal(m.joint(j).axis, [0, 1, 0])
        for j in ("bar", "fork"):
            np.testing.assert_array_equal(m.joint(j).axis, [0, 0, 1])
        self.assertEqual(sum(m.jnt_type == mj.mjtJoint.mjJNT_FREE), 2)
        self.assertAlmostEqual(m.opt.timestep, R.dt)

    def test_unassisted_bike(self):
        # Diagnostic input ONLY to an empty bike on a test bench, never to a ride.
        m = model(bicycle_only=True)
        self.assertEqual(m.nu, 0)
        d = mj.MjData(m)
        mj.mj_step(m, d, nstep=200)
        touching = {
            m.geom(b).name for a, b in d.contact.geom if m.geom(a).name == "ground"
        }
        self.assertEqual(touching, {"front_tire", "rear_tire"})
        self.assertLess(abs(d.qpos[0]), 1e-6)
        d.qfrc_applied[m.joint("crank").dofadr[0]] = 12.0
        mj.mj_step(m, d, nstep=1000)
        rear = d.joint("rear").qvel[0]
        self.assertAlmostEqual(rear, GEAR * d.joint("crank").qvel[0], places=3)
        self.assertAlmostEqual(rear * RADIUS, d.qvel[0], places=3)
        powered = d.qvel[0]
        self.assertGreater(powered, 0.8)
        d.qfrc_applied[:] = 0
        mj.mj_step(m, d, nstep=500)
        self.assertLess(d.qvel[0], powered)
        d.qfrc_applied[m.joint("bar").dofadr[0]] = 3.0
        mj.mj_step(m, d, nstep=80)
        self.assertGreater(d.joint("fork").qpos[0], 0)
        self.assertAlmostEqual(
            d.joint("fork").qpos[0], d.joint("bar").qpos[0], places=3
        )
        self.assertGreater(d.qpos[1], 0)

    def test_reachable_pedals_and_speed(self):
        # Check IK and rear-wheel gearing independently at racing cadence.
        s = next(generate(817, "train", 1, True))
        for a in np.linspace(-np.pi, np.pi, 36, endpoint=False):
            case = replace(s, phase=a, speed=6.3, tilt=0, x=0, y=0, heading=0)
            m = model(flat=True)
            env = Session(case, m=m)
            d = env.d
            for i in range(2):
                delta = d.site_xpos[i] - d.xpos[37 + i]
                self.assertLess(np.linalg.norm(delta - [0, 0, 0.013]), 0.0002)
            self.assertTrue((m.jnt_range[1:30, 0] < d.qpos[7:36]).all())
            self.assertTrue((m.jnt_range[1:30, 1] > d.qpos[7:36]).all())
            self.assertAlmostEqual(d.joint("rear").qvel[0] * RADIUS, 6.3)
            self.assertAlmostEqual(d.qvel[35], 6.3)

    def test_splits(self):
        a = plan(11, "train", 4, False)
        b = plan(11, "validation", 4, False)
        c = plan(11, "stress", 4, False)
        d = plan(11, "train2", 4, False)
        e = plan(11, "validation2", 4, False)
        isolate([a, b, c, d, e])
        for row in d + e:
            sc = row["scenario"]
            self.assertGreaterEqual(min(sc["family"], sc["pattern"]), 128)
            self.assertTrue(0.375 <= sc["grip"][2] <= 0.575)
        self.assertEqual(a, plan(11, "train", 4, False))
        with self.assertRaises(ValueError):
            isolate([a, a])
        with self.assertRaises(ValueError):
            isolate([a, [dict(b[0], state=a[0]["state"])]])
        for field in ["family", "pattern"]:
            collision = {**e[0]["scenario"], field: d[0]["scenario"][field]}
            with self.assertRaises(ValueError):
                isolate([d, [dict(e[0], scenario=collision)]])
        for s in generate(894, "train", 128):
            self.assertEqual(s.speed, 0)
            for space, height, time in sightline(s):
                self.assertGreater(space, R.spare)
                self.assertGreater(height, 0)
                self.assertGreater(time, R.reaction)
            self.assertEqual(sum(bool(o[2]) for o in s.obstacles), 1)

    def test_reset_and_controller_memory(self):
        a, b = generate(425, "train", 2)
        first = simulate(a, seconds=7)[0]
        simulate(b, seconds=2)
        repeat = simulate(a, seconds=7)[0]
        self.assertEqual(first.tobytes(), repeat.tobytes())
        self.assertFalse(np.any(initial(a)["qvel"]))
        self.assertLessEqual(max(first.saturation), 1)
        self.assertGreater(min(first.limit), 0)
        self.assertLess(max(first.speed), 1)

    def test_no_drive_or_no_control(self):
        s = next(generate(9321, "train", 1, True))
        t, w, _, _ = simulate(s, Params(drive=0), seconds=5)
        self.assertFalse(w)
        self.assertLess(t.vx[-1], s.speed)
        self.assertLess(sum(t.lw + t.rw), 1)
        self.assertFalse((t.lp[500:] + t.rp[500:]).any())
        t, w, _, _ = simulate(s, Params(variant=-1), seconds=3)
        self.assertEqual(max(t.saturation), 0)
        self.assertFalse(judge(s, t, w)["success"])

    def test_high_tread_launch(self):
        # Deliberately difficult cases from the second training stream.
        cases = list(generate(36558, "train2", 96))
        for i in (13, 26, 78):
            s = cases[i]
            t, warning, _, _ = simulate(s, CANDIDATES[SELECTED], 17)
            self.assertFalse(warning)
            self.assertTrue(judge(s, t, warning)["phases"]["mount"])
            self.assertLess(np.max(np.abs(t.roll[:4500])), 0.04)
            self.assertGreater(np.min(t.limit), 0)
            self.assertLess(np.max(t.speed), 1)
            self.assertLessEqual(np.max(t.saturation), 1)

    def test_continuity(self):
        mask = np.ones(6000, dtype=bool)
        mask[2900] = False
        self.assertEqual(achieved(mask, 5.0), 6000)
        self.assertAlmostEqual(longest(mask), 3.099)
        self.assertAlmostEqual(
            summary([{"success": False, "reason": "fall"}])["rate"], 0
        )


class Audit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = next(generate(846145, "train", 1))
        cls.t, cls.warning, _, _ = simulate(cls.s, CANDIDATES[SELECTED])

    def test_full_training_regression(self):
        result = judge(self.s, self.t, self.warning)
        self.assertTrue(result["success"], result)
        self.assertEqual(result["gates"], 8)
        self.assertGreaterEqual(result["fast"], 5.0)
        self.assertGreaterEqual(result["single_work"], 42.0)
        self.assertGreaterEqual(result["brake_work"], 60.0)

    def test_early_termination(self):
        for field, value, reason in [
            ("roll", 0.6, "fall"),
            ("illegal", 1, "fall"),
            ("lf", 3, "support"),
            ("limit", -0.01, "joint_angle"),
            ("speed", 1.1, "joint_speed"),
            ("saturation", 1.01, "torque"),
            ("space", -0.01, "collision"),
            ("gate", -0.01, "gate"),
            ("narrow", -0.01, "narrow"),
        ]:
            t = self.t.copy()
            t[field][15000] = value
            result = judge(self.s, t)
            self.assertEqual(result["reason"], reason)
            self.assertEqual(result["seconds"], 15.0)
            self.assertLess(result["distance"], 50.0)
            self.assertFalse(result["phases"]["stop"])
        self.assertEqual(judge(self.s, self.t[:2000], True)["reason"], "divergence")

    def test_reject_spin_coast_and_fake_recovery(self):
        t = self.t.copy()
        t.vx[(t.x >= 35) & (t.x <= 87)] = 5.95
        self.assertEqual(judge(self.s, t)["reason"], "speed")
        t = self.t.copy()
        t.lw[(t.x >= 175) & (t.x <= 215)] = 0
        self.assertEqual(judge(self.s, t)["reason"], "one_foot")
        t = self.t.copy()
        t.rp[(t.x >= 190) & (t.x <= 215)] = 0
        self.assertEqual(judge(self.s, t)["reason"], "recovery")
        t = self.t.copy()
        t.rh[t.x >= 227] = t.lh[t.x >= 227] = 0
        self.assertEqual(judge(self.s, t)["reason"], "dismount")
