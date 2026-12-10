import unittest
import numpy as np
from landing import BoosterLanding
from landing.controller import teacher_action


class LandingPhysicsTests(unittest.TestCase):
    def run_episode(self, env, policy):
        for _ in range(env.max_steps):
            _, _, done, truncated, info = env.step(policy(env))
            if done or truncated: return info
        self.fail("Episode did not terminate")

    def test_soft_landing_is_supported_with_engine_off(self):
        env = BoosterLanding("touchdown")
        env.reset(seed=17)
        info = self.run_episode(env, teacher_action)
        self.assertTrue(info["is_success"], info)
        self.assertTrue(env.contacts.all())
        self.assertLess(env.throttles[0], .025)
        self.assertLess(np.linalg.norm(env.velocity), .12)
        self.assertAlmostEqual(env.position[2], env.REST_Z, delta=.03)
        with self.assertRaises(RuntimeError): env.step(np.zeros(4))

    def test_ballistic_impact_is_not_success(self):
        env = BoosterLanding()
        env.reset(seed=1, options={"position":[0,0,8], "velocity":[0,0,-5], "quaternion":[1,0,0,0]})
        info = self.run_episode(env, lambda e: [-1,0,0,0])
        self.assertFalse(info["is_success"])
        self.assertEqual(info["reason"], "hard landing")

    def test_ground_outside_pad_is_failure(self):
        env = BoosterLanding()
        env.reset(seed=1, options={"position":[15,0,6], "velocity":[0,0,-.1], "quaternion":[1,0,0,0]})
        info = self.run_episode(env, lambda e: [-1,0,0,0])
        self.assertFalse(info["is_success"])
        self.assertEqual(info["reason"], "off-pad / body collision")

    def test_hover_cannot_count_as_landed(self):
        env = BoosterLanding()
        env.reset(seed=1, options={"position":[0,0,10], "velocity":[0,0,0], "quaternion":[1,0,0,0]})
        env.throttles[:] = 1200*9.81/env.MAX_ENGINE
        for _ in range(60): env.step([2*env.throttles[0]-1,0,0,0])
        self.assertFalse(env._info()["is_success"])
        self.assertEqual(env.hold, 0)

    def test_reproducible_reset_and_invalid_actions(self):
        env = BoosterLanding()
        a, _ = env.reset(seed=42)
        env.step(np.zeros(4))
        b, _ = env.reset(seed=42)
        np.testing.assert_array_equal(a, b)
        for action in ([0,0], [np.nan,0,0,0]):
            with self.assertRaises(ValueError): env.step(action)

    def test_distant_starts_require_recovery_and_fit_bounds(self):
        env = BoosterLanding("distant")
        quadrants, heights, tilts, speeds = set(), [], [], []
        for seed in range(100):
            obs, info = env.reset(seed=seed)
            p = env.position
            radius = np.linalg.norm(p[:2])
            self.assertGreaterEqual(radius, 20)
            self.assertLessEqual(radius, 45)
            self.assertGreaterEqual(p[2]-env.REST_Z, 65)
            self.assertLessEqual(p[2]-env.REST_Z, 115)
            self.assertTrue(np.isfinite(obs).all())
            quadrants.add((p[0] > 0, p[1] > 0))
            heights.append(p[2]); tilts.append(env.rotation[2,2]); speeds.append(env.velocity[2])
            _, _, done, _, result = env.step(teacher_action(env))
            self.assertFalse(done, result)
            self.assertEqual(info["initial_state"], result["initial_state"])
        self.assertEqual(len(quadrants), 4)
        self.assertGreater(np.ptp(heights), 40)
        self.assertGreater(np.ptp(speeds), 3)
        self.assertGreater(np.ptp(tilts), .005)
        self.assertEqual(env.max_steps, 2700)
        env.stage = "touchdown"
        env.reset(seed=42)
        self.assertEqual(env.max_steps, 1350)

    def test_upward_flight_fails_without_clamping_physics(self):
        for height in (5.4, 30):
            env = BoosterLanding()
            env.reset(seed=1, options={"position":[0,0,height], "velocity":[0,0,1], "quaternion":[1,0,0,0]})
            _, _, done, _, info = env.step([-1,0,0,0])
            self.assertTrue(done)
            self.assertEqual(info["reason"], "upward flight")
            self.assertGreater(env.position[2], height)
            self.assertGreater(info["max_free_rise_m"], .001)
            self.assertFalse(info["is_success"])

    def test_contact_cannot_exempt_a_relaunch(self):
        env = BoosterLanding("touchdown")
        env.reset(seed=1, options={"position":[0,0,env.REST_Z], "velocity":[0,0,0], "quaternion":[1,0,0,0]})
        for _ in range(30): env.step([-1,0,0,0])
        self.assertTrue(env.ever_contact)
        for _ in range(90):
            _, _, done, _, info = env.step([1,0,0,0])
            if done: break
        self.assertEqual(info["reason"], "post-contact rise")
        self.assertFalse(info["is_success"])


if __name__ == "__main__": unittest.main()
