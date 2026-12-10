"""Simplified six-DOF, constant-mass booster landing task in MuJoCo."""
from pathlib import Path
import math
import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np


class BoosterLanding(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 30}
    DT, SUBSTEPS = 1/30, 8
    REST_Z = 5.25
    MAX_ENGINE = 24000.
    MAX_GIMBAL = math.radians(12)
    ENGINE_POINTS = np.array([[0., 0., -3.8]])
    STAGES = {"touchdown": (1, 4, .3), "approach": (6, 18, 3), "inbound": (25, 45, 8),
              "distant": (65, 115, 45)}

    def __init__(self, stage="approach", render_mode=None):
        super().__init__()
        if stage not in self.STAGES:
            raise ValueError(f"Unknown stage: {stage}")
        self.stage, self.render_mode = stage, render_mode
        self.model = mujoco.MjModel.from_xml_path(str(Path(__file__).with_name("scene.xml")))
        self.data = mujoco.MjData(self.model)
        self.rocket = self.model.body("booster").id
        self.feet = [self.model.geom(f"foot{i}").id for i in range(4)]
        self.pad = self.model.geom("pad").id
        self.rocket_geoms = set(np.flatnonzero(self.model.geom_bodyid == self.rocket))
        self.action_space = spaces.Box(-1, 1, (4,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, (23,), dtype=np.float32)
        self.max_steps = 1350
        self.viewer = None

    @property
    def position(self): return self.data.xpos[self.rocket].copy()
    @property
    def velocity(self): return self.data.qvel[:3].copy()
    @property
    def omega(self): return self.data.qvel[3:6].copy()
    @property
    def rotation(self): return self.data.xmat[self.rocket].reshape(3, 3).copy()
    @property
    def thrust_direction_world(self):
        d = np.array([math.sin(self.gimbal[0]), math.sin(self.gimbal[1]), 1.])
        return self.rotation @ (d / np.linalg.norm(d))

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self.max_steps = 2700 if self.stage == "distant" else 1350
        lo, hi, lateral = self.STAGES[self.stage]
        rng, options = self.np_random, options or {}
        position = [*rng.uniform(-lateral, lateral, 2), self.REST_Z+rng.uniform(lo, hi)]
        angles = rng.uniform(-.025, .025, 3)
        velocity = [*rng.uniform(-.2, .2, 2), -rng.uniform(.3, 1.5)]
        angular_velocity = np.zeros(3)
        if self.stage == "distant":
            # An annulus guarantees a lateral recovery, from any compass bearing.
            bearing, radius = rng.uniform(-math.pi, math.pi), rng.uniform(20, lateral)
            position[:2] = [radius*math.cos(bearing), radius*math.sin(bearing)]
            angles = rng.uniform([-.14, -.14, -.10], [.14, .14, .10])
            velocity = [*rng.uniform(-2., 2., 2), -rng.uniform(2., 6.)]
            angular_velocity = rng.uniform(-.04, .04, 3)
        self.data.qpos[:3] = options.get("position", position)
        q = np.empty(4)
        mujoco.mju_euler2Quat(q, angles, "xyz")
        self.data.qpos[3:7] = options.get("quaternion", q)
        self.data.qvel[:3] = options.get("velocity", velocity)
        self.data.qvel[3:] = options.get("angular_velocity", angular_velocity)
        self.throttles, self.gimbal = np.zeros(1), np.zeros(2)
        self.contacts = np.zeros(4, dtype=bool)
        self.steps = 0
        self.hold = self.elapsed = 0.
        self.failure, self.done = "", False
        self.touchdown_speed = None
        self.max_free_rise = self.upward_distance = self.upward_seconds = 0.
        self.max_upward_speed = self.post_contact_rise = 0.
        self.ever_contact = False
        mujoco.mj_forward(self.model, self.data)
        self.lowest_z = float(self.position[2])
        self.contact_lowest_z = None
        self.initial_state = {"position": self.position.tolist(), "velocity": self.velocity.tolist(),
                              "quaternion": self.data.qpos[3:7].tolist(), "angular_velocity": self.omega.tolist()}
        self.last_potential = self._potential()
        return self._obs(), self._info()

    def _obs(self):
        # Near-ground detail is retained alongside far-field coordinates.
        p = self.position - [0, 0, self.REST_Z]
        return np.concatenate([p/10, self.velocity/5, self.rotation[:, 2], self.omega,
                               self.throttles, self.gimbal/self.MAX_GIMBAL,
                               self.contacts.astype(float), [self.hold/1.5], np.tanh(p)]).astype(np.float32)

    def _potential(self):
        return -2*np.linalg.norm(self.position-[0, 0, self.REST_Z])-.3*np.linalg.norm(self.velocity)-4*(1-self.rotation[2, 2])

    def _info(self):
        success = bool(self.hold >= 1.5 and not self.failure)
        return {"is_success": success, "reason": self.failure or ("landed" if success else "flying"),
                "support_seconds": self.hold, "contacts": self.contacts.astype(int).tolist(),
                "touchdown_speed": self.touchdown_speed, "elapsed_seconds": self.elapsed,
                "lateral_error": float(np.linalg.norm(self.position[:2])), "stage": self.stage,
                "initial_state": self.initial_state,
                "max_free_rise_m": self.max_free_rise, "upward_distance_m": self.upward_distance,
                "upward_seconds": self.upward_seconds, "max_upward_speed_mps": self.max_upward_speed,
                "post_contact_rise_m": self.post_contact_rise,
                "objective": "descending landing v3"}

    def _track_descent(self, previous_z, dt):
        z = float(self.position[2])
        if self.contacts.any():
            if not self.ever_contact: self.contact_lowest_z = z
            self.ever_contact = True
        if not self.ever_contact:
            self.lowest_z = min(self.lowest_z, z)
            self.max_free_rise = max(self.max_free_rise, z-self.lowest_z)
            self.upward_distance += max(0., z-previous_z)
            self.max_upward_speed = max(self.max_upward_speed, float(self.velocity[2]))
            if self.velocity[2] > .001: self.upward_seconds += dt
            # Numerical tolerance only; no clamping of position, velocity or thrust.
            if self.max_free_rise > .001:
                self.failure = self.failure or "upward flight"
        else:
            # Contact compression can rebound slightly. Never exempt a relaunch.
            self.contact_lowest_z = min(self.contact_lowest_z, z)
            self.post_contact_rise = max(self.post_contact_rise, z-self.contact_lowest_z)
            if self.post_contact_rise > .02:
                self.failure = self.failure or "post-contact rise"

    def step(self, action):
        if self.done: raise RuntimeError("Reset after an episode ends")
        action = np.asarray(action, dtype=float)
        if action.shape != (4,) or not np.isfinite(action).all():
            raise ValueError("Expected four finite actions")
        action = np.clip(action, -1, 1)
        dt = self.model.opt.timestep
        for _ in range(self.SUBSTEPS):
            self.throttles += ((action[0]+1)/2-self.throttles)*(1-math.exp(-dt/.12))
            self.gimbal += np.clip(action[1:3]*self.MAX_GIMBAL-self.gimbal, -dt*1.5, dt*1.5)
            self.data.qfrc_applied[:] = 0
            force = self.thrust_direction_world * self.throttles[0]*self.MAX_ENGINE
            mujoco.mj_applyFT(self.model, self.data, force, self.rotation @ np.array([0, 0, action[3]*400]),
                             self.position+self.rotation@self.ENGINE_POINTS[0], self.rocket, self.data.qfrc_applied)
            speed = float(np.linalg.norm(self.velocity))
            previous_z = float(self.position[2])
            mujoco.mj_step(self.model, self.data)
            mujoco.mj_forward(self.model, self.data)
            self.contacts[:] = False
            for c in self.data.contact:
                if c.dist > .003: continue
                pair = {int(c.geom1), int(c.geom2)}
                if not pair & self.rocket_geoms: continue
                if pair <= self.rocket_geoms: continue
                for i, foot in enumerate(self.feet):
                    if pair == {foot, self.pad}: self.contacts[i] = True
                if not any(pair == {foot, self.pad} for foot in self.feet):
                    self.failure = "off-pad / body collision"
            if self.contacts.any() and self.touchdown_speed is None:
                self.touchdown_speed = speed
            if self.contacts.any() and speed > 2.:
                self.failure = "hard landing"
            self._track_descent(previous_z, dt)
        self.steps += 1
        self.elapsed = self.steps*self.DT
        stable = (self.contacts.all() and np.linalg.norm(self.velocity) < .12 and
                  np.linalg.norm(self.omega) < .08 and self.rotation[2, 2] > math.cos(.08) and
                  self.throttles[0]*self.MAX_ENGINE < .05*1200*9.81)
        self.hold = self.hold+self.DT if stable else 0.
        if self.rotation[2, 2] < .65: self.failure = self.failure or "tipped over"
        lateral_limit, ceiling = (100, 180) if self.stage == "distant" else (40, 100)
        if np.linalg.norm(self.position[:2]) > lateral_limit or self.position[2] > ceiling:
            self.failure = self.failure or "out of bounds"
        potential = self._potential()
        reward = potential-self.last_potential-.01-.002*self.throttles[0]
        if not self.ever_contact: reward -= 5*max(0., float(self.velocity[2]))
        self.last_potential = potential
        success = self._info()["is_success"]
        terminated = bool(self.failure or success)
        truncated = bool(self.steps >= self.max_steps and not terminated)
        if truncated: self.failure = "timeout"
        reward += 100 if success else -100 if self.failure else 0
        self.done = terminated or truncated
        return self._obs(), float(reward), terminated, truncated, self._info()

    def render(self):
        from .viewer import SoftwareViewer
        if self.viewer is None: self.viewer = SoftwareViewer()
        return self.viewer.draw(self)

    def close(self):
        if self.viewer: self.viewer.close()
