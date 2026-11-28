"""Top-down 2D push environment with randomized physics (pymunk).

An agent disc pushes an object disc around a walled arena. Each episode samples
hidden physics parameters (object mass, object friction, wall/contact
elasticity). The world model never sees these parameters directly: it must
infer them from motion, which is what makes retrieval of "similar experiences"
useful.

State (8 floats, normalized):
    [agent_x, agent_y, agent_vx, agent_vy, obj_x, obj_y, obj_vx, obj_vy]
    positions are divided by ARENA, velocities by MAX_SPEED.
Action (2 floats in [-1, 1]): the agent's target velocity (x, y) * MAX_SPEED.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict

import numpy as np
import pymunk

ARENA = 200.0          # arena side length (pymunk units)
MAX_SPEED = 150.0      # units / second
DT = 1.0 / 30.0        # control step
SUBSTEPS = 4
AGENT_R, OBJ_R = 10.0, 16.0
AGENT_MASS = 1.0
CTRL_GAIN = 12.0       # how hard the agent tracks its target velocity

STATE_DIM, ACTION_DIM, PARAM_DIM = 8, 2, 3
PARAM_NAMES = ("obj_mass", "obj_friction", "elasticity")

# Ranges for each physics split. "shifted" is held out: heavier, icier objects.
PHYSICS_RANGES = {
    "normal":  {"obj_mass": (0.5, 2.0), "obj_friction": (1.0, 3.0), "elasticity": (0.2, 0.8)},
    "shifted": {"obj_mass": (3.0, 5.0), "obj_friction": (0.1, 0.4), "elasticity": (0.2, 0.8)},
    # Narrow central range the BASE model is trained on. The retrieval head is
    # then trained on the full normal range, where the base is systematically
    # off, so it learns when retrieved evidence should override the base.
    "core":    {"obj_mass": (1.0, 1.5), "obj_friction": (1.7, 2.3), "elasticity": (0.4, 0.6)},
}


@dataclass
class Physics:
    obj_mass: float
    obj_friction: float   # linear drag coefficient (1/s): v <- v * exp(-mu * dt)
    elasticity: float

    @classmethod
    def sample(cls, rng: np.random.Generator, split: str = "normal") -> "Physics":
        r = PHYSICS_RANGES[split]
        return cls(**{k: float(rng.uniform(*r[k])) for k in PARAM_NAMES})

    def as_array(self) -> np.ndarray:
        return np.array([asdict(self)[k] for k in PARAM_NAMES], dtype=np.float32)


def _drag_velocity_func(mu: float):
    def f(body, gravity, damping, dt):
        pymunk.Body.update_velocity(body, gravity, 1.0, dt)
        body.velocity = body.velocity * math.exp(-mu * dt)
    return f


class PushEnv:
    def __init__(self, physics: Physics, rng: np.random.Generator):
        self.physics = physics
        self.rng = rng
        self.space = pymunk.Space()
        self.space.gravity = (0.0, 0.0)  # top-down

        walls = [((0, 0), (ARENA, 0)), ((ARENA, 0), (ARENA, ARENA)),
                 ((ARENA, ARENA), (0, ARENA)), ((0, ARENA), (0, 0))]
        for a, b in walls:
            seg = pymunk.Segment(self.space.static_body, a, b, 1.0)
            seg.elasticity = physics.elasticity
            seg.friction = 0.0
            self.space.add(seg)

        self.agent = pymunk.Body(AGENT_MASS, pymunk.moment_for_circle(AGENT_MASS, 0, AGENT_R))
        self.agent.velocity_func = _drag_velocity_func(2.0)
        a_shape = pymunk.Circle(self.agent, AGENT_R)
        a_shape.elasticity, a_shape.friction = physics.elasticity, 0.0

        m = physics.obj_mass
        self.obj = pymunk.Body(m, pymunk.moment_for_circle(m, 0, OBJ_R))
        self.obj.velocity_func = _drag_velocity_func(physics.obj_friction)
        o_shape = pymunk.Circle(self.obj, OBJ_R)
        o_shape.elasticity, o_shape.friction = physics.elasticity, 0.0

        self.space.add(self.agent, a_shape, self.obj, o_shape)
        self.reset()

    def reset(self) -> np.ndarray:
        margin = OBJ_R + 5
        while True:
            po = self.rng.uniform(margin + 20, ARENA - margin - 20, size=2)
            ang = self.rng.uniform(0, 2 * np.pi)
            pa = po + self.rng.uniform(35, 70) * np.array([np.cos(ang), np.sin(ang)])
            if np.all(pa > AGENT_R + 2) and np.all(pa < ARENA - AGENT_R - 2):
                break
        self.agent.position, self.agent.velocity = tuple(pa), (0.0, 0.0)
        self.obj.position, self.obj.velocity = tuple(po), (0.0, 0.0)
        return self.state()

    def state(self) -> np.ndarray:
        a, o = self.agent, self.obj
        return np.array([
            a.position.x / ARENA, a.position.y / ARENA,
            a.velocity.x / MAX_SPEED, a.velocity.y / MAX_SPEED,
            o.position.x / ARENA, o.position.y / ARENA,
            o.velocity.x / MAX_SPEED, o.velocity.y / MAX_SPEED,
        ], dtype=np.float32)

    def step(self, action: np.ndarray) -> np.ndarray:
        target = np.clip(action, -1.0, 1.0) * MAX_SPEED
        h = DT / SUBSTEPS
        for _ in range(SUBSTEPS):
            v = np.array(self.agent.velocity)
            force = CTRL_GAIN * AGENT_MASS * (target - v)
            self.agent.apply_force_at_local_point(tuple(force))
            self.space.step(h)
        return self.state()


class ScriptedPolicy:
    """Mostly 'push the object in some direction', sometimes random wandering.

    Pushing creates contacts and free sliding afterwards, which is where the
    hidden physics shows up in the data. Push direction and speed change during
    the episode so no behaviour is constant per episode; otherwise a retriever
    could match episodes by policy style instead of by physics.
    """

    def __init__(self, rng: np.random.Generator, p_push: float = 0.9):
        self.rng = rng
        self.mode_push = rng.random() < p_push
        self.noise = np.zeros(2)
        self._new_push()

    def _new_push(self):
        d = self.rng.normal(size=2)
        self.push_dir = d / (np.linalg.norm(d) + 1e-8)
        self.speed = self.rng.uniform(0.5, 1.0)

    def __call__(self, s: np.ndarray) -> np.ndarray:
        # Ornstein-Uhlenbeck noise keeps actions smooth.
        self.noise += 0.3 * (-self.noise) + 0.5 * self.rng.normal(size=2)
        if self.mode_push and self.rng.random() < 0.03:
            self.mode_push = False
        elif not self.mode_push and self.rng.random() < 0.15:
            self.mode_push = True
            self._new_push()
        elif self.rng.random() < 0.05:
            self._new_push()
        if not self.mode_push:
            return np.clip(self.noise, -1.0, 1.0).astype(np.float32)

        agent, obj = s[0:2], s[4:6]
        to_obj = obj - agent
        dist = np.linalg.norm(to_obj) + 1e-6
        # Keep the object near the middle: push away from walls.
        if np.any(obj < 0.2) or np.any(obj > 0.8):
            self.push_dir = (0.5 - obj) / (np.linalg.norm(0.5 - obj) + 1e-6)
        aligned = np.dot(to_obj / dist, self.push_dir) > 0.8
        if aligned:
            a = self.push_dir * self.speed               # drive through the object
        else:
            behind = obj - self.push_dir * (AGENT_R + OBJ_R + 8) / ARENA
            d = behind - agent
            a = d / (np.linalg.norm(d) + 1e-6)           # get behind it first
        return np.clip(a + 0.2 * self.noise, -1.0, 1.0).astype(np.float32)


def rollout_episode(physics: Physics, rng: np.random.Generator, T: int):
    env = PushEnv(physics, rng)
    policy = ScriptedPolicy(rng)
    states = np.zeros((T + 1, STATE_DIM), np.float32)
    actions = np.zeros((T, ACTION_DIM), np.float32)
    states[0] = env.state()
    for t in range(T):
        actions[t] = policy(states[t])
        states[t + 1] = env.step(actions[t])
    return states, actions
