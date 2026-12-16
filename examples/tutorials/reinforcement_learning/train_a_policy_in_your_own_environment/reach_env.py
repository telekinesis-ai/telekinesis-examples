"""
A body on a plane that learns to reach a goal position and heading, written as an RLBotics VecEnv.

Used by train_reach.py.
"""

import math

import torch
from tensordict import TensorDict
from telekinesis.rlbotics.envs.base import VecEnv


class ReachEnv(VecEnv):
    """Push and turn a body to a random goal pose, in num_envs copies stepped together."""

    def __init__(self, num_envs: int, device: str):
        # =========================== Set What the Runner Reads ======================
        self.num_envs = num_envs
        self.num_actions = 3  # A force in x and in y, and a torque.
        self.device = torch.device(device)
        self.max_episode_length = 100  # Steps before the time limit ends an episode: 5 s at 20 Hz.
        self.cfg = {
            "dt": 0.05,
            "max_acceleration": 4.0,
            "max_angular_acceleration": 12.0,
            "arena_size": 2.0,
        }

        # The actions are bounded, so export() builds the clipping into the exported policy.
        self.action_low = torch.full((self.num_actions,), -1.0, device=self.device)
        self.action_high = torch.full((self.num_actions,), 1.0, device=self.device)

        # =========================== Create the State ===============================
        self.pos = torch.zeros(num_envs, 2, device=self.device)
        self.vel = torch.zeros(num_envs, 2, device=self.device)
        self.heading = torch.zeros(num_envs, device=self.device)  # In radians.
        self.ang_vel = torch.zeros(num_envs, device=self.device)
        self.goal_pos = torch.zeros(num_envs, 2, device=self.device)
        self.goal_heading = torch.zeros(num_envs, device=self.device)
        self.episode_length_buf = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self.reset()

    def _respawn(self, ids: torch.Tensor):
        """Start new episodes in these copies: the body at rest at a random pose, a random goal."""
        n = len(ids)
        self.pos[ids] = torch.empty(n, 2, device=self.device).uniform_(-1.0, 1.0)
        self.vel[ids] = 0.0
        self.heading[ids] = torch.empty(n, device=self.device).uniform_(-math.pi, math.pi)
        self.ang_vel[ids] = 0.0
        self.goal_pos[ids] = torch.empty(n, 2, device=self.device).uniform_(-1.0, 1.0)
        self.goal_heading[ids] = torch.empty(n, device=self.device).uniform_(-math.pi, math.pi)
        self.episode_length_buf[ids] = 0

    def _heading_error(self) -> torch.Tensor:
        """The turn from the heading to the goal heading, wrapped to [-pi, pi]."""
        turn = self.goal_heading - self.heading
        return torch.atan2(torch.sin(turn), torch.cos(turn))

    def _observations(self) -> TensorDict:
        """The "policy" group, 7 values: goal offset, velocity, heading error and turn rate."""
        error = self._heading_error()
        # sin and cos of the heading error, so that the observation does not jump at +-180 degrees.
        heading = torch.stack([error.sin(), error.cos(), self.ang_vel], dim=-1)
        obs = torch.cat([self.goal_pos - self.pos, self.vel, heading], dim=-1)
        return TensorDict({"policy": obs}, batch_size=(self.num_envs,), device=self.device)

    def reset(self) -> TensorDict:
        """Start a new episode in every environment."""
        self._respawn(torch.arange(self.num_envs, device=self.device))
        return self._observations()

    def get_observations(self) -> TensorDict:
        """Return the current observations without stepping."""
        return self._observations()

    def step(self, actions: torch.Tensor):
        """Apply one batch of actions and return the observations, rewards, dones and extras."""
        # =========================== Advance the Simulation =========================
        dt = self.cfg["dt"]
        actions = actions.clamp(-1.0, 1.0)
        force, torque = actions[:, :2], actions[:, 2]
        self.vel = 0.9 * self.vel + force * self.cfg["max_acceleration"] * dt  # 0.9 is friction.
        self.pos = self.pos + self.vel * dt
        self.ang_vel = 0.9 * self.ang_vel + torque * self.cfg["max_angular_acceleration"] * dt
        self.heading = self.heading + self.ang_vel * dt
        self.episode_length_buf += 1

        # =========================== Compute the Reward and the Episode End =========
        distance = torch.linalg.norm(self.goal_pos - self.pos, dim=-1)
        heading_error = self._heading_error().abs()
        # Close to the goal and facing its heading, with little force and torque.
        rewards = -distance - 0.3 * heading_error - 0.01 * (actions**2).sum(dim=-1)
        terminated = (self.pos.abs() > self.cfg["arena_size"]).any(dim=-1)  # Left the arena.
        time_outs = self.episode_length_buf >= self.max_episode_length
        dones = terminated | time_outs

        # Logged as Episode final_distance and final_heading_error, over the episodes that ended.
        final_distance = torch.where(dones, distance, torch.nan)
        final_heading_error = torch.where(dones, torch.rad2deg(heading_error), torch.nan)

        # =========================== Reset the Finished Environments ================
        # Reset in the same step, so every step the runner receives is a real transition.
        finished = dones.nonzero(as_tuple=False).squeeze(-1)
        if finished.numel() > 0:
            self._respawn(finished)

        # time_outs stays separate from dones, so an episode cut off by the clock is not a failure.
        episode = {"final_distance": final_distance, "final_heading_error": final_heading_error}
        return self._observations(), rewards, dones, {"time_outs": time_outs, "episode": episode}
