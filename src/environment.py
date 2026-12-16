"""Environment creation and state discretisation for Gymnasium MountainCar-v0.

State  : (position, velocity) - continuous, bounded by the observation space.
Actions: 0 = push left, 1 = no push, 2 = push right.
Reward : -1 per time step, episode terminates when position >= 0.5 (the goal).
         No reward shaping is added; the only learning signal is "how fast did we finish".
"""

from __future__ import annotations

from typing import Callable

import gymnasium as gym
import numpy as np

ACTION_NAMES = {0: "push left", 1: "no push", 2: "push right"}


def make_env(env_id: str = "MountainCar-v0", max_episode_steps: int = 200, render_mode: str | None = None) -> gym.Env:
    """Create the unmodified Gymnasium environment (default 200-step time limit)."""
    return gym.make(env_id, max_episode_steps=max_episode_steps, render_mode=render_mode)


class StateDiscretizer:
    """Maps a continuous (position, velocity) observation to a grid cell index."""

    def __init__(self, low: np.ndarray, high: np.ndarray, bins: tuple[int, int]):
        self.low = np.asarray(low, dtype=np.float64)
        self.high = np.asarray(high, dtype=np.float64)
        self.bins = tuple(int(b) for b in bins)
        if len(self.bins) != len(self.low):
            raise ValueError("One bin count is required per state dimension.")
        self.bin_width = (self.high - self.low) / np.asarray(self.bins)

    @classmethod
    def from_env(cls, env: gym.Env, bins: tuple[int, int]) -> "StateDiscretizer":
        space = env.observation_space
        return cls(space.low, space.high, bins)

    def discretize(self, observation: np.ndarray) -> tuple[int, ...]:
        ratios = (np.asarray(observation, dtype=np.float64) - self.low) / self.bin_width
        indices = np.clip(ratios.astype(int), 0, np.asarray(self.bins) - 1)
        return tuple(int(i) for i in indices)

    def cell_centres(self) -> tuple[np.ndarray, np.ndarray]:
        """Centre coordinates of each bin, per dimension (used for plots)."""
        return tuple(self.low[d] + (np.arange(self.bins[d]) + 0.5) * self.bin_width[d] for d in range(len(self.bins)))


def run_policy_episodes(
    env: gym.Env,
    policy_fn: Callable[[np.ndarray], int],
    seeds: list[int],
    record_trajectory: bool = False,
) -> list[dict]:
    """Run one episode per seed with a fixed policy and return per-episode records.

    The seed fixes the start state (position ~ U[-0.6, -0.4], velocity 0), so the
    same seed list gives every policy exactly the same start conditions.
    """
    records = []
    for seed in seeds:
        observation, _ = env.reset(seed=int(seed))
        total_reward, length, terminated, truncated = 0.0, 0, False, False
        trajectory = [observation.tolist()] if record_trajectory else None
        actions = [] if record_trajectory else None
        while not (terminated or truncated):
            action = int(policy_fn(observation))
            observation, reward, terminated, truncated, _ = env.step(action)
            total_reward += float(reward)
            length += 1
            if record_trajectory:
                trajectory.append(observation.tolist())
                actions.append(action)
        record = {"seed": int(seed), "reward": total_reward, "length": length, "success": int(terminated),
                  "final_velocity": float(observation[1])}
        if record_trajectory:
            record["trajectory"] = trajectory
            record["actions"] = actions
        records.append(record)
    return records
