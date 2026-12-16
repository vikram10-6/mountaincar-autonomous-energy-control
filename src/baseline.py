"""Non-learning reference policies.

* random       - uniform random actions (the required random-policy baseline).
* always_right - naive "push towards the goal" controller; shows why momentum is needed.
* energy_pump  - hand-written physics heuristic: push in the direction of the current
                 velocity. Not RL; it is an engineering reference that tells us how good
                 a simple rule can be, which matters for the business case.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

PUSH_LEFT, NO_PUSH, PUSH_RIGHT = 0, 1, 2


def make_random_policy(seed: int, n_actions: int = 3) -> Callable[[np.ndarray], int]:
    rng = np.random.default_rng(seed)
    return lambda observation: int(rng.integers(n_actions))


def always_right_policy(observation: np.ndarray) -> int:
    return PUSH_RIGHT


def energy_pump_policy(observation: np.ndarray) -> int:
    velocity = float(observation[1])
    return PUSH_RIGHT if velocity >= 0.0 else PUSH_LEFT


def get_baseline_policies(seed: int) -> dict[str, Callable[[np.ndarray], int]]:
    return {
        "random": make_random_policy(seed),
        "always_right": always_right_policy,
        "energy_pump_heuristic": energy_pump_policy,
    }
