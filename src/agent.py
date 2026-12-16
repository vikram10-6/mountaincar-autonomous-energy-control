"""Tabular Q-learning agent (NumPy) with epsilon-greedy exploration.

Update rule (Watkins, 1989):
    Q(s, a) <- Q(s, a) + alpha * [ r + gamma * max_a' Q(s', a') * (1 - terminated) - Q(s, a) ]

Time-limit truncation is NOT treated as a terminal state: the agent still
bootstraps from s', because the episode was cut off, not finished.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


class LinearEpsilonSchedule:
    """Linearly decays epsilon from `start` to `end` over `decay_episodes`, then holds it."""

    def __init__(self, start: float, end: float, decay_episodes: int):
        self.start, self.end = float(start), float(end)
        self.decay_episodes = max(1, int(decay_episodes))

    def value(self, episode: int) -> float:
        fraction = min(1.0, episode / self.decay_episodes)
        return self.start + fraction * (self.end - self.start)


class QLearningAgent:
    def __init__(
        self,
        state_shape: tuple[int, ...],
        n_actions: int,
        learning_rate: float = 0.1,
        discount_factor: float = 0.99,
        q_init: float = 0.0,
        seed: int | None = None,
    ):
        if not 0.0 < learning_rate <= 1.0:
            raise ValueError("learning_rate must be in (0, 1].")
        if not 0.0 <= discount_factor <= 1.0:
            raise ValueError("discount_factor must be in [0, 1].")
        self.state_shape = tuple(state_shape)
        self.n_actions = int(n_actions)
        self.learning_rate = float(learning_rate)
        self.discount_factor = float(discount_factor)
        self.q_table = np.full(self.state_shape + (self.n_actions,), float(q_init), dtype=np.float64)
        self.visit_counts = np.zeros(self.state_shape + (self.n_actions,), dtype=np.int64)
        self.rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------ acting
    def greedy_action(self, state: tuple[int, ...]) -> int:
        """Deterministic greedy action (lowest index wins ties) - used for evaluation."""
        return int(np.argmax(self.q_table[state]))

    def act(self, state: tuple[int, ...], epsilon: float) -> int:
        """Epsilon-greedy action with random tie-breaking - used during training."""
        if self.rng.random() < epsilon:
            return int(self.rng.integers(self.n_actions))
        q_values = self.q_table[state]
        best = np.flatnonzero(q_values == q_values.max())
        return int(self.rng.choice(best))

    # ---------------------------------------------------------------- learning
    def update(self, state, action: int, reward: float, next_state, terminated: bool) -> float:
        """Apply one Q-learning update and return the TD error."""
        bootstrap = 0.0 if terminated else self.discount_factor * float(np.max(self.q_table[next_state]))
        td_target = reward + bootstrap
        td_error = td_target - self.q_table[state + (action,)]
        self.q_table[state + (action,)] += self.learning_rate * td_error
        self.visit_counts[state + (action,)] += 1
        return float(td_error)

    # ------------------------------------------------------------- persistence
    def save(self, path: str | Path, metadata: dict | None = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            q_table=self.q_table,
            visit_counts=self.visit_counts,
            learning_rate=self.learning_rate,
            discount_factor=self.discount_factor,
            metadata=np.array(str(metadata or {})),
        )

    @classmethod
    def load(cls, path: str | Path) -> "QLearningAgent":
        data = np.load(path, allow_pickle=False)
        q_table = data["q_table"]
        agent = cls(q_table.shape[:-1], q_table.shape[-1], float(data["learning_rate"]), float(data["discount_factor"]))
        agent.q_table = q_table.copy()
        agent.visit_counts = data["visit_counts"].copy()
        return agent
