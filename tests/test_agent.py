"""Automated tests for the MountainCar project.  Run:  python -m pytest -q"""

from __future__ import annotations

import numpy as np
import pytest

from src.agent import LinearEpsilonSchedule, QLearningAgent
from src.baseline import always_right_policy, energy_pump_policy, make_random_policy
from src.environment import StateDiscretizer, make_env, run_policy_episodes
from src.utils import load_config, moving_average, summarise_episodes


# ----------------------------------------------------------------- environment
def test_environment_spec_matches_assignment():
    env = make_env()
    assert env.spec.id == "MountainCar-v0"
    assert env.action_space.n == 3
    assert env.observation_space.shape == (2,)
    assert env.spec.max_episode_steps == 200


def test_reward_is_minus_one_per_step_without_shaping():
    env = make_env()
    env.reset(seed=0)
    _, reward, _, _, _ = env.step(1)
    assert reward == -1.0


def test_discretizer_bounds_and_clipping():
    env = make_env()
    disc = StateDiscretizer.from_env(env, (20, 20))
    assert disc.discretize(env.observation_space.low) == (0, 0)
    assert disc.discretize(env.observation_space.high) == (19, 19)
    assert disc.discretize(np.array([10.0, -10.0])) == (19, 0)  # out-of-range values are clipped


def test_discretizer_rejects_mismatched_bins():
    with pytest.raises(ValueError):
        StateDiscretizer(np.zeros(2), np.ones(2), (10,))


# ----------------------------------------------------------------------- agent
def test_q_update_matches_formula_non_terminal():
    agent = QLearningAgent((2, 2), 3, learning_rate=0.5, discount_factor=0.9)
    agent.q_table[(1, 1)] = [0.0, -2.0, -4.0]
    agent.update((0, 0), 2, -1.0, (1, 1), terminated=False)
    # target = -1 + 0.9 * max(0, -2, -4) = -1 ; new = 0 + 0.5 * (-1 - 0) = -0.5
    assert agent.q_table[0, 0, 2] == pytest.approx(-0.5)


def test_q_update_terminal_does_not_bootstrap():
    agent = QLearningAgent((2, 2), 3, learning_rate=1.0, discount_factor=0.99)
    agent.q_table[(1, 1)] = [100.0, 100.0, 100.0]
    agent.update((0, 0), 0, -1.0, (1, 1), terminated=True)
    assert agent.q_table[0, 0, 0] == pytest.approx(-1.0)


def test_epsilon_greedy_extremes():
    agent = QLearningAgent((1, 1), 3, seed=0)
    agent.q_table[0, 0] = [0.0, 5.0, 1.0]
    assert all(agent.act((0, 0), epsilon=0.0) == 1 for _ in range(50))
    random_actions = {agent.act((0, 0), epsilon=1.0) for _ in range(200)}
    assert random_actions == {0, 1, 2}


def test_epsilon_schedule():
    schedule = LinearEpsilonSchedule(1.0, 0.1, 10)
    assert schedule.value(0) == pytest.approx(1.0)
    assert schedule.value(5) == pytest.approx(0.55)
    assert schedule.value(10) == pytest.approx(0.1)
    assert schedule.value(1000) == pytest.approx(0.1)


def test_invalid_hyperparameters_raise():
    with pytest.raises(ValueError):
        QLearningAgent((2, 2), 3, learning_rate=0.0)
    with pytest.raises(ValueError):
        QLearningAgent((2, 2), 3, discount_factor=1.5)


def test_save_and_load_roundtrip(tmp_path):
    agent = QLearningAgent((3, 4), 3, learning_rate=0.2, discount_factor=0.95, seed=1)
    agent.q_table = np.random.default_rng(0).normal(size=agent.q_table.shape)
    agent.save(tmp_path / "q.npz")
    loaded = QLearningAgent.load(tmp_path / "q.npz")
    np.testing.assert_array_equal(agent.q_table, loaded.q_table)
    assert loaded.learning_rate == pytest.approx(0.2)
    assert loaded.discount_factor == pytest.approx(0.95)


# ------------------------------------------------------- evaluation & baselines
def test_evaluation_is_reproducible_for_same_seeds():
    env = make_env()
    a = run_policy_episodes(env, make_random_policy(5), [1, 2, 3])
    b = run_policy_episodes(env, make_random_policy(5), [1, 2, 3])
    assert a == b


def test_baselines_behave_as_expected():
    env = make_env()
    seeds = list(range(5))
    always_right = summarise_episodes(run_policy_episodes(env, always_right_policy, seeds))
    assert always_right["success_rate"] == 0.0  # the engine is too weak to drive straight up
    pump = summarise_episodes(run_policy_episodes(env, energy_pump_policy, seeds))
    assert pump["success_rate"] == 1.0


def test_summary_and_reward_length_identity():
    episodes = [{"reward": -150.0, "length": 150, "success": 1}, {"reward": -200.0, "length": 200, "success": 0}]
    s = summarise_episodes(episodes)
    assert s["success_rate"] == 0.5 and s["mean_length"] == 175 and s["mean_reward"] == -175


def test_moving_average():
    np.testing.assert_allclose(moving_average(np.array([1, 2, 3, 4]), 2), [1, 1.5, 2.5, 3.5])


def test_short_training_run_learns_something(tmp_path, monkeypatch):
    """A short real training run must change the Q-table and visit many states."""
    env = make_env()
    disc = StateDiscretizer.from_env(env, (20, 20))
    agent = QLearningAgent(disc.bins, 3, seed=0)
    for episode in range(30):
        obs, _ = env.reset(seed=episode)
        state, done = disc.discretize(obs), False
        while not done:
            action = agent.act(state, epsilon=0.5)
            obs, reward, terminated, truncated, _ = env.step(action)
            next_state = disc.discretize(obs)
            agent.update(state, action, reward, next_state, terminated)
            state, done = next_state, terminated or truncated
    assert np.count_nonzero(agent.q_table) > 50
    assert (agent.visit_counts.sum(-1) > 0).sum() > 20


# --------------------------------------------------------------- configuration
def test_config_seed_ranges_are_disjoint():
    cfg = load_config()
    s = cfg["seeds"]
    val = set(range(s["validation_seed_start"], s["validation_seed_start"] + s["n_validation_episodes"]))
    test = set(range(s["test_seed_start"], s["test_seed_start"] + s["n_test_episodes"]))
    distil = set(range(s["distillation_seed_start"], s["distillation_seed_start"] + cfg["policy_network"]["n_rollout_episodes"]))
    assert not (val & test) and not (val & distil) and not (test & distil)
    assert not set(s["selection_training_seeds"]) & set(s["final_training_seeds"])


# --------------------------------------------------------------------- pytorch
def test_policy_network_forward_shape():
    torch = pytest.importorskip("torch")
    from src.policy_network import PolicyNetwork

    env = make_env()
    net = PolicyNetwork(env.observation_space.low, env.observation_space.high, (32, 32))
    logits = net(torch.zeros(4, 2))
    assert logits.shape == (4, 3)
