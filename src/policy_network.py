"""Minimal PyTorch component: distil the learned Q-table into a small neural policy.

Why this exists
---------------
The assignment requires PyTorch or TensorFlow, while the primary algorithm is tabular
Q-learning, which does not need (and does not use) a deep-learning framework. Rather than
claim otherwise, PyTorch is used for one clearly scoped, deployment-oriented job:

* The Q-learning agent (NumPy) learns the policy.
* A small MLP (2 -> 32 -> 32 -> 3) is trained with supervised learning to imitate the greedy
  Q-table actions (policy distillation / behaviour cloning).
* The network is exported with TorchScript, as an edge-friendly artefact that takes raw
  continuous sensor values (no discretisation grid) and has a fixed, tiny inference cost.
  It is not smaller than the 20x20x3 table (1,251 parameters vs 1,200 entries); its value is
  a continuous, framework-standard policy representation, not compression.

This is NOT a DQN and no reinforcement learning happens in PyTorch.

Usage:  python -m src.policy_network
"""

from __future__ import annotations

import argparse
import warnings

import numpy as np
import torch
from torch import nn

from src.agent import QLearningAgent
from src.environment import StateDiscretizer, make_env, run_policy_episodes
from src.utils import METRICS_DIR, MODELS_DIR, ensure_output_dirs, get_logger, load_config, load_json, save_json, summarise_episodes

LOG_FILE = "policy_network.log"


class PolicyNetwork(nn.Module):
    """Maps a raw (position, velocity) observation to logits over the 3 actions."""

    def __init__(self, obs_low, obs_high, hidden_sizes=(32, 32), n_actions: int = 3):
        super().__init__()
        self.register_buffer("obs_low", torch.as_tensor(obs_low, dtype=torch.float32))
        self.register_buffer("obs_high", torch.as_tensor(obs_high, dtype=torch.float32))
        layers, in_size = [], len(obs_low)
        for size in hidden_sizes:
            layers += [nn.Linear(in_size, size), nn.ReLU()]
            in_size = size
        layers.append(nn.Linear(in_size, n_actions))
        self.net = nn.Sequential(*layers)

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        # Scale each input to [-1, 1] using the known sensor ranges.
        scaled = 2.0 * (observation - self.obs_low) / (self.obs_high - self.obs_low) - 1.0
        return self.net(scaled)


def collect_distillation_data(agent, discretizer, env, seeds, epsilon, rng):
    """Roll out the Q-table policy with epsilon-perturbed actions; label every visited
    state with the Q-table's greedy action. Returns (observations, labels, episode_ids)."""
    observations, labels, episode_ids = [], [], []
    for episode_index, seed in enumerate(seeds):
        obs, _ = env.reset(seed=int(seed))
        terminated = truncated = False
        while not (terminated or truncated):
            greedy = agent.greedy_action(discretizer.discretize(obs))
            observations.append(obs.copy())
            labels.append(greedy)
            episode_ids.append(episode_index)
            action = int(rng.integers(3)) if rng.random() < epsilon else greedy
            obs, _, terminated, truncated, _ = env.step(action)
    return np.array(observations, dtype=np.float32), np.array(labels, dtype=np.int64), np.array(episode_ids)


def train_policy_network(config: dict) -> dict:
    logger = get_logger("policy_network", LOG_FILE)
    pn_cfg, exp, seeds_cfg = config["policy_network"], config["experiment"], config["seeds"]
    torch.manual_seed(pn_cfg["torch_seed"])
    rng = np.random.default_rng(pn_cfg["torch_seed"])

    summary_path = METRICS_DIR / "final_training_summary.json"
    final_summary = load_json(summary_path)
    bins = (final_summary["discretization"]["position_bins"], final_summary["discretization"]["velocity_bins"])
    env = make_env(exp["env_id"], exp["max_episode_steps"])
    discretizer = StateDiscretizer.from_env(env, bins)
    agent = QLearningAgent.load(MODELS_DIR / "q_table_deployed.npz")

    start = seeds_cfg["distillation_seed_start"]
    seeds = list(range(start, start + pn_cfg["n_rollout_episodes"]))
    X, y, episode_ids = collect_distillation_data(agent, discretizer, env, seeds, pn_cfg["rollout_epsilon"], rng)

    # Hold out 20% of the rollout episodes (not individual states) to measure imitation accuracy.
    n_holdout = int(0.2 * len(seeds))
    holdout_mask = episode_ids >= len(seeds) - n_holdout
    X_train, y_train = torch.from_numpy(X[~holdout_mask]), torch.from_numpy(y[~holdout_mask])
    X_hold, y_hold = torch.from_numpy(X[holdout_mask]), torch.from_numpy(y[holdout_mask])

    model = PolicyNetwork(env.observation_space.low, env.observation_space.high, tuple(pn_cfg["hidden_sizes"]))
    optimiser = torch.optim.Adam(model.parameters(), lr=pn_cfg["learning_rate"])
    loss_fn = nn.CrossEntropyLoss()
    history = []
    for epoch in range(pn_cfg["epochs"]):
        model.train()
        permutation = torch.randperm(len(X_train))
        epoch_loss = 0.0
        for i in range(0, len(X_train), pn_cfg["batch_size"]):
            idx = permutation[i : i + pn_cfg["batch_size"]]
            optimiser.zero_grad()
            loss = loss_fn(model(X_train[idx]), y_train[idx])
            loss.backward()
            optimiser.step()
            epoch_loss += loss.item() * len(idx)
        if (epoch + 1) % 50 == 0 or epoch == 0:
            model.eval()
            with torch.no_grad():
                train_acc = (model(X_train).argmax(1) == y_train).float().mean().item()
                hold_acc = (model(X_hold).argmax(1) == y_hold).float().mean().item()
            history.append({"epoch": epoch + 1, "loss": epoch_loss / len(X_train), "train_accuracy": train_acc, "holdout_accuracy": hold_acc})
            logger.info("epoch %4d | loss %.4f | train acc %.3f | holdout acc %.3f", epoch + 1, epoch_loss / len(X_train), train_acc, hold_acc)

    model.eval()
    # Validation-seed check (test seeds are only touched in evaluate.py).
    val_seeds = list(range(seeds_cfg["validation_seed_start"], seeds_cfg["validation_seed_start"] + seeds_cfg["n_validation_episodes"]))
    policy = make_torch_policy(model)
    val_summary = summarise_episodes(run_policy_episodes(env, policy, val_seeds))

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), MODELS_DIR / "policy_network_state_dict.pt")
    with warnings.catch_warnings():
        # TorchScript is deprecated in recent PyTorch but is still the simplest single-file
        # format that C++/edge runtimes load; torch.export / ONNX would be the forward path.
        warnings.simplefilter("ignore", FutureWarning)
        scripted = torch.jit.script(model)
    scripted.save(str(MODELS_DIR / "policy_network_torchscript.pt"))

    n_params = sum(p.numel() for p in model.parameters())
    result = {
        "purpose": "Supervised distillation of the deployed Q-table policy into a compact PyTorch MLP (not RL, not DQN)",
        "architecture": f"2 -> {' -> '.join(str(h) for h in pn_cfg['hidden_sizes'])} -> 3 (ReLU), inputs scaled to [-1, 1]",
        "n_parameters": int(n_params),
        "q_table_entries": int(agent.q_table.size),
        "dataset_states": int(len(X)),
        "train_states": int(len(X_train)),
        "holdout_states": int(len(X_hold)),
        "training_history": history,
        "final_train_accuracy": history[-1]["train_accuracy"],
        "final_holdout_accuracy": history[-1]["holdout_accuracy"],
        "validation_summary": val_summary,
        "torch_version": torch.__version__,
        "artefacts": ["outputs/models/policy_network_state_dict.pt", "outputs/models/policy_network_torchscript.pt"],
    }
    save_json(result, METRICS_DIR / "policy_network_results.json")
    logger.info("validation: %s", val_summary)
    return result


def make_torch_policy(model: nn.Module):
    def policy(observation: np.ndarray) -> int:
        with torch.no_grad():
            logits = model(torch.as_tensor(observation, dtype=torch.float32).unsqueeze(0))
        return int(logits.argmax(1).item())
    return policy


def load_torchscript_policy():
    return torch.jit.load(str(MODELS_DIR / "policy_network_torchscript.pt"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Distil the deployed Q-table into a PyTorch policy network.")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    ensure_output_dirs()
    train_policy_network(load_config(args.config))


if __name__ == "__main__":
    main()
