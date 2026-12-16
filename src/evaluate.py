"""Final, one-time evaluation on held-out test start states.

Evaluates on the same N test seeds:
  * every final Q-learning run (best-validation checkpoint) -> mean +/- std across seeds
  * the deployed Q-table
  * the PyTorch distilled policy (if trained)
  * baselines: random, always-right, energy-pump heuristic

Usage:  python -m src.evaluate
"""

from __future__ import annotations

import argparse
import csv
import time

import numpy as np

from src.agent import QLearningAgent
from src.baseline import get_baseline_policies
from src.environment import StateDiscretizer, make_env, run_policy_episodes
from src.utils import (
    METRICS_DIR,
    MODELS_DIR,
    PROJECT_ROOT,
    ensure_output_dirs,
    get_logger,
    load_config,
    load_json,
    save_json,
    summarise_episodes,
)

LOG_FILE = "evaluate.log"


def test_seeds(config: dict) -> list[int]:
    s = config["seeds"]
    return list(range(s["test_seed_start"], s["test_seed_start"] + s["n_test_episodes"]))


def q_table_policy(agent: QLearningAgent, discretizer: StateDiscretizer):
    return lambda obs: agent.greedy_action(discretizer.discretize(obs))


def measure_latency(agent, discretizer, torchscript_path, n_calls: int = 20000) -> dict:
    """Median-of-5 time per single decision (batch size 1) on this machine, in microseconds."""
    rng = np.random.default_rng(0)
    states = rng.uniform(discretizer.low, discretizer.high, size=(n_calls, 2)).astype(np.float32)
    timings = {}

    def timed(fn):
        runs = []
        for _ in range(5):
            start = time.perf_counter()
            for s in states:
                fn(s)
            runs.append((time.perf_counter() - start) / n_calls * 1e6)
        return float(np.median(runs))

    timings["q_table_lookup"] = timed(lambda s: agent.greedy_action(discretizer.discretize(s)))
    if torchscript_path.exists():
        import torch

        from src.policy_network import load_torchscript_policy, make_torch_policy

        torch.set_num_threads(1)
        timings["pytorch_torchscript_mlp"] = timed(make_torch_policy(load_torchscript_policy()))
    timings["note"] = "Python process, single CPU thread, batch size 1; hardware-dependent"
    return timings


def evaluate_all(config: dict) -> dict:
    logger = get_logger("evaluate", LOG_FILE)
    exp = config["experiment"]
    env = make_env(exp["env_id"], exp["max_episode_steps"])
    seeds = test_seeds(config)
    final_summary = load_json(METRICS_DIR / "final_training_summary.json")
    bins = (final_summary["discretization"]["position_bins"], final_summary["discretization"]["velocity_bins"])
    discretizer = StateDiscretizer.from_env(env, bins)
    results: dict = {"test_seeds": f"{seeds[0]}..{seeds[-1]}", "n_test_episodes": len(seeds), "policies": {}}

    # Q-learning: each independent training seed
    per_seed = []
    for run in final_summary["runs"]:
        agent = QLearningAgent.load(PROJECT_ROOT / run["best_model_path"])
        summary = summarise_episodes(run_policy_episodes(env, q_table_policy(agent, discretizer), seeds))
        summary["training_seed"] = run["seed"]
        per_seed.append(summary)
        logger.info("q-learning seed %d: %s", run["seed"], summary)
    results["q_learning_per_seed"] = per_seed
    results["q_learning_across_seeds"] = {
        metric: {"mean": float(np.mean([s[metric] for s in per_seed])), "std": float(np.std([s[metric] for s in per_seed]))}
        for metric in ("success_rate", "mean_reward", "mean_length")
    }

    # Deployed Q-table (also stored with trajectories for plotting/interpretation)
    deployed = QLearningAgent.load(MODELS_DIR / "q_table_deployed.npz")
    deployed_episodes = run_policy_episodes(env, q_table_policy(deployed, discretizer), seeds, record_trajectory=True)
    results["policies"]["q_learning_deployed"] = summarise_episodes(deployed_episodes)
    save_json(
        {"seed_order": seeds, "episodes": [e for e in deployed_episodes[:10]]},
        METRICS_DIR / "deployed_test_trajectories_sample.json",
    )
    save_json([{k: e[k] for k in ("seed", "reward", "length", "success")} for e in deployed_episodes],
              METRICS_DIR / "deployed_test_episodes.json")

    # PyTorch distilled policy
    torchscript_path = MODELS_DIR / "policy_network_torchscript.pt"
    if torchscript_path.exists():
        from src.policy_network import load_torchscript_policy, make_torch_policy

        policy = make_torch_policy(load_torchscript_policy())
        episodes = run_policy_episodes(env, policy, seeds)
        results["policies"]["pytorch_distilled_policy"] = summarise_episodes(episodes)
        # Action agreement with the Q-table on the deployed policy's own test states
        states = np.array([s for e in deployed_episodes for s in e["trajectory"][:-1]], dtype=np.float32)
        agree = np.mean([policy(s) == deployed.greedy_action(discretizer.discretize(s)) for s in states])
        results["pytorch_action_agreement_on_test_states"] = float(agree)
    else:
        logger.warning("No PyTorch policy found; run `python -m src.policy_network` first.")

    # Baselines
    for name, policy in get_baseline_policies(seed=seeds[0]).items():
        results["policies"][name] = summarise_episodes(run_policy_episodes(env, policy, seeds))

    for name, summary in results["policies"].items():
        logger.info("%-26s success %.3f | mean reward %7.2f | mean length %6.2f", name, summary["success_rate"], summary["mean_reward"], summary["mean_length"])

    results["inference_latency_microseconds"] = measure_latency(deployed, discretizer, torchscript_path)
    logger.info("inference latency (us/decision, this machine): %s", results["inference_latency_microseconds"])
    save_json(results, METRICS_DIR / "test_results.json")
    with open(METRICS_DIR / "test_results_table.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["policy", "success_rate", "mean_reward", "std_reward", "mean_length", "n_episodes"])
        for name, s in results["policies"].items():
            writer.writerow([name, f"{s['success_rate']:.4f}", f"{s['mean_reward']:.2f}", f"{s['std_reward']:.2f}", f"{s['mean_length']:.2f}", s["n_episodes"]])
        agg = results["q_learning_across_seeds"]
        writer.writerow(["q_learning_5_seeds_mean", f"{agg['success_rate']['mean']:.4f}", f"{agg['mean_reward']['mean']:.2f}",
                         f"{agg['mean_reward']['std']:.2f} (across seeds)", f"{agg['mean_length']['mean']:.2f}", len(seeds)])
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate all policies on held-out test seeds.")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    ensure_output_dirs()
    evaluate_all(load_config(args.config))


if __name__ == "__main__":
    main()
