"""Training pipeline: hyperparameter selection (validation seeds) and final multi-seed training.

Usage (from the repository root):
    python -m src.train --stage all          # selection + final training
    python -m src.train --stage selection
    python -m src.train --stage final

Protocol
1. Selection: each candidate config is trained on the selection seeds; its score is the best
   greedy validation result (validation start states only). The best candidate is chosen.
2. Final: the chosen config is trained on 5 independent seeds. For each run the checkpoint with
   the best validation score is kept. The deployed model is the run with the best validation
   score. Test start states are never used here (see evaluate.py).
"""

from __future__ import annotations

import argparse
import copy
import shutil
import time
from multiprocessing import Pool

import numpy as np

from src.agent import LinearEpsilonSchedule, QLearningAgent
from src.environment import StateDiscretizer, make_env, run_policy_episodes
from src.utils import (
    METRICS_DIR,
    MODELS_DIR,
    ensure_output_dirs,
    get_logger,
    load_config,
    load_json,
    save_json,
    set_global_seeds,
    summarise_episodes,
)

LOG_FILE = "train.log"


def apply_candidate(config: dict, candidate: dict | None) -> dict:
    """Return a copy of the config with a selection candidate's overrides applied."""
    cfg = copy.deepcopy(config)
    if candidate:
        cfg["discretization"]["position_bins"] = candidate["position_bins"]
        cfg["discretization"]["velocity_bins"] = candidate["velocity_bins"]
        cfg["agent"]["learning_rate"] = candidate["learning_rate"]
    return cfg


def validation_seeds(config: dict) -> list[int]:
    s = config["seeds"]
    return list(range(s["validation_seed_start"], s["validation_seed_start"] + s["n_validation_episodes"]))


def score_key(summary: dict) -> tuple[float, float]:
    """Model-selection criterion: success rate first, then mean reward (higher is better)."""
    return (summary["success_rate"], summary["mean_reward"])


def train_run(config: dict, seed: int, run_name: str, stage: str) -> dict:
    """Train one tabular Q-learning agent and save its metrics and checkpoints."""
    logger = get_logger(f"train.{stage}.{run_name}.s{seed}", LOG_FILE)
    set_global_seeds(seed)
    exp, agent_cfg, train_cfg = config["experiment"], config["agent"], config["training"]
    bins = (config["discretization"]["position_bins"], config["discretization"]["velocity_bins"])

    env = make_env(exp["env_id"], exp["max_episode_steps"])
    val_env = make_env(exp["env_id"], exp["max_episode_steps"])
    discretizer = StateDiscretizer.from_env(env, bins)
    agent = QLearningAgent(
        discretizer.bins,
        env.action_space.n,
        learning_rate=agent_cfg["learning_rate"],
        discount_factor=agent_cfg["discount_factor"],
        q_init=agent_cfg["q_init"],
        seed=seed,
    )
    n_episodes = int(train_cfg["n_episodes"])
    schedule = LinearEpsilonSchedule(
        agent_cfg["epsilon_start"], agent_cfg["epsilon_end"], int(agent_cfg["epsilon_decay_fraction"] * n_episodes)
    )
    val_seeds = validation_seeds(config)
    greedy_policy = lambda obs: agent.greedy_action(discretizer.discretize(obs))

    rewards, lengths, successes, epsilons = [], [], [], []
    validation_history = []
    best = {"score": (-np.inf, -np.inf), "episode": None, "summary": None, "q_table": None}
    start_time = time.time()

    for episode in range(n_episodes):
        epsilon = schedule.value(episode)
        # Seed the environment once; later resets continue its RNG stream (reproducible).
        observation, _ = env.reset(seed=seed if episode == 0 else None)
        state = discretizer.discretize(observation)
        total_reward, length, terminated, truncated = 0.0, 0, False, False
        while not (terminated or truncated):
            action = agent.act(state, epsilon)
            observation, reward, terminated, truncated, _ = env.step(action)
            next_state = discretizer.discretize(observation)
            agent.update(state, action, reward, next_state, terminated)
            state = next_state
            total_reward += reward
            length += 1
        rewards.append(total_reward)
        lengths.append(length)
        successes.append(int(terminated))
        epsilons.append(epsilon)

        if (episode + 1) % train_cfg["validation_interval"] == 0:
            summary = summarise_episodes(run_policy_episodes(val_env, greedy_policy, val_seeds))
            summary["episode"] = episode + 1
            validation_history.append(summary)
            if score_key(summary) > best["score"]:
                best.update(score=score_key(summary), episode=episode + 1, summary=summary, q_table=agent.q_table.copy())
            recent = slice(max(0, episode - 499), episode + 1)
            logger.info(
                "ep %5d | eps %.3f | train success(500) %.2f | train reward(500) %7.1f | val success %.2f | val reward %7.1f",
                episode + 1, epsilon, np.mean(successes[recent]), np.mean(rewards[recent]),
                summary["success_rate"], summary["mean_reward"],
            )

    elapsed = time.time() - start_time
    if best["q_table"] is None:  # no validation happened (very short smoke runs)
        summary = summarise_episodes(run_policy_episodes(val_env, greedy_policy, val_seeds))
        summary["episode"] = n_episodes
        best.update(score=score_key(summary), episode=n_episodes, summary=summary, q_table=agent.q_table.copy())
    model_dir = MODELS_DIR / stage
    final_path = model_dir / f"{run_name}_seed{seed}_final.npz"
    best_path = model_dir / f"{run_name}_seed{seed}_best.npz"
    metadata = {"run_name": run_name, "seed": seed, "bins": bins, "stage": stage}
    agent.save(final_path, {**metadata, "checkpoint": "final"})
    final_q = agent.q_table
    agent.q_table = best["q_table"]
    agent.save(best_path, {**metadata, "checkpoint": "best_validation", "episode": best["episode"]})
    agent.q_table = final_q

    result = {
        "run_name": run_name,
        "stage": stage,
        "seed": seed,
        "config": {"discretization": config["discretization"], "agent": agent_cfg, "training": train_cfg},
        "episode_rewards": rewards,
        "episode_lengths": lengths,
        "episode_successes": successes,
        "epsilons": epsilons,
        "validation_history": validation_history,
        "best_validation_episode": best["episode"],
        "best_validation_summary": best["summary"],
        "best_model_path": str(best_path.relative_to(MODELS_DIR.parent.parent)),
        "final_model_path": str(final_path.relative_to(MODELS_DIR.parent.parent)),
        "training_time_seconds": elapsed,
        "total_env_steps": int(np.sum(lengths)),
    }
    save_json(result, METRICS_DIR / "runs" / f"{stage}_{run_name}_seed{seed}.json")
    logger.info("finished in %.1fs | best val episode %s | best val %s", elapsed, best["episode"], best["summary"])
    return result


def _train_job(args):
    return train_run(*args)


def run_selection(config: dict, workers: int) -> dict:
    logger = get_logger("train.selection", LOG_FILE)
    jobs = [
        (apply_candidate(config, cand), seed, cand["name"], "selection")
        for cand in config["selection"]["candidates"]
        for seed in config["seeds"]["selection_training_seeds"]
    ]
    with Pool(workers) as pool:
        results = pool.map(_train_job, jobs)

    table = []
    for cand in config["selection"]["candidates"]:
        runs = [r for r in results if r["run_name"] == cand["name"]]
        table.append({
            **cand,
            "validation_success_rate_mean": float(np.mean([r["best_validation_summary"]["success_rate"] for r in runs])),
            "validation_mean_reward_mean": float(np.mean([r["best_validation_summary"]["mean_reward"] for r in runs])),
            "seeds": [r["seed"] for r in runs],
        })
    chosen = max(table, key=lambda row: (row["validation_success_rate_mean"], row["validation_mean_reward_mean"]))
    selection = {"criterion": "mean best-checkpoint validation success rate, then mean validation reward",
                 "candidates": table, "selected": chosen["name"]}
    save_json(selection, METRICS_DIR / "selection_results.json")
    logger.info("selection table: %s", table)
    logger.info("selected candidate: %s", chosen["name"])
    return selection


def run_final(config: dict, workers: int) -> dict:
    logger = get_logger("train.final", LOG_FILE)
    selection_path = METRICS_DIR / "selection_results.json"
    candidates = {c["name"]: c for c in config["selection"]["candidates"]}
    if selection_path.exists():
        chosen = candidates[load_json(selection_path)["selected"]]
    else:  # fall back to the default configuration in config.yaml
        logger.warning("No selection results found; using default config values.")
        chosen = None
    final_config = apply_candidate(config, chosen)
    name = chosen["name"] if chosen else "default"
    jobs = [(final_config, seed, name, "final") for seed in config["seeds"]["final_training_seeds"]]
    with Pool(workers) as pool:
        results = pool.map(_train_job, jobs)

    best_run = max(results, key=lambda r: score_key(r["best_validation_summary"]))
    deployed_path = MODELS_DIR / "q_table_deployed.npz"
    shutil.copyfile(MODELS_DIR.parent.parent / best_run["best_model_path"], deployed_path)
    summary = {
        "selected_config": name,
        "discretization": final_config["discretization"],
        "agent": final_config["agent"],
        "training": final_config["training"],
        "runs": [{
            "seed": r["seed"],
            "best_validation_episode": r["best_validation_episode"],
            "best_validation_success_rate": r["best_validation_summary"]["success_rate"],
            "best_validation_mean_reward": r["best_validation_summary"]["mean_reward"],
            "training_time_seconds": r["training_time_seconds"],
            "total_env_steps": r["total_env_steps"],
            "best_model_path": r["best_model_path"],
        } for r in results],
        "deployed_model": {"seed": best_run["seed"], "source": best_run["best_model_path"],
                           "path": "outputs/models/q_table_deployed.npz",
                           "chosen_by": "best validation score across final seeds (test set not used)"},
    }
    save_json(summary, METRICS_DIR / "final_training_summary.json")
    logger.info("deployed model: seed %s (%s)", best_run["seed"], best_run["best_model_path"])
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train tabular Q-learning on MountainCar-v0.")
    parser.add_argument("--config", default=None, help="Path to config.yaml (default: configs/config.yaml)")
    parser.add_argument("--stage", choices=["selection", "final", "all"], default="all")
    parser.add_argument("--workers", type=int, default=2, help="Parallel training processes")
    parser.add_argument("--episodes", type=int, default=None, help="Override number of training episodes (smoke tests)")
    args = parser.parse_args()

    ensure_output_dirs()
    config = load_config(args.config)
    if args.episodes:
        config["training"]["n_episodes"] = args.episodes
    if args.stage in ("selection", "all"):
        run_selection(config, args.workers)
    if args.stage in ("final", "all"):
        run_final(config, args.workers)


if __name__ == "__main__":
    main()
