"""Collect every number quoted in the report and presentation into one traceable file.

Reads only saved experiment outputs and writes outputs/metrics/key_results.json.
Usage:  python -m src.key_results
"""

from __future__ import annotations

import glob

import numpy as np

from src.utils import METRICS_DIR, load_json, moving_average, save_json


def first_index(values, condition):
    for i, v in enumerate(values):
        if condition(v):
            return i + 1  # 1-based episode number
    return None


def main() -> None:
    selection = load_json(METRICS_DIR / "selection_results.json")
    final = load_json(METRICS_DIR / "final_training_summary.json")
    test = load_json(METRICS_DIR / "test_results.json")
    distil = load_json(METRICS_DIR / "policy_network_results.json")
    runs = [load_json(p) for p in sorted(glob.glob(str(METRICS_DIR / "runs" / "final_*.json")))]

    milestones = []
    for r in runs:
        success_ma = moving_average(r["episode_successes"], 100)
        milestones.append({
            "seed": r["seed"],
            "first_successful_training_episode": first_index(r["episode_successes"], lambda s: s == 1),
            "first_episode_100ep_success_ge_0.9": first_index(success_ma, lambda v: v >= 0.9),
            "first_validation_with_100pct_success": first_index(
                [v["success_rate"] for v in r["validation_history"]], lambda v: v == 1.0),
            "last_1000_training_success_rate": float(np.mean(r["episode_successes"][-1000:])),
            "last_1000_training_mean_reward": float(np.mean(r["episode_rewards"][-1000:])),
        })
    validation_interval = final["training"]["validation_interval"]
    for m in milestones:
        if m["first_validation_with_100pct_success"] is not None:
            m["first_validation_with_100pct_success"] *= validation_interval

    policies = test["policies"]
    key = {
        "selection": selection,
        "selected_config": final["selected_config"],
        "hyperparameters": {**final["discretization"], **final["agent"], **final["training"]},
        "final_runs_validation": final["runs"],
        "deployed_model": final["deployed_model"],
        "training_milestones": milestones,
        "mean_training_time_seconds": float(np.mean([r["training_time_seconds"] for r in final["runs"]])),
        "mean_total_env_steps": float(np.mean([r["total_env_steps"] for r in final["runs"]])),
        "test": {
            "n_episodes": test["n_test_episodes"],
            "seeds": test["test_seeds"],
            "q_learning_across_5_seeds": test["q_learning_across_seeds"],
            "q_learning_per_seed": [{k: s[k] for k in ("training_seed", "success_rate", "mean_length", "min_length", "max_length")}
                                    for s in test["q_learning_per_seed"]],
            "policies": {name: {k: v[k] for k in ("success_rate", "mean_reward", "std_reward", "mean_length", "min_length",
                                                   "max_length", "mean_arrival_velocity", "max_arrival_velocity") if k in v}
                         for name, v in policies.items()},
            "inference_latency_microseconds": test.get("inference_latency_microseconds"),
            "pytorch_action_agreement_on_test_states": test.get("pytorch_action_agreement_on_test_states"),
            "steps_saved_vs_random_deployed": policies["random"]["mean_length"] - policies["q_learning_deployed"]["mean_length"],
        },
        "pytorch_policy": {k: distil[k] for k in ("architecture", "n_parameters", "q_table_entries", "dataset_states",
                                                   "train_states", "holdout_states", "final_train_accuracy",
                                                   "final_holdout_accuracy", "validation_summary", "torch_version")},
    }
    from src.utils import MODELS_DIR
    deployed = np.load(MODELS_DIR / "q_table_deployed.npz")
    visits = deployed["visit_counts"].sum(-1)
    key["deployed_q_table_visited_cells"] = {"visited": int((visits > 0).sum()), "total": int(visits.size)}
    save_json(key, METRICS_DIR / "key_results.json")
    print("wrote", METRICS_DIR / "key_results.json")


if __name__ == "__main__":
    main()
